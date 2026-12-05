//! The device's kernels besides the products (`quant`), and recording a pass of them. Most
//! take `tokens` rows of input at once (each row `stride` floats after the one before).
use kuno_image::engine::gpu::{Buffer, Gpu, Kernel, Passing, Step, Timeline};

use crate::Result;
use crate::quant::{self, QMat};

pub struct Ops {
    pub q: quant::Kernels,
    pub rmsnorm: Kernel,
    pub ew: Kernel,
    pub hcmix: Kernel,
    pub hccomb: Kernel,
    pub conv: Kernel,
    pub gdn: Kernel,
    pub rope: Kernel,
    pub copy: Kernel,
    pub flash: Kernel,
    pub pool: Kernel,
    pub gdn2: Kernel,
    pub group: Kernel,
    pub qmec: Option<Kernel>,
    pub hostlist: Kernel,
    /// flash.comp's batches on cooperative matrices (Xe2: subgroup 16; keys, values and
    /// probabilities as halves, sums f32: relative error ~5e-4, 4.3x faster at 6.5K tokens).
    /// flash.comp over half caches (KV16), where flash2 is missing.
    pub flash_h: Kernel,
    pub flash2: Option<Kernel>,
    pub flashd: Kernel,
    /// flashd for at most 4 query heads per kv head (phase 3 with less shared memory: more
    /// workgroups resident).
    pub flashd4: Kernel,
    /// flashd's per-kv-head split counts (each pass's last workgroup resets them).
    pub counters: Buffer,
    pub tohalf: Kernel,
    pub layernorm: Kernel,
    pub ropev: Kernel,
    pub stage: Kernel,
    pub ecomb: Kernel,
    pub ecombm: Kernel,
    pub gdnout: Kernel,
    pub qsel: Kernel,
    pub router: Kernel,
    pub routersig: Kernel,
    pub word: Kernel,
    pub ple: Kernel,
    pub pleb: Kernel,
    pub convb: Kernel,
    pub qmoe: Kernel,
    pub qmoeb: Kernel,
    pub ksum: Kernel,
    pub glu: Kernel,
    pub topk: Kernel,
    pub hcup: Kernel,
    pub ffncomb: Kernel,
    pub copyw: Kernel,
    /// llama.cpp's mat-vec kernel for Q6_K (shaders/ggml), for large matrices.
    pub ggml_q6k: Kernel,
    pub dummy: Buffer,
    /// llama.cpp kernels for few-token batches, by (type, columns), made on first use.
    ggml: std::sync::Mutex<std::collections::HashMap<(u32, u32), &'static Kernel>>,
    /// llama.cpp's integer-dot mat-vec kernels (q8_1 inputs) by (format, wg, rows), and its
    /// input quantizer (q8_1, blocks of four).
    mvq: std::sync::Mutex<std::collections::HashMap<(u32, u32, u32), &'static Kernel>>,
    pub quantize: Option<Kernel>,
    /// llama.cpp's integer-dot matrix products (mul_mmq, q8_1 inputs) by format.
    mmq: std::sync::Mutex<std::collections::HashMap<u32, &'static Kernel>>,
    /// llama.cpp's cooperative-matrix matrix products (mul_mm, f32 inputs) by format.
    mmc: std::sync::Mutex<std::collections::HashMap<u32, &'static Kernel>>,
    /// RMS norm or SwiGLU with the result's q8_1 copy (normq.comp).
    pub normq: Option<Kernel>,
    /// qmec per weight format (a specialization constant).
    qmec_kinds: std::sync::Mutex<std::collections::HashMap<u32, &'static Kernel>>,
    /// qmmc per weight format.
    qmmc_kinds: std::sync::Mutex<std::collections::HashMap<u32, &'static Kernel>>,
    gpu: Gpu,
}

impl Ops {
    /// llama.cpp's kernel for `kind` taking `cols` inputs at once (its batch shape: block 64,
    /// two rows per workgroup).
    pub fn ggml_cols(&self, kind: u32, cols: u32) -> Option<&'static Kernel> {
        self.ggml_cols_with(kind, cols, 64, 2)
    }
    /// `ggml_cols` with the workgroup size and rows per workgroup chosen.
    pub fn ggml_cols_with(&self, kind: u32, cols: u32, wg: u32, rows: u32) -> Option<&'static Kernel> {
        let spv = ggml_spv(kind)?;
        let mut map = self.ggml.lock().ok()?;
        let key = (kind, cols | (wg << 8) | (rows << 20));
        if let Some(k) = map.get(&key) {
            return Some(k);
        }
        let k = self.gpu.kernel_spec(spv, 5, 15, None, &[wg, rows, cols]).ok()?;
        let k: &'static Kernel = Box::leak(Box::new(k));
        map.insert(key, k);
        Some(k)
    }
    /// The integer-dot kernel for a format (Q8_0, Q4_0, Q4_K, Q5_K, Q6_K), with the input
    /// quantizer available.
    pub fn mvq_kernel(&self, kind: u32, wg: u32, rows: u32) -> Option<&'static Kernel> {
        self.quantize.as_ref()?;
        let spv: &[u8] = match kind {
            2 => include_bytes!("../shaders/ggml-spv/mvq_q4_0.spv"),
            8 => include_bytes!("../shaders/ggml-spv/mvq_q8_0.spv"),
            12 => include_bytes!("../shaders/ggml-spv/mvq_q4_k.spv"),
            13 => include_bytes!("../shaders/ggml-spv/mvq_q5_k.spv"),
            14 => include_bytes!("../shaders/ggml-spv/mvq_q6_k.spv"),
            _ => return None,
        };
        let mut map = self.mvq.lock().ok()?;
        if let Some(k) = map.get(&(kind, wg, rows)) {
            return Some(k);
        }
        let k = self.gpu.kernel_spec(spv, 5, 15, Some(16), &[wg, rows, 1]).ok()?;
        let k: &'static Kernel = Box::leak(Box::new(k));
        map.insert((kind, wg, rows), k);
        Some(k)
    }
    /// mul_mmq for a format (Q8_0, Q4_K, Q6_K): 128 x 128 tiles, 128 invocations (llama.cpp's
    /// large integer warptile for subgroups of 16).
    pub fn mmq_kernel(&self, kind: u32) -> Option<&'static Kernel> {
        self.quantize.as_ref()?;
        let spv: &[u8] = match kind {
            8 => include_bytes!("../shaders/ggml-spv/mmq_q8_0.spv"),
            12 => include_bytes!("../shaders/ggml-spv/mmq_q4_k.spv"),
            14 => include_bytes!("../shaders/ggml-spv/mmq_q6_k.spv"),
            _ => return None,
        };
        let mut map = self.mmq.lock().ok()?;
        if let Some(k) = map.get(&kind) {
            return Some(k);
        }
        // BLOCK_SIZE, BM, BN, BK, WM, WN, WMITER, TM, TN, TK, WARP.
        let spec: Vec<u32> = std::env::var("KUNO_LLM_MMQ_SPEC").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).filter(|v: &Vec<u32>| v.len() == 11).unwrap_or(vec![128, 128, 128, 32, 32, 64, 2, 4, 4, 1, 16]);
        let k = self.gpu.kernel_spec(spv, 5, 16, Some(16), &spec).ok()?;
        let k: &'static Kernel = Box::leak(Box::new(k));
        map.insert(kind, k);
        Some(k)
    }
    /// mul_mm on cooperative matrices for a quantized format (ggml-new: half-precision sums, as
    /// llama.cpp's default pipelines; llama.cpp's Xe2 tile: 512 invocations, 128 rows x 256
    /// tokens); KUNO_LLM_MMC_SPEC
    /// overrides the 12 specialization constants (BLOCK_SIZE, BM, BN, BK, WM, WN, WMITER, TM,
    /// TN, TK, WARP, ALIGNED).
    pub fn mmc_kernel(&self, kind: u32) -> Option<(&'static Kernel, u32, u32)> {
        // Intel's form (16-lane subgroups, 8-row half matrices: qmmc's) or, elsewhere, the
        // 32-lane form on 16 x 16 x 16 half matrices (NVIDIA's).
        let narrow = self.gpu.subgroup() == Some(16);
        if !(if narrow { self.q.qmmc.is_some() } else { self.gpu.has_half16() && self.gpu.subgroup() == Some(32) }) {
            return None;
        }
        // The newer ggml's one quantized shader (format by specialization: MmTypeA, id 12).
        if !matches!(kind, 2 | 3 | 6 | 7 | 8 | 10 | 11 | 12 | 13 | 14) {
            return None;
        }
        let spv: &[u8] = include_bytes!("../shaders/ggml-spv/mmn_quant.spv");
        let mut spec: Vec<u32> = std::env::var("KUNO_LLM_MMC_SPEC").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).filter(|v: &Vec<u32>| v.len() == 12).unwrap_or(if narrow { vec![512, 128, 256, 32, 32, 32, 2, 8, 16, 16, 16, 1] } else { vec![128, 128, 128, 32, 64, 64, 2, 16, 16, 16, 32, 1] });
        spec.push(kind);
        let mut map = self.mmc.lock().ok()?;
        if let Some(k) = map.get(&kind) {
            return Some((k, spec[1], spec[2]));
        }
        let k = self.gpu.kernel_spec(spv, 3, 16, self.gpu.subgroup(), &spec).ok()?;
        let k: &'static Kernel = Box::leak(Box::new(k));
        map.insert(kind, k);
        Some((k, spec[1], spec[2]))
    }
    /// qmec compiled for one weight format.
    pub fn qmec_kind(&self, kind: u32) -> Option<&'static Kernel> {
        self.qmec.as_ref()?;
        let mut map = self.qmec_kinds.lock().ok()?;
        if let Some(k) = map.get(&kind) {
            return Some(k);
        }
        let k = self.gpu.kernel_spec(include_bytes!("../shaders/qmec.spv"), 7, 14, Some(16), &[kind]).ok()?;
        let k: &'static Kernel = Box::leak(Box::new(k));
        map.insert(kind, k);
        Some(k)
    }
    /// qmmc compiled for one weight format (batches on cooperative matrices).
    pub fn qmmc_kind(&self, kind: u32) -> Option<&'static Kernel> {
        self.q.qmmc.as_ref()?;
        let mut map = self.qmmc_kinds.lock().ok()?;
        if let Some(k) = map.get(&kind) {
            return Some(k);
        }
        let k = self.gpu.kernel_spec(include_bytes!("../shaders/qmmc.spv"), 4, 11, Some(16), &[kind]).ok()?;
        let k: &'static Kernel = Box::leak(Box::new(k));
        map.insert(kind, k);
        Some(k)
    }
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let k = |spv: &[u8], b, c| gpu.kernel(spv, b, c, None);
        let lanes = Some(gpu.subgroup().unwrap_or(32).clamp(8, 128));
        Ok(Self {
            q: quant::Kernels::new(gpu)?,
            rmsnorm: k(include_bytes!("../shaders/rmsnorm.spv"), 3, 10)?,
            ew: k(include_bytes!("../shaders/ew.spv"), 3, 6)?,
            hcmix: k(include_bytes!("../shaders/hcmix.spv"), 3, 4)?,
            hccomb: k(include_bytes!("../shaders/hccomb.spv"), 3, 7)?,
            conv: k(include_bytes!("../shaders/conv.spv"), 5, 8)?,
            gdn: k(include_bytes!("../shaders/gdn.spv"), 7, 9)?,
            rope: k(include_bytes!("../shaders/rope.spv"), 2, 8)?,
            copy: k(include_bytes!("../shaders/copy.spv"), 2, 6)?,
            flash: k(include_bytes!("../shaders/flash.spv"), 7, 11)?,
            flash_h: k(include_bytes!("../shaders/flash_h.spv"), 7, 11)?,
            pool: k(include_bytes!("../shaders/pool.spv"), 4, 5)?,
            // (Written for 16-lane subgroups; elsewhere its 16-lane-cluster form.)
            flashd: if gpu.narrow() { gpu.kernel(include_bytes!("../shaders/flashd.spv"), 8, 15, Some(16))? } else { gpu.kernel(include_bytes!("../shaders/flashd_w.spv"), 8, 15, gpu.subgroup())? },
            // (Written for 16-lane subgroups; elsewhere its 16-lane-cluster form.)
            flashd4: if gpu.narrow() { gpu.kernel(include_bytes!("../shaders/flashd4.spv"), 8, 15, Some(16))? } else { gpu.kernel(include_bytes!("../shaders/flashd4_w.spv"), 8, 15, gpu.subgroup())? },
            counters: quant::upload(gpu, &[0u8; 4096])?,
            tohalf: k(include_bytes!("../shaders/tohalf.spv"), 2, 6)?,
            layernorm: k(include_bytes!("../shaders/layernorm.spv"), 4, 2)?,
            ropev: k(include_bytes!("../shaders/ropev.spv"), 2, 6)?,
            // (Written for 16-lane subgroups; elsewhere its 16-lane-cluster form.)
            gdn2: if gpu.narrow() { gpu.kernel(include_bytes!("../shaders/gdn2.spv"), 6, 8, Some(16))? } else { gpu.kernel(include_bytes!("../shaders/gdn2_w.spv"), 6, 8, gpu.subgroup())? },
            group: k(include_bytes!("../shaders/group.spv"), 3, 5)?,
            qmec: if gpu.has_half8() && gpu.subgroup() == Some(16) {
                Some(gpu.kernel(include_bytes!("../shaders/qmec.spv"), 7, 14, Some(16))?)
            } else {
                None
            },
            ecomb: k(include_bytes!("../shaders/ecomb.spv"), 4, 6)?,
            ecombm: k(include_bytes!("../shaders/ecombm.spv"), 5, 6)?,
            hostlist: k(include_bytes!("../shaders/hostlist.spv"), 3, 1)?,
            flash2: if gpu.has_half8() && gpu.subgroup() == Some(16) && std::env::var_os("KUNO_LLM_NO_FLASH2").is_none() {
                Some(gpu.kernel(include_bytes!("../shaders/flash2.spv"), 7, 14, Some(16))?)
            } else {
                None
            },
            stage: k(include_bytes!("../shaders/stage.spv"), 4, 5)?,
            gdnout: k(include_bytes!("../shaders/gdnout.spv"), 4, 3)?,
            qsel: k(include_bytes!("../shaders/qsel.spv"), 4, 8)?,
            router: k(include_bytes!("../shaders/router.spv"), 2, 7)?,
            routersig: k(include_bytes!("../shaders/routersig.spv"), 3, 8)?,
            word: k(include_bytes!("../shaders/word.spv"), 1, 2)?,
            ple: k(include_bytes!("../shaders/ple.spv"), 7, 7)?,
            pleb: k(include_bytes!("../shaders/pleb.spv"), 7, 7)?,
            convb: k(include_bytes!("../shaders/convb.spv"), 4, 9)?,
            qmoe: gpu.kernel(include_bytes!("../shaders/qmoe.spv"), 7, 18, lanes)?,
            qmoeb: gpu.kernel(include_bytes!("../shaders/qmoeb.spv"), 6, 14, lanes)?,
            ksum: k(include_bytes!("../shaders/ksum.spv"), 4, 4)?,
            glu: k(include_bytes!("../shaders/glu.spv"), 2, 3)?,
            topk: k(include_bytes!("../shaders/topk.spv"), 2, 5)?,
            hcup: gpu.kernel(include_bytes!("../shaders/hcup.spv"), 5, 6, lanes)?,
            ffncomb: k(include_bytes!("../shaders/ffncomb.spv"), 6, 5)?,
            copyw: k(include_bytes!("../shaders/copyw.spv"), 2, 3)?,
            ggml_q6k: gpu.kernel_spec(include_bytes!("../shaders/ggml-spv/mv_q6_k.spv"), 5, 15, Some(16), &[16, GGML_ROWS, 1])?,
            dummy: gpu.buffer(16)?,
            ggml: Default::default(),
            mvq: Default::default(),
            mmq: Default::default(),
            mmc: Default::default(),
            normq: if gpu.subgroup() == Some(16) { gpu.kernel_spec(include_bytes!("../shaders/normq.spv"), 4, 3, Some(16), &[]).ok() } else { None },
            quantize: if gpu.subgroup() == Some(16) && std::env::var_os("KUNO_LLM_NO_MVQ").is_none() {
                gpu.kernel_spec(include_bytes!("../shaders/ggml-spv/quantize_q8_1_x4.spv"), 2, 2, Some(16), &[16]).ok()
            } else {
                None
            },
            qmec_kinds: Default::default(),
            qmmc_kinds: Default::default(),
            gpu: gpu.clone(),
        })
    }
}

/// Q6_K matrices of at least this many rows take llama.cpp's single-token kernel.
const GGML_MIN_ROWS: usize = 4096;

/// Rows per workgroup of the llama.cpp kernels (best on the B70 for the Q6_K head).
const GGML_ROWS: u32 = 4;

/// Whether one token's attention runs grouped (flashd phase 3: what f16 caches need).
pub fn flash_decode_groups(heads: usize, kv_heads: usize, dim: usize) -> bool {
    let g = heads / kv_heads.max(1);
    g <= 8 && heads % kv_heads.max(1) == 0 && dim % 64 == 0 && dim <= 256
}

/// llama.cpp's mat-vec kernel for a GGUF type id (shaders/ggml-spv), if it has one.
fn ggml_spv(kind: u32) -> Option<&'static [u8]> {
    Some(match kind {
        0 => include_bytes!("../shaders/ggml-spv/mv_f32.spv"),
        1 => include_bytes!("../shaders/ggml-spv/mv_f16.spv"),
        2 => include_bytes!("../shaders/ggml-spv/mv_q4_0.spv"),
        3 => include_bytes!("../shaders/ggml-spv/mv_q4_1.spv"),
        6 => include_bytes!("../shaders/ggml-spv/mv_q5_0.spv"),
        7 => include_bytes!("../shaders/ggml-spv/mv_q5_1.spv"),
        8 => include_bytes!("../shaders/ggml-spv/mv_q8_0.spv"),
        10 => include_bytes!("../shaders/ggml-spv/mv_q2_k.spv"),
        11 => include_bytes!("../shaders/ggml-spv/mv_q3_k.spv"),
        12 => include_bytes!("../shaders/ggml-spv/mv_q4_k.spv"),
        13 => include_bytes!("../shaders/ggml-spv/mv_q5_k.spv"),
        14 => include_bytes!("../shaders/ggml-spv/mv_q6_k.spv"),
        16 => include_bytes!("../shaders/ggml-spv/mv_iq2_xxs.spv"),
        17 => include_bytes!("../shaders/ggml-spv/mv_iq2_xs.spv"),
        18 => include_bytes!("../shaders/ggml-spv/mv_iq3_xxs.spv"),
        19 => include_bytes!("../shaders/ggml-spv/mv_iq1_s.spv"),
        20 => include_bytes!("../shaders/ggml-spv/mv_iq4_nl.spv"),
        21 => include_bytes!("../shaders/ggml-spv/mv_iq3_s.spv"),
        22 => include_bytes!("../shaders/ggml-spv/mv_iq2_s.spv"),
        23 => include_bytes!("../shaders/ggml-spv/mv_iq4_xs.spv"),
        29 => include_bytes!("../shaders/ggml-spv/mv_iq1_m.spv"),
        30 => include_bytes!("../shaders/ggml-spv/mv_bf16.spv"),
        39 => include_bytes!("../shaders/ggml-spv/mv_mxfp4.spv"),
        42 => include_bytes!("../shaders/ggml-spv/mv_q2_0.spv"),
        _ => return None,
    })
}

fn f(v: f32) -> u32 {
    v.to_bits()
}

/// One dispatch, owning its lists (borrowed by `Step` when the pass runs).
pub struct Op<'a> {
    pub label: &'static str,
    /// The next step does not depend on this one (no barrier between them).
    pub independent: bool,
    pub kernel: &'a Kernel,
    pub buffers: Vec<&'a Buffer>,
    pub constants: Vec<u32>,
    pub groups: [u32; 3],
}

/// A pass being recorded.
pub struct Pass<'a> {
    pub o: &'a Ops,
    pub ops: Vec<Op<'a>>,
    label: &'static str,
}

/// Device time per label (ns, count), when profiling.
pub static PROFILE: std::sync::Mutex<Option<std::collections::BTreeMap<&'static str, (f64, u32)>>> =
    std::sync::Mutex::new(None);

fn groups(n: usize, per: usize) -> [u32; 3] {
    let g = n.div_ceil(per) as u32;
    [g.min(65535), g.div_ceil(65535), 1]
}

impl<'a> Pass<'a> {
    pub fn new(o: &'a Ops) -> Self {
        Self { o, ops: Vec::new(), label: "" }
    }
    fn steps(&self) -> (Vec<Step<'_>>, Vec<bool>) {
        let steps = self
            .ops
            .iter()
            .map(|o| Step {
                kernel: o.kernel,
                buffers: &o.buffers,
                constants: &o.constants,
                groups: o.groups,
            })
            .collect();
        let all = std::env::var("KUNO_LLM_NO_BARRIERS").is_ok();
        (steps, self.ops.iter().map(|o| o.independent || all).collect())
    }
    /// Runs the pass and waits for it (profiled, when profiling).
    pub fn run(&self, gpu: &Gpu) -> Result<()> {
        let (steps, independent) = self.steps();
        let mut profile = PROFILE.lock().map_err(|_| "gpu_failed")?;
        if let Some(map) = profile.as_mut() {
            let times = gpu.pass_profiled(&steps, &[])?;
            for (op, t) in self.ops.iter().zip(times) {
                let e = map.entry(op.label).or_insert((0.0, 0));
                e.0 += t;
                e.1 += 1;
            }
            return Ok(());
        }
        drop(profile);
        gpu.pass_with(&steps, &independent)
    }
    /// Submits the pass once `waits` are reached.
    ///
    /// # Safety
    ///
    /// The buffers stay alive until the returned `Passing` is waited for or dropped, and
    /// the timelines reach their values.
    pub unsafe fn submit(&self, gpu: &Gpu, waits: &[(&Timeline, u64)]) -> Result<Passing> {
        // SAFETY: as the caller guarantees.
        unsafe { self.submit_signal(gpu, waits, &[]) }
    }
    /// `submit`, signalling `signals` when done.
    ///
    /// # Safety
    /// As `submit`.
    pub unsafe fn submit_signal(&self, gpu: &Gpu, waits: &[(&Timeline, u64)], signals: &[(&Timeline, u64)]) -> Result<Passing> {
        let (steps, independent) = self.steps();
        // SAFETY: as the caller guarantees.
        unsafe { gpu.pass_sync(false, &steps, &independent, waits, signals) }
    }
    /// Whether passes are being profiled (they then run one at a time).
    pub fn profiling() -> bool {
        PROFILE.lock().map(|p| p.is_some()).unwrap_or(false)
    }
    /// The next step needs nothing the last one wrote (and writes nothing it reads).
    pub fn indep(&mut self) {
        if let Some(op) = self.ops.last_mut() {
            op.independent = true;
        }
    }
    /// The next steps' name in profiles.
    pub fn label(&mut self, label: &'static str) {
        self.label = label;
    }
    /// Records any kernel (an architecture's own): its buffers, push constants and grid.
    pub fn op(&mut self, kernel: &'a Kernel, buffers: Vec<&'a Buffer>, constants: Vec<u32>, groups: [u32; 3]) {
        self.push(kernel, buffers, constants, groups);
    }
    fn push(&mut self, kernel: &'a Kernel, buffers: Vec<&'a Buffer>, constants: Vec<u32>, groups: [u32; 3]) {
        let label = self.label;
        self.ops.push(Op { label, independent: false, kernel, buffers, constants, groups });
    }
    /// y[y_off..] (+)= m (expert `e`) . x[x_off..], one token.
    pub fn mv(&mut self, m: &'a QMat, e: usize, x: &'a Buffer, x_off: usize, y: &'a Buffer, y_off: usize, add: bool) {
        // Large Q6_K matrices: llama.cpp's kernel (faster there).
        if e == 0 && !add && m.rows >= GGML_MIN_ROWS && std::env::var_os("KUNO_LLM_NO_GGML_MV").is_none() {
            if m.kind == 14 {
                return self.mv_large(m, x, x_off, y, y_off);
            }
        }
        let c = m.constants(e, x_off, y_off, add);
        let per = self.o.q.rows_per_group(&c);
        self.push(&self.o.q.qmv, vec![&m.buffer, x, y, &self.o.q.tables], c.to_vec(), groups(m.rows, per));
    }
    /// One token's grouped product: rows [g*group, (g+1)*group) read the input from
    /// x_off + g*gstride (per-head projections, as GLM's attention takes them).
    #[allow(clippy::too_many_arguments)]
    pub fn mv_grouped(&mut self, m: &'a QMat, x: &'a Buffer, x_off: usize, y: &'a Buffer, y_off: usize, group: usize, gstride: usize) {
        let mut c = m.constants(0, x_off, y_off, false);
        c[6] |= 32;
        c[7] = group as u32;
        c[8] = gstride as u32;
        let per = self.o.q.rows_per_group(&c);
        self.push(&self.o.q.qmv, vec![&m.buffer, x, y, &self.o.q.tables], c.to_vec(), groups(m.rows, per));
    }
    /// x[..n] (at offset 0) as q8_1 blocks of four into `out` (n / 128 * 144 bytes, rounded
    /// up), for `mv_q8`.
    pub fn quantize_q8(&mut self, x: &'a Buffer, out: &'a Buffer, n: usize) {
        let Some(k) = self.o.quantize.as_ref() else { return };
        let groups = n.div_ceil(64) as u32;
        self.push(k, vec![x, out], vec![n as u32, groups], [groups.min(65535), 1, 1]);
    }
    /// A batch's product y[t][..rows] (rows `ys` apart, at offset 0) = W x[t] from the batch's
    /// q8_1 rows (`quantize_q8` of tokens * cols values; cols a multiple of 128) on llama.cpp's
    /// mul_mmq; false (nothing recorded) without a kernel for the format.
    pub fn mm_q8(&mut self, m: &'a QMat, xq: &'a Buffer, y: &'a Buffer, ys: usize, tokens: usize) -> bool {
        if m.cols % 128 != 0 {
            return false;
        }
        let Some(k) = self.o.mmq_kernel(m.kind) else { return false };
        let (r, c, t) = (m.rows as u32, m.cols as u32, tokens as u32);
        let c = vec![r, t, c, c, c, ys as u32, r * c, t * c, t * ys as u32, 0, 1, c, 1, 1, 1, 1];
        let (bm, bn) = std::env::var("KUNO_LLM_MMQ_SPEC").ok().map(|v| { let x: Vec<u32> = v.split(',').filter_map(|x| x.parse().ok()).collect(); (x[1], x[2]) }).unwrap_or((128, 128));
        self.push(k, vec![&m.buffer, xq, y, &self.o.dummy, &self.o.dummy], c, [r.div_ceil(bm), t.div_ceil(bn), 1]);
        true
    }
    /// A batch's product y[t][..rows] (rows `ys` apart, offset 0) = W x[t] (x rows of `cols`
    /// f32 at offset 0, cols a multiple of 128) on llama.cpp's cooperative-matrix mul_mm; false
    /// (nothing recorded) without a kernel for the format.
    pub fn mm_cm(&mut self, m: &'a QMat, x: &'a Buffer, y: &'a Buffer, ys: usize, tokens: usize) -> bool {
        if m.cols % 128 != 0 {
            return false;
        }
        let Some((k, bm, bn)) = self.o.mmc_kernel(m.kind) else { return false };
        let (r, c, t) = (m.rows as u32, m.cols as u32, tokens as u32);
        let pc = vec![r, t, c, c, c, ys as u32, r * c, t * c, t * ys as u32, 0, 1, c, 1, 1, 1, 1];
        self.push(k, vec![&m.buffer, x, y], pc, [r.div_ceil(bm), t.div_ceil(bn), 1]);
        true
    }
    /// One token's RMS norm of x[..n] (gamma) into y, and its q8_1 copy into xq (normq.comp);
    /// false (nothing recorded) without the kernel.
    pub fn rmsnorm_q8(&mut self, x: &'a Buffer, gamma: &'a Buffer, y: &'a Buffer, xq: &'a Buffer, n: usize, eps: f32) -> bool {
        let Some(k) = self.o.normq.as_ref() else { return false };
        self.push(k, vec![x, gamma, y, xq], vec![n as u32, 0, f(eps)], [1, 1, 1]);
        true
    }
    /// One token's SwiGLU of its gate|up row (ff each) into y and its q8_1 copy into xq.
    pub fn glu_q8(&mut self, gu: &'a Buffer, y: &'a Buffer, xq: &'a Buffer, ff: usize) -> bool {
        let Some(k) = self.o.normq.as_ref() else { return false };
        self.push(k, vec![gu, &self.o.dummy, y, xq], vec![ff as u32, 1, 0], [ff.div_ceil(1024) as u32, 1, 1]);
        true
    }
    /// One token's product from its q8_1 input (`quantize_q8`) on llama.cpp's integer-dot
    /// kernel, adding to y with `add`; false if the format has none (nothing recorded).
    pub fn mv_q8(&mut self, m: &'a QMat, xq: &'a Buffer, y: &'a Buffer, y_off: usize, add: bool) -> bool {
        let env = |k: &str, d: u32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (wg, rows) = (env("KUNO_LLM_MVQ_WG", 64), env("KUNO_LLM_MVQ_ROWS", 2));
        let Some(k) = self.o.mvq_kernel(m.kind, wg, rows) else { return false };
        let (r, c) = (m.rows as u32, m.cols as u32);
        let g = r.div_ceil(rows);
        let fuse = if add { y } else { &self.o.dummy };
        self.push(k, vec![&m.buffer, xq, y, fuse, &self.o.dummy], vec![c, c, c, r, r * c, c, r, add as u32, 0, 1, 1, 1, 1, 0, y_off as u32], [g.min(65535), 1, g.div_ceil(65535)]);
        true
    }
    /// One token's product on llama.cpp's kernel for the format (any it has), else `mv`.
    /// (128 invocations, 2 rows per workgroup: best on the B70 for Q8_0; KUNO_LLM_GGML_WG and
    /// KUNO_LLM_GGML_ROWS override.)
    pub fn mv_ggml(&mut self, m: &'a QMat, x: &'a Buffer, x_off: usize, y: &'a Buffer, y_off: usize) {
        self.mv_ggml_with(m, x, x_off, y, y_off, false)
    }
    /// `mv_ggml` adding to y (y += W x: the kernel's bias fusion reading y itself).
    pub fn mv_ggml_add(&mut self, m: &'a QMat, x: &'a Buffer, x_off: usize, y: &'a Buffer, y_off: usize) {
        self.mv_ggml_with(m, x, x_off, y, y_off, true)
    }
    fn mv_ggml_with(&mut self, m: &'a QMat, x: &'a Buffer, x_off: usize, y: &'a Buffer, y_off: usize, add: bool) {
        let env = |k: &str, d: u32| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (wg, rows) = (env("KUNO_LLM_GGML_WG", 128), env("KUNO_LLM_GGML_ROWS", 2));
        let Some(k) = self.o.ggml_cols_with(m.kind, 1, wg, rows) else {
            return self.mv(m, 0, x, x_off, y, y_off, add);
        };
        let (r, c) = (m.rows as u32, m.cols as u32);
        let g = r.div_ceil(rows);
        let fuse = if add { y } else { &self.o.dummy };
        self.push(k, vec![&m.buffer, x, y, fuse, &self.o.dummy], vec![c, c, c, r, r * c, c, r, add as u32, 0, 1, 1, 1, 1, x_off as u32, y_off as u32], [g.min(65535), 1, g.div_ceil(65535)]);
    }
    /// `mv` through llama.cpp's kernel where one is wired (Q6_K), else `mv`.
    pub fn mv_large(&mut self, m: &'a QMat, x: &'a Buffer, x_off: usize, y: &'a Buffer, y_off: usize) {
        if m.kind != 14 {
            return self.mv(m, 0, x, x_off, y, y_off, false);
        }
        let (r, c) = (m.rows as u32, m.cols as u32);
        let g = r.div_ceil(GGML_ROWS);
        self.push(
            &self.o.ggml_q6k,
            vec![&m.buffer, x, y, &self.o.dummy, &self.o.dummy],
            vec![c, c, c, r, r * c, c, r, 0, 0, 1, 1, 1, 1, x_off as u32, y_off as u32],
            [g.min(65535), 1, g.div_ceil(65535)],
        );
    }
    /// `mv` with an epilogue: rows below `act_rows` become silu(v * act_scale) (`act_rows`
    /// > 0), and/or the input is the SwiGLU of x (`glu`: gate at x_off, up `cols` after).
    #[allow(clippy::too_many_arguments)]
    pub fn mv_ex(&mut self, m: &'a QMat, x: &'a Buffer, x_off: usize, y: &'a Buffer, y_off: usize, act_rows: usize, act_scale: f32, glu: bool) {
        let mut c = m.constants(0, x_off, y_off, false);
        if act_rows > 0 {
            c[6] |= 4;
            c[7] = act_rows as u32;
            c[8] = f(act_scale);
        }
        if glu {
            c[6] |= 8;
        }
        let per = self.o.q.rows_per_group(&c);
        self.push(&self.o.q.qmv, vec![&m.buffer, x, y, &self.o.q.tables], c.to_vec(), groups(m.rows, per));
    }
    /// The hyper-connections' up-projection fused with their read (hcup.comp): x rows of
    /// `low` (`xs` apart) through `up` ([streams*width][low rank]) and `norm` into `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn hcup(&mut self, up: &'a QMat, low: &'a Buffer, xs: usize, norm: &'a Buffer, y: &'a Buffer, width: usize, streams: usize, tokens: usize) {
        let per = (128 / self.o.q.lanes) as usize;
        self.push(
            &self.o.hcup,
            vec![&up.buffer, low, y, &self.o.q.tables, norm],
            vec![width as u32, up.cols as u32, up.kind, streams as u32, tokens as u32, xs as u32],
            [width.div_ceil(per) as u32, tokens as u32, 1],
        );
    }
    /// A block's FFN output (host + device experts + gated shared expert) joined to the
    /// streams (ffncomb.comp), injection weights at inj[t*i_stride + i_off].
    #[allow(clippy::too_many_arguments)]
    pub fn ffncomb(&mut self, res: &'a Buffer, eh: &'a Buffer, eg: &'a Buffer, shared: &'a Buffer, scal: &'a Buffer, inj: &'a Buffer, i_off: usize, i_stride: usize, width: usize, streams: usize, tokens: usize) {
        self.push(
            &self.o.ffncomb,
            vec![res, eh, eg, shared, scal, inj],
            vec![width as u32, streams as u32, tokens as u32, i_off as u32, i_stride as u32],
            groups(width * streams * tokens, 256),
        );
    }
    /// `mvt` of rows first..first + rows of `m` only (outputs y_off + r - first).
    #[allow(clippy::too_many_arguments)]
    /// A batch's grouped product (rows [g*group, +group) read each token's input at
    /// x_off + g*gstride; group a multiple of 128): on cooperative matrices for any batch,
    /// else a token at a time.
    #[allow(clippy::too_many_arguments)]
    pub fn mvt_grouped(&mut self, m: &'a QMat, x: &'a Buffer, x_off: usize, xs: usize, y: &'a Buffer, y_off: usize, ys: usize, tokens: usize, group: usize, gstride: usize) {
        let padded = (y_off + tokens.next_multiple_of(8) * ys) * 4;
        if tokens > 1
            && group.is_multiple_of(128)
            && m.cols.is_multiple_of(64)
            && padded as u64 <= y.bytes()
            && let Some(k) = self.o.qmmc_kind(m.kind)
        {
            let c = [m.rows as u32, m.cols as u32, m.kind, x_off as u32, y_off as u32, 0, tokens as u32, xs as u32, ys as u32, group as u32, gstride as u32];
            self.push(k, vec![&m.buffer, x, y, &self.o.q.tables], c.to_vec(), [m.rows.div_ceil(128) as u32, tokens.div_ceil(64) as u32, 1]);
            return;
        }
        for t in 0..tokens {
            self.mv_grouped(m, x, x_off + t * xs, y, y_off + t * ys, group, gstride);
            if t + 1 < tokens {
                self.indep();
            }
        }
    }
    pub fn mvt_rows(&mut self, m: &'a QMat, first: usize, rows: usize, x: &'a Buffer, x_off: usize, xs: usize, y: &'a Buffer, y_off: usize, ys: usize, tokens: usize) {
        let mut c = m.constants(0, x_off, y_off, false);
        c[0] = rows as u32;
        c[5] += (first * m.row_bytes() / 4) as u32;
        let padded = (y_off + tokens.next_multiple_of(8) * ys) * 4;
        if tokens >= 16
            && rows.is_multiple_of(16)
            && m.cols.is_multiple_of(64)
            && padded as u64 <= y.bytes()
            && let Some(k) = self.o.qmmc_kind(m.kind)
        {
            let cc = [rows as u32, m.cols as u32, m.kind, x_off as u32, y_off as u32, c[5], tokens as u32, xs as u32, ys as u32, 0, 0];
            self.push(k, vec![&m.buffer, x, y, &self.o.q.tables], cc.to_vec(), [rows.div_ceil(128) as u32, tokens.div_ceil(64) as u32, 1]);
            return;
        }
        let cb = quant::Kernels::batch(c, tokens, xs, ys);
        let g = (rows as u32).div_ceil(128 / self.o.q.lanes);
        self.push(&self.o.q.qmm, vec![&m.buffer, x, y, &self.o.q.tables], cb.to_vec(), [g.min(65535), g.div_ceil(65535), tokens.div_ceil(quant::QMM_TILE) as u32]);
    }
    /// `mv` for `tokens` inputs (rows `xs` floats apart) into rows `ys` apart.
    #[allow(clippy::too_many_arguments)]
    pub fn mvt(&mut self, m: &'a QMat, x: &'a Buffer, x_off: usize, xs: usize, y: &'a Buffer, y_off: usize, ys: usize, tokens: usize) {
        if tokens == 1 {
            return self.mv(m, 0, x, x_off, y, y_off, false);
        }
        if tokens <= 8
            && std::env::var("KUNO_LLM_NO_GGML").is_err()
            && let Some(k) = self.o.ggml_cols(m.kind, tokens as u32)
        {
            let (r, c) = (m.rows as u32, m.cols as u32);
            let g = r.div_ceil(2);
            self.push(
                k,
                vec![&m.buffer, x, y, &self.o.dummy, &self.o.dummy],
                vec![c, c, c, r, r * c, xs as u32, ys as u32, 0, 0, 1, 1, 1, 1, x_off as u32, y_off as u32],
                [g.min(65535), 1, g.div_ceil(65535)],
            );
            return;
        }
        // Cooperative matrices for whole 128-row tiles and batches worth it, when the padded
        // token rows fit the output.
        let padded = (y_off + tokens.next_multiple_of(8) * ys) * 4;
        if tokens >= 16
            && m.rows.is_multiple_of(16)
            && m.cols.is_multiple_of(64)
            && padded as u64 <= y.bytes()
            && let Some(k) = self.o.qmmc_kind(m.kind)
        {
            let c = [m.rows as u32, m.cols as u32, m.kind, x_off as u32, y_off as u32, 0, tokens as u32, xs as u32, ys as u32, 0, 0];
            self.push(k, vec![&m.buffer, x, y, &self.o.q.tables], c.to_vec(), [m.rows.div_ceil(128) as u32, tokens.div_ceil(64) as u32, 1]);
            return;
        }
        let c = quant::Kernels::batch(m.constants(0, x_off, y_off, false), tokens, xs, ys);
        let g = (m.rows as u32).div_ceil(128 / self.o.q.lanes);
        self.push(
            &self.o.q.qmm,
            vec![&m.buffer, x, y, &self.o.q.tables],
            c.to_vec(),
            [g.min(65535), g.div_ceil(65535), tokens.div_ceil(quant::QMM_TILE) as u32],
        );
    }
    /// RMS norm of `count` groups (see rmsnorm.comp); `gamma_groups`: the groups gamma
    /// covers with flags 1.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(
        &mut self,
        x: &'a Buffer,
        x_off: usize,
        x_stride: usize,
        y: &'a Buffer,
        y_off: usize,
        y_stride: usize,
        gamma: &'a Buffer,
        width: usize,
        count: usize,
        flags: u32,
        eps: f32,
        gamma_groups: usize,
    ) {
        self.push(
            &self.o.rmsnorm,
            vec![x, y, gamma],
            vec![
                width as u32,
                flags,
                f(eps),
                x_off as u32,
                x_stride as u32,
                y_off as u32,
                y_stride as u32,
                0,
                f(1.0),
                gamma_groups.max(1) as u32,
            ],
            [count as u32, 1, 1],
        );
    }
    /// Elementwise op `op` (ew.comp) over n values.
    #[allow(clippy::too_many_arguments)]
    pub fn ew(&mut self, op: u32, n: usize, a: &'a Buffer, a_off: usize, b: &'a Buffer, b_off: usize, y: &'a Buffer, y_off: usize, s: f32) {
        self.push(
            &self.o.ew,
            vec![a, b, y],
            vec![n as u32, op, a_off as u32, b_off as u32, y_off as u32, f(s)],
            groups(n, 256),
        );
    }
    /// y += a * sigmoid(b[row]) per row of `n` (ew op 8) over `rows` rows.
    pub fn gate_rows(&mut self, n: usize, rows: usize, a: &'a Buffer, b: &'a Buffer, y: &'a Buffer) {
        self.push(
            &self.o.ew,
            vec![a, b, y],
            vec![(n * rows) as u32, 8, 0, 0, 0, n as u32],
            groups(n * rows, 256),
        );
    }
    /// y[y_off + r*ys + i] = x[x_off + r*xs + i] for i < n, r < rows.
    #[allow(clippy::too_many_arguments)]
    pub fn copy(&mut self, n: usize, rows: usize, x: &'a Buffer, x_off: usize, xs: usize, y: &'a Buffer, y_off: usize, ys: usize) {
        self.push(
            &self.o.copy,
            vec![x, y],
            vec![n as u32, x_off as u32, y_off as u32, rows as u32, xs as u32, ys as u32],
            groups(n * rows, 256),
        );
    }
    pub fn hcmix(&mut self, norm: &'a Buffer, up: &'a Buffer, y: &'a Buffer, width: usize, streams: usize, tokens: usize) {
        self.push(
            &self.o.hcmix,
            vec![norm, up, y],
            vec![width as u32, streams as u32, 0, tokens as u32],
            groups(width * tokens, 256),
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub fn hccomb(&mut self, res: &'a Buffer, out: &'a Buffer, o_stride: usize, inj: &'a Buffer, i_off: usize, i_stride: usize, width: usize, streams: usize, tokens: usize) {
        self.push(
            &self.o.hccomb,
            vec![res, out, inj],
            vec![width as u32, streams as u32, 0, i_off as u32, tokens as u32, o_stride as u32, i_stride as u32],
            groups(width * streams * tokens, 256),
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub fn conv(&mut self, x: &'a Buffer, y: &'a Buffer, w: &'a Buffer, hist: &'a Buffer, channels: usize, kernel: usize, dilation: usize, silu: bool, tokens: usize, stride: usize, snap: Option<&'a Buffer>) {
        // Batches without snapshots: tokens in parallel (convb.comp; x and y differ).
        if snap.is_none() && tokens > 4 && kernel > 1 && (kernel - 1) * dilation <= 16 && !std::ptr::eq(x, y) {
            let c = |phase: u32| vec![channels as u32, kernel as u32, dilation as u32, silu as u32, 0, 0, tokens as u32, stride as u32, phase];
            self.push(&self.o.convb, vec![x, y, w, hist], c(1), [channels.div_ceil(256) as u32, tokens as u32, 1]);
            self.push(&self.o.convb, vec![x, y, w, hist], c(2), [channels.div_ceil(256) as u32, 1, 1]);
            return;
        }
        self.push(
            &self.o.conv,
            vec![x, y, w, hist, snap.unwrap_or(&self.o.dummy)],
            vec![channels as u32, kernel as u32, dilation as u32, silu as u32 | if snap.is_some() { 2 } else { 0 }, 0, 0, tokens as u32, stride as u32],
            groups(channels, 256),
        );
    }
    /// The gated delta rule over `tokens` (strides: u, ab, z/o rows).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn(
        &mut self,
        u: &'a Buffer,
        ab: &'a Buffer,
        prm: &'a Buffer,
        z: &'a Buffer,
        state: &'a Buffer,
        o: &'a Buffer,
        heads: usize,
        key_heads: usize,
        eps: f32,
        tokens: usize,
        strides: [usize; 3],
        snap: Option<&'a Buffer>,
    ) {
        self.push(
            &self.o.gdn,
            vec![u, ab, prm, z, state, o, snap.unwrap_or(&self.o.dummy)],
            vec![heads as u32, key_heads as u32, f(eps), 0, tokens as u32, strides[0] as u32, strides[1] as u32, strides[2] as u32, snap.is_some() as u32],
            [heads as u32, 1, 1],
        );
    }
    /// The gated delta rule with the state in registers (gdn2.comp), then its normalized,
    /// gated output (gdnout.comp): raw outputs in `raw`, the result in `o` (rows like z).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_fast(
        &mut self,
        u: &'a Buffer,
        ab: &'a Buffer,
        prm: &'a Buffer,
        z: &'a Buffer,
        state: &'a Buffer,
        raw: &'a Buffer,
        o: &'a Buffer,
        heads: usize,
        key_heads: usize,
        eps: f32,
        tokens: usize,
        strides: [usize; 3],
        snap: Option<&'a Buffer>,
    ) {
        self.push(
            &self.o.gdn2,
            vec![u, ab, prm, state, raw, snap.unwrap_or(&self.o.dummy)],
            vec![heads as u32, key_heads as u32, f(eps), tokens as u32, strides[0] as u32, strides[1] as u32, strides[2] as u32, snap.is_some() as u32],
            [heads as u32, 8, 1],
        );
        self.push(&self.o.gdnout, vec![raw, z, prm, o], vec![heads as u32, f(eps), strides[2] as u32], [heads as u32, tokens as u32, 1]);
    }
    /// Rotary embedding of `tokens` rows (xs apart) at positions pos, pos + 1, ...
    #[allow(clippy::too_many_arguments)]
    pub fn rope(&mut self, x: &'a Buffer, x_off: usize, xs: usize, table: &'a Buffer, heads: usize, head_dim: usize, rot: usize, pos: usize, tokens: usize) {
        self.rope_mode(x, x_off, xs, table, heads, head_dim, rot, pos, tokens, 0)
    }
    /// `rope`, mode 1: llama's pairs (2i, 2i + 1) instead of NeoX's (i, i + rot/2).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_mode(&mut self, x: &'a Buffer, x_off: usize, xs: usize, table: &'a Buffer, heads: usize, head_dim: usize, rot: usize, pos: usize, tokens: usize, mode: u32) {
        self.push(
            &self.o.rope,
            vec![x, table],
            vec![heads as u32, head_dim as u32, rot as u32, x_off as u32, pos as u32, tokens as u32, xs as u32, mode],
            groups(tokens * heads * rot / 2, 64),
        );
    }
    /// Causal attention of `tokens` queries at positions base.. (flash.comp), the output gated
    /// by `gate` at [g_off, per-head stride, per-token stride] when the head stride > 0.
    #[allow(clippy::too_many_arguments)]
    pub fn flash(
        &mut self,
        q: &'a Buffer,
        q_stride: usize,
        k: &'a Buffer,
        v: &'a Buffer,
        out: &'a Buffer,
        o_stride: usize,
        gate: &'a Buffer,
        gate_at: [usize; 3],
        heads: usize,
        kv_heads: usize,
        dim: usize,
        base: usize,
        tokens: usize,
    ) {
        self.flash_sel(q, q_stride, k, v, out, o_stride, gate, gate_at, heads, kv_heads, dim, base, tokens, None);
    }
    /// One token's attention over positions 0..n split in 256-position chunks (flashd.comp;
    /// `part` holds heads * ceil(n_max / 256) * (dim + 2) values).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode(&mut self, q: &'a Buffer, k: &'a Buffer, v: &'a Buffer, part: &'a Buffer, out: &'a Buffer, heads: usize, kv_heads: usize, dim: usize, n: usize, splits: usize) {
        self.flash_decode_q8(q, k, v, part, out, None, None, false, heads, kv_heads, dim, n, splits)
    }
    /// `flash_decode`, with `outq` its output's q8_1 copy too (for `mv_q8`; dim % 32 == 0).
    #[allow(clippy::too_many_arguments)]
    /// With `fuse` (table, k_off, v_off, rot): q is the token's unrotated q|k|v row, rotated
    /// here (llama's pairs), its key and value written into the caches at position n - 1.
    /// `kv16`: the caches hold halves (the grouped kernel only: `flash_decode_groups`).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_decode_q8(&mut self, q: &'a Buffer, k: &'a Buffer, v: &'a Buffer, part: &'a Buffer, out: &'a Buffer, outq: Option<&'a Buffer>, fuse: Option<(&'a Buffer, usize, usize, usize)>, kv16: bool, heads: usize, kv_heads: usize, dim: usize, n: usize, splits: usize) {
        let (table, ko, vo, rot) = fuse.unwrap_or((&self.o.dummy, 0, 0, 0));
        // Grouped (all query heads of a kv head together) where it fits, in splits of `span`
        // positions (enough workgroups to fill the device; `splits` strides the partials and
        // must cover n / 64).
        let g = heads / kv_heads.max(1);
        let grouped = flash_decode_groups(heads, kv_heads, dim) && (kv16 || std::env::var_os("KUNO_LLM_NO_FLASHG").is_none());
        let _ = g;
        // (B70, Llama 3.1 8B, examples/decode_attn_bench: 32 best below 512 positions, 128 at
        // 1.6K-3K, 512 at 6.5K, 1024 at 12K-32K, 2048 at 64K, 4096 at 120K.)
        let long = g * dim <= 512;
        let auto = match n {
            0..512 => 32,
            512..1024 => 64,
            1024..4096 => 128,
            _ if !long => 256,
            4096..8192 => 512,
            8192..49152 => 1024,
            49152..98304 => 2048,
            _ => 4096,
        };
        // The grouped kernel's last split workgroup merges (no second pass).
        // (Opt-in: the merging workgroup straggles at long contexts.)
        let merge = grouped && kv_heads <= 1024 && std::env::var_os("KUNO_LLM_SPLIT_MERGE").is_some();
        // (Spans past 256 run in blocks with a running softmax: the kernel's fast value path
        // only, G * dim <= 512.)
        let most = if g * dim <= 512 { 4096 } else { 256 };
        let span = if grouped { std::env::var("KUNO_LLM_FLASHG_SPAN").ok().and_then(|v| v.parse().ok()).unwrap_or(auto).clamp(16, most) } else { 256 };
        let c = |phase: u32| vec![phase, heads as u32, kv_heads as u32, dim as u32, n as u32, f(1.0 / (dim as f32).sqrt()), splits as u32, outq.is_some() as u32, fuse.is_some() as u32, ko as u32, vo as u32, rot as u32, span as u32, kv16 as u32, merge as u32];
        let oq = outq.unwrap_or(&self.o.dummy);
        let kernel = if g <= 4 { &self.o.flashd4 } else { &self.o.flashd };
        let label = self.label;
        if Pass::profiling() {
            self.label = "attend split";
        }
        if grouped {
            self.push(kernel, vec![q, k, v, part, out, oq, table, &self.o.counters], c(3), [kv_heads as u32, n.div_ceil(span) as u32, 1]);
        } else {
            self.push(kernel, vec![q, k, v, part, out, oq, table, &self.o.counters], c(1), [heads as u32, n.div_ceil(256) as u32, 1]);
        }
        if Pass::profiling() {
            self.label = "attend merge";
        }
        if !merge {
            self.push(kernel, vec![q, k, v, part, out, oq, table, &self.o.counters], c(2), [heads as u32, 1, 1]);
        }
        self.label = label;
    }
    /// `flash` over QSA's chosen positions (sel rows `stride` apart, counts) when given.
    #[allow(clippy::too_many_arguments)]
    pub fn flash_sel(
        &mut self,
        q: &'a Buffer,
        q_stride: usize,
        k: &'a Buffer,
        v: &'a Buffer,
        out: &'a Buffer,
        o_stride: usize,
        gate: &'a Buffer,
        gate_at: [usize; 3],
        heads: usize,
        kv_heads: usize,
        dim: usize,
        base: usize,
        tokens: usize,
        sel: Option<(&'a Buffer, &'a Buffer, usize)>,
    ) {
        self.flash_with(q, q_stride, k, v, out, o_stride, gate, gate_at, heads, kv_heads, dim, base, tokens, sel, true)
    }
    /// `flash_sel` on the f32 kernel always (checks).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_ref(
        &mut self,
        q: &'a Buffer,
        q_stride: usize,
        k: &'a Buffer,
        v: &'a Buffer,
        out: &'a Buffer,
        o_stride: usize,
        gate: &'a Buffer,
        gate_at: [usize; 3],
        heads: usize,
        kv_heads: usize,
        dim: usize,
        base: usize,
        tokens: usize,
        sel: Option<(&'a Buffer, &'a Buffer, usize)>,
    ) {
        self.flash_with(q, q_stride, k, v, out, o_stride, gate, gate_at, heads, kv_heads, dim, base, tokens, sel, false)
    }
    #[allow(clippy::too_many_arguments)]
    fn flash_with(
        &mut self,
        q: &'a Buffer,
        q_stride: usize,
        k: &'a Buffer,
        v: &'a Buffer,
        out: &'a Buffer,
        o_stride: usize,
        gate: &'a Buffer,
        gate_at: [usize; 3],
        heads: usize,
        kv_heads: usize,
        dim: usize,
        base: usize,
        tokens: usize,
        sel: Option<(&'a Buffer, &'a Buffer, usize)>,
        matrices: bool,
    ) {
        self.flash_tb(q, q_stride, k, v, out, o_stride, gate, gate_at, heads, kv_heads, dim, base, tokens, sel, matrices, false, false, None)
    }
    /// Dense causal attention of a batch (`flash`) with flash2's workgroups taking 16 / G
    /// tokens each (the caches read once per block of tokens: long prompts of dense models).
    #[allow(clippy::too_many_arguments)]
    /// (`kv16`: caches of halves; flash2 must exist.)
    pub fn flash_blocked(&mut self, q: &'a Buffer, q_stride: usize, k: &'a Buffer, v: &'a Buffer, out: &'a Buffer, o_stride: usize, heads: usize, kv_heads: usize, dim: usize, base: usize, tokens: usize, kv16: bool) {
        let gate = &self.o.dummy;
        self.flash_tb(q, q_stride, k, v, out, o_stride, gate, [0, 0, 0], heads, kv_heads, dim, base, tokens, None, true, true, kv16, None)
    }
    /// Layer norm of `rows` rows of `width` (layernorm.comp; x and y rows contiguous).
    #[allow(clippy::too_many_arguments)]
    pub fn layernorm(&mut self, x: &'a Buffer, y: &'a Buffer, gamma: &'a Buffer, beta: &'a Buffer, width: usize, rows: usize, eps: f32) {
        self.push(&self.o.layernorm, vec![x, y, gamma, beta], vec![width as u32, f(eps)], [rows as u32, 1, 1]);
    }
    /// A vision encoder's 2-D rotary embedding (ropev.comp): token t at (pos[2t], pos[2t + 1]).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_vision(&mut self, x: &'a Buffer, x_off: usize, xs: usize, pos: &'a Buffer, heads: usize, dim: usize, tokens: usize, base: f32) {
        self.push(&self.o.ropev, vec![x, pos], vec![heads as u32, dim as u32, x_off as u32, xs as u32, tokens as u32, f(base)], groups(tokens * heads * dim / 2, 64));
    }
    /// Non-causal attention: every one of `tokens` queries attends all `tokens` positions.
    #[allow(clippy::too_many_arguments)]
    /// (On flash2's matrices, 16 queries a workgroup, when dim is a multiple of 32: callers pad,
    /// giving the head's own size as `real_dim` for the 1/sqrt(dim) scale.)
    #[allow(clippy::too_many_arguments)]
    /// With `kv16` k and v hold halves (flash2 only).
    pub fn attend_all(&mut self, q: &'a Buffer, q_stride: usize, k: &'a Buffer, v: &'a Buffer, out: &'a Buffer, o_stride: usize, heads: usize, dim: usize, real_dim: usize, tokens: usize, kv16: bool) {
        let gate = &self.o.dummy;
        let matrices = dim % 32 == 0 && self.o.flash2.is_some();
        self.flash_tb(q, q_stride, k, v, out, o_stride, gate, [0, 0, 0], heads, heads, dim, tokens | 0x8000_0000, tokens, None, matrices, matrices, kv16 && matrices, Some(1.0 / (real_dim as f32).sqrt()))
    }
    /// f32 rows into f16 storage (tohalf.comp): `rows` rows of n values, offsets and strides
    /// in values (all even).
    #[allow(clippy::too_many_arguments)]
    pub fn copy_half(&mut self, n: usize, rows: usize, x: &'a Buffer, x_off: usize, xs: usize, y: &'a Buffer, y_off: usize, ys: usize) {
        self.push(&self.o.tohalf, vec![x, y], vec![n as u32, rows as u32, x_off as u32, xs as u32, y_off as u32, ys as u32], groups(n / 2 * rows, 256));
    }
    #[allow(clippy::too_many_arguments)]
    fn flash_tb(
        &mut self,
        q: &'a Buffer,
        q_stride: usize,
        k: &'a Buffer,
        v: &'a Buffer,
        out: &'a Buffer,
        o_stride: usize,
        gate: &'a Buffer,
        gate_at: [usize; 3],
        heads: usize,
        kv_heads: usize,
        dim: usize,
        base: usize,
        tokens: usize,
        sel: Option<(&'a Buffer, &'a Buffer, usize)>,
        matrices: bool,
        blocked: bool,
        kv16: bool,
        scale: Option<f32>,
    ) {
        let (sb, cb, stride) = sel.unwrap_or((&self.o.dummy, &self.o.dummy, 0));
        // Batches: the query heads sharing a kv head together on matrices.
        let g = heads / kv_heads.max(1);
        let wide = matrices && tokens > 4 && g <= 16 && heads % kv_heads.max(1) == 0 && dim % 32 == 0 && dim <= 256;
        let tb = if blocked && sel.is_none() && g > 0 && 16 % g == 0 && std::env::var_os("KUNO_LLM_NO_FLASH_BLOCKS").is_none() { 16 / g } else { 1 };
        let (kernel, grid, two) = match (&self.o.flash2, wide) {
            (Some(k2), true) => (k2, [kv_heads as u32, tokens.div_ceil(tb) as u32, 1], true),
            _ => (if kv16 { &self.o.flash_h } else { &self.o.flash }, [heads as u32, tokens as u32, 1], false),
        };
        let mut c = vec![
                heads as u32,
                kv_heads as u32,
                dim as u32,
                base as u32,
                f(scale.unwrap_or(1.0 / (dim as f32).sqrt())),
                q_stride as u32,
                o_stride as u32,
                gate_at[1] as u32,
                gate_at[0] as u32,
                gate_at[2] as u32,
                stride as u32,
            ];
        if two {
            c.extend_from_slice(&[tokens as u32, tb as u32, kv16 as u32]);
        }
        self.push(kernel, vec![q, k, v, out, gate, sb, cb], c, grid);
    }
    /// QSA's pooled keys of blocks b0 .. b0 + count (pool.comp).
    #[allow(clippy::too_many_arguments)]
    pub fn pool(&mut self, keys: &'a Buffer, pooled: &'a Buffer, gamma: &'a Buffer, table: &'a Buffer, dim: usize, bs: usize, b0: usize, count: usize, rot: usize, eps: f32) {
        self.push(&self.o.pool, vec![keys, pooled, gamma, table], vec![dim as u32, bs as u32, b0 as u32, rot as u32, f(eps)], [count as u32, 1, 1]);
    }
    /// QSA's choice for `tokens` queries at positions base.. (qsel.comp).
    #[allow(clippy::too_many_arguments)]
    pub fn qsel(&mut self, q: &'a Buffer, q_stride: usize, pooled: &'a Buffer, sel: &'a Buffer, cnt: &'a Buffer, heads: usize, dim: usize, bs: usize, base: usize, keep: usize, sel_stride: usize, tokens: usize) {
        self.push(
            &self.o.qsel,
            vec![q, pooled, sel, cnt],
            vec![heads as u32, dim as u32, bs as u32, base as u32, keep as u32, q_stride as u32, sel_stride as u32, 0],
            [tokens as u32, 1, 1],
        );
    }
    /// `qsel` for a batch with the blocks' scores given (`scores`, rows `score_stride` apart).
    #[allow(clippy::too_many_arguments)]
    pub fn qsel_scored(&mut self, scores: &'a Buffer, score_stride: usize, sel: &'a Buffer, cnt: &'a Buffer, heads: usize, dim: usize, bs: usize, base: usize, keep: usize, sel_stride: usize, tokens: usize) {
        self.push(
            &self.o.qsel,
            vec![scores, &self.o.dummy, sel, cnt],
            vec![heads as u32, dim as u32, bs as u32, base as u32, keep as u32, 0, sel_stride as u32, score_stride as u32],
            [tokens as u32, 1, 1],
        );
    }
    /// A batch's product with an f32 matrix in any buffer (`rows` of `cols`, rows a multiple
    /// of 16, cols of 64) on cooperative matrices: y[t][y_off + r] = W[r] . x[t][x_off..].
    #[allow(clippy::too_many_arguments)]
    pub fn mm_f32(&mut self, w: &'a Buffer, rows: usize, cols: usize, x: &'a Buffer, x_off: usize, xs: usize, y: &'a Buffer, y_off: usize, ys: usize, tokens: usize) -> bool {
        let Some(k) = self.o.qmmc_kind(0) else { return false };
        let c = [rows as u32, cols as u32, 0, x_off as u32, y_off as u32, 0, tokens as u32, xs as u32, ys as u32, 0, 0];
        self.push(k, vec![w, x, y, &self.o.q.tables], c.to_vec(), [rows.div_ceil(128) as u32, tokens.div_ceil(64) as u32, 1]);
        true
    }
    /// The router's choice for `tokens` (logits rows n apart) into `out`: per token `stride`
    /// words (ids, weights).
    #[allow(clippy::too_many_arguments)]
    pub fn router(&mut self, logits: &'a Buffer, out: &'a Buffer, n: usize, k: usize, normalize: bool, tokens: usize, stride: usize, seq: u32) {
        self.push(
            &self.o.router,
            vec![logits, out],
            vec![n as u32, k as u32, normalize as u32, 0, 0, if tokens == 1 { seq } else { 0 }, stride as u32],
            [tokens as u32, 1, 1],
        );
    }
    /// SwiGLU of `count` gate|up rows of x (`ff` each) into y, clamped at `limit` when > 0.
    pub fn glu(&mut self, x: &'a Buffer, y: &'a Buffer, ff: usize, count: usize, limit: f32) {
        self.push(&self.o.glu, vec![x, y], vec![ff as u32, count as u32, f(limit)], groups(ff * count, 256));
    }
    /// GLM's router: sigmoid scores, chosen by score + `bias`, weighted by the scores
    /// (normalized when `normalize`) times `scale`; layout as `router`.
    #[allow(clippy::too_many_arguments)]
    pub fn router_sigmoid(&mut self, logits: &'a Buffer, bias: &'a Buffer, out: &'a Buffer, n: usize, k: usize, normalize: bool, scale: f32, tokens: usize, stride: usize, seq: u32) {
        self.push(
            &self.o.routersig,
            vec![logits, out, bias],
            vec![n as u32, k as u32, normalize as u32 | 2, 0, 0, if tokens == 1 { seq } else { 0 }, stride as u32, f(scale)],
            [tokens as u32, 1, 1],
        );
    }
    /// dst[dst_off..][..n] = src[src_off..][..n] in words.
    pub fn copyw(&mut self, n: usize, src: &'a Buffer, src_off: usize, dst: &'a Buffer, dst_off: usize) {
        self.push(&self.o.copyw, vec![src, dst], vec![n as u32, src_off as u32, dst_off as u32], groups(n, 256));
    }
    /// Writes `value` at word `at` of `out` after the steps before (the host polls it).
    pub fn word(&mut self, out: &'a Buffer, at: usize, value: u32) {
        self.push(&self.o.word, vec![out], vec![at as u32, value], [1, 1, 1]);
    }
    /// `ple` for a batch without snapshots, its tokens in parallel (pleb.comp's three phases;
    /// the key rows are overwritten, `gates` holds tokens * streams).
    #[allow(clippy::too_many_arguments)]
    pub fn ple_batch(&mut self, res: &'a Buffer, key: &'a Buffer, value: &'a Buffer, prm: &'a Buffer, cw: &'a Buffer, hist: &'a Buffer, gates: &'a Buffer, width: usize, streams: usize, kernel: usize, dilation: usize, eps: f32, tokens: usize) {
        let n = width * streams;
        let c = |phase: u32| vec![width as u32, streams as u32, kernel as u32, dilation as u32, f(eps), tokens as u32, phase];
        let b = vec![res, key, value, prm, cw, hist, gates];
        self.push(&self.o.pleb, b.clone(), c(1), [streams as u32, tokens as u32, 1]);
        self.push(&self.o.pleb, b.clone(), c(2), [n.div_ceil(256) as u32, tokens as u32, 1]);
        self.push(&self.o.pleb, b, c(3), [n.div_ceil(256) as u32, 1, 1]);
    }
    #[allow(clippy::too_many_arguments)]
    pub fn ple(&mut self, res: &'a Buffer, key: &'a Buffer, value: &'a Buffer, prm: &'a Buffer, cw: &'a Buffer, hist: &'a Buffer, width: usize, streams: usize, kernel: usize, dilation: usize, eps: f32, tokens: usize, snap: Option<&'a Buffer>) {
        self.push(
            &self.o.ple,
            vec![res, key, value, prm, cw, hist, snap.unwrap_or(&self.o.dummy)],
            vec![width as u32, streams as u32, kernel as u32, dilation as u32, f(eps), tokens as u32, snap.is_some() as u32],
            [streams as u32, 1, 1],
        );
    }
    /// The device's experts of a bank for one token (qmoe.comp, the route read on the
    /// device): gate|up into `gu`, SwiGLU into `act`, the weighted down sum into `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe(&mut self, bank: &'a crate::experts::Bank, x: &'a Buffer, route: &'a Buffer, gu: &'a Buffer, act: &'a Buffer, y: &'a Buffer, used: usize) {
        self.moe_at(bank, x, 0, route, 0, gu, act, y, 0, used);
    }
    /// `moe` for one token whose input is at x[x_off], route at word r_off, output at y[y_off].
    #[allow(clippy::too_many_arguments)]
    pub fn moe_at(&mut self, bank: &'a crate::experts::Bank, x: &'a Buffer, x_off: usize, route: &'a Buffer, r_off: usize, gu: &'a Buffer, act: &'a Buffer, y: &'a Buffer, y_off: usize, used: usize) {
        self.moe_tokens(bank, x, x_off, 0, route, r_off, 0, gu, act, y, y_off, 0, used, 1, None);
    }
    /// `moe_at` for `tokens` tokens at once: inputs `xs` apart, routes `rs` words apart,
    /// outputs `ys` apart (gu and act per (token, choice)).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_tokens(&mut self, bank: &'a crate::experts::Bank, x: &'a Buffer, x_off: usize, xs: usize, route: &'a Buffer, r_off: usize, rs: usize, gu: &'a Buffer, act: &'a Buffer, y: &'a Buffer, y_off: usize, ys: usize, used: usize, tokens: usize, part: Option<&'a Buffer>) {
        let Some(w) = &bank.w else {
            return self.ew(9, bank.d * tokens, act, 0, act, 0, y, y_off, 0.0);
        };
        let per = 128 / self.o.q.lanes as usize;
        let c = |mode: u32, xo: usize, yo: usize| {
            let mut v = bank.constants(mode, used).to_vec();
            v.extend([xo as u32, r_off as u32, yo as u32, tokens as u32, xs as u32, rs as u32, ys as u32]);
            v.extend(bank.extras());
            v
        };
        let wx = bank.xbuf.as_deref().unwrap_or(w);
        let b = vec![w, x, gu, &self.o.q.tables, route, &bank.slots, wx];
        self.push(&self.o.qmoe, b, c(0, x_off, 0), [(2 * bank.ff).div_ceil(per) as u32, (used * tokens) as u32, 1]);
        self.push(&self.o.glu, vec![gu, act], vec![bank.ff as u32, (used * tokens) as u32, f(bank.clamp)], groups(bank.ff * used * tokens, 256));
        match part {
            Some(part) => {
                let b = vec![w, act, part, &self.o.q.tables, route, &bank.slots, wx];
                self.push(&self.o.qmoe, b, c(3, 0, 0), [bank.d.div_ceil(per) as u32, (used * tokens) as u32, 1]);
                // eg = the sum over the device-held choices (route rows rs words apart).
                self.push(
                    &self.o.ksum,
                    vec![part, y, route, &bank.slots],
                    vec![bank.d as u32, used as u32, tokens as u32, rs as u32],
                    groups(bank.d * tokens, 256),
                );
                let _ = (y_off, ys);
            }
            None => {
                let b = vec![w, act, y, &self.o.q.tables, route, &bank.slots, wx];
                self.push(&self.o.qmoe, b, c(1, 0, y_off), [bank.d.div_ceil(per) as u32, tokens as u32, 1]);
            }
        }
    }
    /// The device's experts of a bank for a batch (qmoeb.comp): `ent` holds up to
    /// `groups_max` groups (slot, count, first), then entries from offsets[0] and weights
    /// from offsets[1]. x rows `xs` apart; gu, act and part per (token, choice); eg the sum
    /// over the device-held choices (route rows `rs` words apart).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_batch(
        &mut self,
        bank: &'a crate::experts::Bank,
        x: &'a Buffer,
        xs: usize,
        ent: &'a Buffer,
        groups_max: usize,
        offsets: [usize; 2],
        gu: &'a Buffer,
        act: &'a Buffer,
        part: &'a Buffer,
        route: &'a Buffer,
        rs: usize,
        eg: &'a Buffer,
        used: usize,
        tokens: usize,
    ) {
        let Some(w) = &bank.w else {
            return self.ew(9, bank.d * tokens, part, 0, part, 0, eg, 0, 0.0);
        };
        let per = 128 / self.o.q.lanes as usize;
        let c = |mode: u32| {
            let mut v = bank.constants(mode, used).to_vec();
            v.extend([xs as u32, offsets[0] as u32, offsets[1] as u32]);
            v.extend(bank.extras());
            v
        };
        let wx = bank.xbuf.as_deref().unwrap_or(w);
        let g = groups_max.min(256) as u32;
        self.push(&self.o.qmoeb, vec![w, x, gu, &self.o.q.tables, ent, wx], c(0), [(2 * bank.ff).div_ceil(per) as u32, g, 1]);
        self.push(&self.o.glu, vec![gu, act], vec![bank.ff as u32, (used * tokens) as u32, f(bank.clamp)], groups(bank.ff * used * tokens, 256));
        self.push(&self.o.qmoeb, vec![w, act, part, &self.o.q.tables, ent, wx], c(1), [bank.d.div_ceil(per) as u32, g, 1]);
        self.push(
            &self.o.ksum,
            vec![part, eg, route, &bank.slots],
            vec![bank.d as u32, used as u32, tokens as u32, rs as u32],
            groups(bank.d * tokens, 256),
        );
    }
    /// Half of a hybrid moe_batch: the device's groups (`stream` None: the bank's slots and
    /// extras), or groups whose slots index records in a buffer from a word (streamed
    /// experts) and then the sum over the choices the mask marks (mask[e] != u32::MAX).
    /// Each half's SwiGLU covers every row (the other half's are recomputed alike).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_batch_part(
        &mut self,
        bank: &'a crate::experts::Bank,
        x: &'a Buffer,
        xs: usize,
        ent: &'a Buffer,
        stream: Option<(&'a Buffer, usize, &'a Buffer)>,
        groups_max: usize,
        offsets: [usize; 2],
        gu: &'a Buffer,
        act: &'a Buffer,
        part: &'a Buffer,
        route: &'a Buffer,
        rs: usize,
        eg: &'a Buffer,
        used: usize,
        tokens: usize,
    ) {
        let per = 128 / self.o.q.lanes as usize;
        let c = |mode: u32, extras: [u32; 2]| {
            let mut v = bank.constants(mode, used).to_vec();
            v.extend([xs as u32, offsets[0] as u32, offsets[1] as u32]);
            v.extend(extras);
            v
        };
        let g = groups_max.min(256) as u32;
        let (w, wx, extras) = match stream {
            Some((buf, off, _)) => (buf, buf, [0, off as u32]),
            None => match &bank.w {
                Some(w) => (w, bank.xbuf.as_deref().unwrap_or(w), bank.extras()),
                None => return,
            },
        };
        self.push(&self.o.qmoeb, vec![w, x, gu, &self.o.q.tables, ent, wx], c(0, extras), [(2 * bank.ff).div_ceil(per) as u32, g, 1]);
        self.push(&self.o.glu, vec![gu, act], vec![bank.ff as u32, (used * tokens) as u32, f(bank.clamp)], groups(bank.ff * used * tokens, 256));
        self.push(&self.o.qmoeb, vec![w, act, part, &self.o.q.tables, ent, wx], c(1, extras), [bank.d.div_ceil(per) as u32, g, 1]);
        if let Some((_, _, mask)) = stream {
            self.push(&self.o.ksum, vec![part, eg, route, mask], vec![bank.d as u32, used as u32, tokens as u32, rs as u32], groups(bank.d * tokens, 256));
        }
    }
    /// A batch's routing grouped by expert (group.comp) into `lists`, counts into `usage`.
    #[allow(clippy::too_many_arguments)]
    pub fn group(&mut self, route: &'a Buffer, lists: &'a Buffer, usage: &'a Buffer, tokens: usize, used: usize, experts: usize, rs: usize, lp: usize) {
        self.push(&self.o.group, vec![route, lists, usage], vec![tokens as u32, used as u32, experts as u32, rs as u32, lp as u32], [1, 1, 1]);
    }
    /// The batch's used experts of `bank` held on the host, in expert order, into `hl`.
    pub fn hostlist(&mut self, bank: &'a crate::experts::Bank, lists: &'a Buffer, hl: &'a Buffer, experts: usize) {
        self.push(&self.o.hostlist, vec![lists, &bank.slots, hl], vec![experts as u32], [1, 1, 1]);
    }
    /// Copies host experts hl[base..base + count) of `bank` (from its arena) to records of
    /// `dst` from word `dst_base` (stage.comp).
    pub fn stage(&mut self, bank: &'a crate::experts::Bank, hl: &'a Buffer, base: usize, count: usize, dst: &'a Buffer, dst_base: usize, experts: usize) {
        let a0 = bank.arena[0].buffer();
        let a1 = bank.arena.get(1).map_or(a0, |a| a.buffer());
        self.push(
            &self.o.stage,
            vec![a0, a1, dst, hl],
            vec![bank.rec_words as u32, bank.per_chunk as u32, experts as u32, base as u32, dst_base as u32],
            [bank.rec_words.div_ceil(4096) as u32, count as u32, 1],
        );
    }
    /// A source's experts for a batch on cooperative matrices (qmec.comp): records `w`
    /// (record y = order[order_off + y], `count` of them); `host`: skip device-held ones.
    #[allow(clippy::too_many_arguments)]
    pub fn qmec(
        &mut self,
        bank: &'a crate::experts::Bank,
        mode: u32,
        w: &'a Buffer,
        order: &'a Buffer,
        order_off: usize,
        count: usize,
        host: bool,
        x: &'a Buffer,
        xs: usize,
        y: &'a Buffer,
        lists: &'a Buffer,
        tokens: usize,
        experts: usize,
        rec_base: usize,
    ) {
        let kind = if mode == 0 { bank.gkind } else { bank.dkind }.gguf_id();
        let Some(k) = self.o.qmec_kind(kind) else { return };
        let rows = if mode == 0 { 2 * bank.ff } else { bank.d };
        self.push(
            k,
            vec![w, x, y, &self.o.q.tables, order, lists, &bank.slots],
            vec![
                mode,
                kind,
                bank.ff as u32,
                bank.d as u32,
                bank.used as u32,
                experts as u32,
                bank.rec_words as u32,
                bank.up_off as u32,
                bank.down_off as u32,
                xs as u32,
                host as u32,
                order_off as u32,
                rec_base as u32,
                f(bank.clamp),
            ],
            [rows.div_ceil(128) as u32, count as u32, tokens.div_ceil(64) as u32],
        );
    }
    /// ecomb over the choices the mask marks (ecombm.comp).
    #[allow(clippy::too_many_arguments)]
    pub fn ecomb_masked(&mut self, part: &'a Buffer, y: &'a Buffer, route: &'a Buffer, lists: &'a Buffer, mask: &'a Buffer, n: usize, used: usize, tokens: usize, rs: usize, experts: usize, lp: usize) {
        self.push(&self.o.ecombm, vec![part, y, route, lists, mask], vec![n as u32, used as u32, tokens as u32, rs as u32, experts as u32, lp as u32], groups(n * tokens, 256));
    }
    /// A batch's routed sums from qmec's outputs (ecomb.comp).
    #[allow(clippy::too_many_arguments)]
    pub fn ecomb(&mut self, part: &'a Buffer, y: &'a Buffer, route: &'a Buffer, lists: &'a Buffer, n: usize, used: usize, tokens: usize, rs: usize, experts: usize, lp: usize) {
        self.push(
            &self.o.ecomb,
            vec![part, y, route, lists],
            vec![n as u32, used as u32, tokens as u32, rs as u32, experts as u32, lp as u32],
            groups(n * tokens, 256),
        );
    }
    /// The `k` largest of `n` logits from float `at` as (value, id) pairs into `out` at word
    /// `out_at` (through `a` and `b`, each at least (n/1024 + 1) * k pairs).
    #[allow(clippy::too_many_arguments)]
    pub fn topk(&mut self, logits: &'a Buffer, at: usize, n: usize, k: usize, a: &'a Buffer, b: &'a Buffer, out: &'a Buffer, out_at: usize) {
        let mut count = n;
        let mut src = logits;
        let mut flags = 0;
        let mut turn = 0;
        let mut off = at;
        loop {
            let groups = count.div_ceil(1024);
            let last = groups == 1;
            let dst = if last { out } else if turn % 2 == 0 { a } else { b };
            let o = if last { out_at } else { 0 };
            self.push(&self.o.topk, vec![src, dst], vec![count as u32, k as u32, flags, off as u32, o as u32], [groups as u32, 1, 1]);
            if last {
                return;
            }
            count = groups * k;
            src = dst;
            flags = 1;
            off = 0;
            turn += 1;
        }
    }
}
