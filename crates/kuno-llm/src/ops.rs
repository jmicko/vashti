//! The device's kernels besides the products (`quant`), and recording a pass of them.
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
    pub attn: Kernel,
    pub router: Kernel,
    pub ple: Kernel,
    pub qmoe: Kernel,
    pub glu: Kernel,
    pub topk: Kernel,
}

impl Ops {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let k = |spv: &[u8], b, c| gpu.kernel(spv, b, c, None);
        Ok(Self {
            q: quant::Kernels::new(gpu)?,
            rmsnorm: k(include_bytes!("../shaders/rmsnorm.spv"), 3, 9)?,
            ew: k(include_bytes!("../shaders/ew.spv"), 3, 6)?,
            hcmix: k(include_bytes!("../shaders/hcmix.spv"), 3, 3)?,
            hccomb: k(include_bytes!("../shaders/hccomb.spv"), 3, 4)?,
            conv: k(include_bytes!("../shaders/conv.spv"), 4, 6)?,
            gdn: k(include_bytes!("../shaders/gdn.spv"), 6, 4)?,
            rope: k(include_bytes!("../shaders/rope.spv"), 2, 5)?,
            copy: k(include_bytes!("../shaders/copy.spv"), 2, 3)?,
            attn: k(include_bytes!("../shaders/attn.spv"), 7, 10)?,
            router: k(include_bytes!("../shaders/router.spv"), 2, 6)?,
            ple: k(include_bytes!("../shaders/ple.spv"), 6, 5)?,
            qmoe: gpu.kernel(include_bytes!("../shaders/qmoe.spv"), 6, 9, Some(gpu.subgroup().unwrap_or(32).clamp(8, 128)))?,
            glu: k(include_bytes!("../shaders/glu.spv"), 2, 2)?,
            topk: k(include_bytes!("../shaders/topk.spv"), 2, 4)?,
        })
    }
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
    fn push(&mut self, kernel: &'a Kernel, buffers: Vec<&'a Buffer>, constants: Vec<u32>, groups: [u32; 3]) {
        let label = self.label;
        self.ops.push(Op { label, independent: false, kernel, buffers, constants, groups });
    }
    /// The next step needs nothing the last one wrote (and writes nothing it reads).
    pub fn indep(&mut self) {
        if let Some(op) = self.ops.last_mut() {
            op.independent = true;
        }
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
        (steps, self.ops.iter().map(|o| o.independent).collect())
    }
    /// Submits the pass once `waits` are reached.
    ///
    /// # Safety
    ///
    /// The buffers stay alive until the returned `Passing` is waited for or dropped, and
    /// the timelines reach their values.
    pub unsafe fn submit(&self, gpu: &Gpu, waits: &[(&Timeline, u64)]) -> Result<Passing> {
        let (steps, independent) = self.steps();
        // SAFETY: as the caller guarantees.
        unsafe { gpu.pass_sync(false, &steps, &independent, waits, &[]) }
    }
    /// Whether passes are being profiled (they then run one at a time).
    pub fn profiling() -> bool {
        PROFILE.lock().map(|p| p.is_some()).unwrap_or(false)
    }
    /// The next steps' name in profiles.
    pub fn label(&mut self, label: &'static str) {
        self.label = label;
    }
    /// y[y_off..] (+)= m (expert `e`) . x[x_off..]
    pub fn mv(&mut self, m: &'a QMat, e: usize, x: &'a Buffer, x_off: usize, y: &'a Buffer, y_off: usize, add: bool) {
        let c = m.constants(e, x_off, y_off, add);
        let per = self.o.q.rows_per_group(&c);
        self.push(&self.o.q.qmv, vec![&m.buffer, x, y, &self.o.q.tables], c.to_vec(), groups(m.rows, per));
    }
    /// RMS norm of `count` groups (see rmsnorm.comp).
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
        scale: f32,
    ) {
        self.push(
            &self.o.rmsnorm,
            vec![x, y, gamma],
            vec![width as u32, flags, f(eps), x_off as u32, x_stride as u32, y_off as u32, y_stride as u32, 0, f(scale)],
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
    pub fn copy(&mut self, n: usize, x: &'a Buffer, x_off: usize, y: &'a Buffer, y_off: usize) {
        self.push(&self.o.copy, vec![x, y], vec![n as u32, x_off as u32, y_off as u32], groups(n, 256));
    }
    pub fn hcmix(&mut self, norm: &'a Buffer, up: &'a Buffer, y: &'a Buffer, width: usize, streams: usize) {
        self.push(&self.o.hcmix, vec![norm, up, y], vec![width as u32, streams as u32, 0], groups(width, 256));
    }
    pub fn hccomb(&mut self, res: &'a Buffer, out: &'a Buffer, inj: &'a Buffer, i_off: usize, width: usize, streams: usize) {
        self.push(
            &self.o.hccomb,
            vec![res, out, inj],
            vec![width as u32, streams as u32, 0, i_off as u32],
            groups(width * streams, 256),
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub fn conv(&mut self, x: &'a Buffer, y: &'a Buffer, w: &'a Buffer, hist: &'a Buffer, channels: usize, kernel: usize, dilation: usize, silu: bool) {
        self.push(
            &self.o.conv,
            vec![x, y, w, hist],
            vec![channels as u32, kernel as u32, dilation as u32, silu as u32, 0, 0],
            groups(channels, 256),
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub fn gdn(&mut self, u: &'a Buffer, ab: &'a Buffer, prm: &'a Buffer, z: &'a Buffer, state: &'a Buffer, o: &'a Buffer, heads: usize, key_heads: usize, eps: f32) {
        self.push(
            &self.o.gdn,
            vec![u, ab, prm, z, state, o],
            vec![heads as u32, key_heads as u32, f(eps), 0],
            [heads as u32, 1, 1],
        );
    }
    #[allow(clippy::too_many_arguments)]
    pub fn rope(&mut self, x: &'a Buffer, x_off: usize, table: &'a Buffer, heads: usize, head_dim: usize, rot: usize, pos: usize) {
        self.push(
            &self.o.rope,
            vec![x, table],
            vec![heads as u32, head_dim as u32, rot as u32, x_off as u32, pos as u32],
            groups(heads * rot / 2, 64),
        );
    }
    /// Attention of `heads` queries over the first `n` cached positions (attn.comp), the output
    /// gated by `gate` (stride gstride from g_off) when gstride > 0.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &mut self,
        q: &'a Buffer,
        k: &'a Buffer,
        v: &'a Buffer,
        logits: &'a Buffer,
        stride: usize,
        out: &'a Buffer,
        gate: &'a Buffer,
        g_off: usize,
        gstride: usize,
        sel: Option<&'a Buffer>,
        heads: usize,
        kv_heads: usize,
        dim: usize,
        n: usize,
    ) {
        let s = sel.unwrap_or(gate);
        let c = |phase: u32| {
            vec![
                phase,
                heads as u32,
                kv_heads as u32,
                dim as u32,
                n as u32,
                f(1.0 / (dim as f32).sqrt()),
                stride as u32,
                gstride as u32,
                g_off as u32,
                sel.is_some() as u32,
            ]
        };
        let b = vec![q, k, v, logits, out, gate, s];
        self.push(&self.o.attn, b.clone(), c(0), [n.div_ceil(256) as u32, heads as u32, 1]);
        self.push(&self.o.attn, b.clone(), c(1), [heads as u32, 1, 1]);
        self.push(&self.o.attn, b, c(2), [heads as u32, 1, 1]);
    }
    /// The router's choice into `out` (ids, weights, then `seq` when not 0).
    pub fn router(&mut self, logits: &'a Buffer, out: &'a Buffer, n: usize, k: usize, normalize: bool, seq: u32) {
        self.push(&self.o.router, vec![logits, out], vec![n as u32, k as u32, normalize as u32, 0, 0, seq], [1, 1, 1]);
    }
    #[allow(clippy::too_many_arguments)]
    pub fn ple(&mut self, res: &'a Buffer, key: &'a Buffer, value: &'a Buffer, prm: &'a Buffer, cw: &'a Buffer, hist: &'a Buffer, width: usize, streams: usize, kernel: usize, dilation: usize, eps: f32) {
        self.push(
            &self.o.ple,
            vec![res, key, value, prm, cw, hist],
            vec![width as u32, streams as u32, kernel as u32, dilation as u32, f(eps)],
            [streams as u32, 1, 1],
        );
    }
    /// The device's experts of a bank (qmoe.comp): gate|up into `gu`, SwiGLU into `act`, the
    /// weighted down sum into `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe(&mut self, bank: &'a crate::experts::Bank, x: &'a Buffer, route: &'a Buffer, gu: &'a Buffer, act: &'a Buffer, y: &'a Buffer, used: usize) {
        let Some(w) = &bank.w else { return };
        let per = 128 / self.o.q.lanes as usize;
        let b = vec![w, x, gu, &self.o.q.tables, route, &bank.slots];
        self.push(&self.o.qmoe, b, bank.constants(0, used).to_vec(), [(2 * bank.ff).div_ceil(per) as u32, used as u32, 1]);
        self.push(&self.o.glu, vec![gu, act], vec![bank.ff as u32, used as u32], groups(bank.ff * used, 256));
        let b = vec![w, act, y, &self.o.q.tables, route, &bank.slots];
        self.push(&self.o.qmoe, b, bank.constants(1, used).to_vec(), [bank.d.div_ceil(per) as u32, 1, 1]);
    }
    /// The `k` largest of `n` logits as (value, id) pairs into `out` (through `a` and `b`,
    /// each at least (n/1024 + 1) * k pairs).
    pub fn topk(&mut self, logits: &'a Buffer, n: usize, k: usize, a: &'a Buffer, b: &'a Buffer, out: &'a Buffer) {
        let mut count = n;
        let mut src = logits;
        let mut flags = 0;
        let mut turn = 0;
        loop {
            let groups = count.div_ceil(1024);
            let dst = if groups == 1 { out } else if turn % 2 == 0 { a } else { b };
            self.push(&self.o.topk, vec![src, dst], vec![count as u32, k as u32, flags, 0], [groups as u32, 1, 1]);
            if groups == 1 {
                return;
            }
            count = groups * k;
            src = dst;
            flags = 1;
            turn += 1;
        }
    }
}
