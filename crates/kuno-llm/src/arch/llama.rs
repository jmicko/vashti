//! Dense llama-family transformers (GGUF `llama`: Llama 2/3, Mistral and their fine-tunes),
//! wholly on the device: per block RMS norm, grouped-query attention with llama's rotary
//! pairs over f32 caches, RMS norm and a SwiGLU feed-forward. Prompts run in batches (the
//! products on cooperative matrices), steps a token at a time.
use kuno_image::engine::gpu::{Buffer, Gpu, Mapped, bytes_of};

use crate::model::TOP_CANDIDATES;
use crate::ops::{Ops, Pass};
use crate::quant::{QMat, upload};
use crate::{Gguf, Result};

/// Tokens a forward runs at most.
pub const MAX_BATCH: usize = 512;
/// Blocks a pass records (see `forward`).
const CHUNK: usize = 8;
/// Saved points kept.
pub const POINTS: usize = 2;
/// Token rows the products may write past a batch (cooperative matrices pad to 8; 64 to be
/// safe with every kernel).
const PAD: usize = 64;
/// The caches grow (and shrink) in steps of this many positions: memory for the context a
/// conversation uses, not the most it may use.
pub const KV_STEP: usize = 4096;

fn zeros(gpu: &Gpu, n: usize) -> Result<Buffer> {
    upload(gpu, bytes_of(&vec![0f32; n.max(4)]))
}

#[derive(Clone, Debug)]
pub struct Dims {
    pub n: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rot: usize,
    pub ff: usize,
    pub vocab: usize,
    pub eps: f32,
}

impl Dims {
    pub fn read(g: &Gguf) -> Result<Self> {
        let n = g.uint(".embedding_length")?;
        let heads = g.uint(".attention.head_count")?;
        let head_dim = g.uint(".attention.key_length").unwrap_or(n / heads);
        if g.uint(".attention.value_length").unwrap_or(head_dim) != head_dim {
            return Err("model_architecture_unsupported");
        }
        let vocab = g.file.tensor("token_embd.weight").ok_or("model_tensor_missing")?.info().row_count() as usize;
        Ok(Self {
            n,
            layers: g.uint(".block_count")?,
            heads,
            kv_heads: g.uint(".attention.head_count_kv").unwrap_or(heads),
            head_dim,
            rot: g.uint(".rope.dimension_count").unwrap_or(head_dim),
            ff: g.uint(".feed_forward_length")?,
            vocab,
            eps: g.float(".attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
        })
    }
    fn q(&self) -> usize {
        self.heads * self.head_dim
    }
    fn kv(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

/// The feed-forward's gate and up products: one stacked matrix, else two.
enum Gu {
    One(QMat),
    Two(QMat, QMat),
}

/// The attention's input products: one q|k|v matrix where their formats agree, else three.
enum Qkv {
    One(QMat),
    Three(QMat, QMat, QMat),
}

struct Block {
    attn_norm: Buffer,
    qkv: Qkv,
    o: QMat,
    ffn_norm: Buffer,
    /// gate|up stacked (rows [0, ff) gate, [ff, 2ff) up) where their formats agree.
    gu: Gu,
    down: QMat,
    kc: Buffer,
    vc: Buffer,
}

struct Scratch {
    x: Buffer,
    xn: Buffer,
    q: Buffer,
    att: Buffer,
    tmp: Buffer,
    gu: Buffer,
    g: Buffer,
    logits: Buffer,
    /// A batch's product inputs as q8_1 (mm_q8).
    xqb: Buffer,
    /// A single token's product input as q8_1 (blocks of four: 144 bytes per 128 values).
    xq: Buffer,
    /// Decoding attention's partial sums per head and 256-position split.
    part: Buffer,
    top_a: Buffer,
    top_b: Buffer,
}

pub struct Llama<'g> {
    g: &'g Gguf,
    pub dims: Dims,
    gpu: Gpu,
    o: Ops,
    blocks: Vec<Block>,
    out_norm: Buffer,
    output: QMat,
    rope: Buffer,
    s: Scratch,
    emb: Mapped,
    cand: Mapped,
    rows: kuno_text::gguf::PositionalReader<'g>,
    max_positions: usize,
    /// Positions the caches hold now (a multiple of KV_STEP, at most max_positions).
    capacity: usize,
    pos: usize,
    history: Vec<u32>,
    /// The token each cache position holds (u32::MAX: none).
    written: Vec<u32>,
    points: [Option<usize>; POINTS],
    /// The caches hold halves.
    kv16: bool,
    /// Orders a forward's passes (values from `tv`).
    tl: kuno_image::engine::gpu::Timeline,
    tv: u64,
}

/// A product of `t` token rows: single tokens on llama.cpp's mat-vec kernels (KUNO_LLM_OWN_MV:
/// the engine's own).
#[allow(clippy::too_many_arguments)]
fn prod<'a>(p: &mut Pass<'a>, m: &'a QMat, x: &'a Buffer, x_off: usize, xs: usize, y: &'a Buffer, y_off: usize, ys: usize, t: usize, ggml: bool) {
    if t == 1 && ggml {
        p.mv_ggml(m, x, x_off, y, y_off);
    } else {
        p.mvt(m, x, x_off, xs, y, y_off, ys, t);
    }
}

/// One token's product y (+)= W x: from x's q8_1 copy `xq` with `q8` where the format has an
/// integer-dot kernel, else from x (f32) on llama.cpp's float kernel.
#[allow(clippy::too_many_arguments)]
fn mvx<'a>(p: &mut Pass<'a>, m: &'a QMat, x: &'a Buffer, xq: &'a Buffer, y: &'a Buffer, y_off: usize, add: bool, q8: bool) {
    if q8 && p.mv_q8(m, xq, y, y_off, add) {
        return;
    }
    if add { p.mv_ggml_add(m, x, 0, y, y_off) } else { p.mv_ggml(m, x, 0, y, y_off) }
}

impl<'g> Llama<'g> {
    pub fn new(g: &'g Gguf, gpu: Gpu, max_positions: usize) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let stamp = |what: &str| if std::env::var_os("KUNO_LLM_LOAD_TIMES").is_some() { eprintln!("load {what}: {:.2}s", t0.elapsed().as_secs_f64()) };
        let dm = Dims::read(g)?;
        if dm.head_dim > 256 || dm.rot > dm.head_dim || dm.heads % dm.kv_heads != 0 {
            return Err("model_architecture_unsupported");
        }
        let o = Ops::new(&gpu)?;
        stamp("kernels");
        let reader = g.file.positional_reader().map_err(|_| "model_read_failed")?;
        let mat = |name: &str| -> Result<QMat> { QMat::load(&gpu, g, &reader, &[name]) };
        let vec = |name: &str| -> Result<Buffer> { upload(&gpu, bytes_of(&g.vector(name)?)) };
        // f16 caches where the attention kernels take them (KUNO_LLM_KV32: f32).
        let kv16 = o.flash2.is_some() && crate::ops::flash_decode_groups(dm.heads, dm.kv_heads, dm.head_dim) && std::env::var_os("KUNO_LLM_KV32").is_none();
        // (KUNO_LLM_KV_STATIC: the whole context from the start, as before growing caches.)
        let capacity = if std::env::var_os("KUNO_LLM_KV_STATIC").is_some() { max_positions } else { KV_STEP.min(max_positions) };
        let cache = (capacity + PAD) * dm.kv() / if kv16 { 2 } else { 1 };
        // Blocks read in parallel (positional reads straight into the staging memory).
        use rayon::prelude::*;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().map_err(|_| "native_load_failed")?;
        let blocks = pool.install(|| (0..dm.layers)
            .into_par_iter()
            .map(|l| {
                let b = |s: &str| format!("blk.{l}.{s}.weight");
                Ok(Block {
                    attn_norm: vec(&b("attn_norm"))?,
                    qkv: match QMat::load(&gpu, g, &reader, &[&b("attn_q"), &b("attn_k"), &b("attn_v")]) {
                        Ok(m) if std::env::var_os("KUNO_LLM_NO_QKV").is_none() => Qkv::One(m),
                        _ => Qkv::Three(mat(&b("attn_q"))?, mat(&b("attn_k"))?, mat(&b("attn_v"))?),
                    },
                    o: mat(&b("attn_output"))?,
                    ffn_norm: vec(&b("ffn_norm"))?,
                    gu: match QMat::load(&gpu, g, &reader, &[&b("ffn_gate"), &b("ffn_up")]) {
                        Ok(m) => Gu::One(m),
                        _ => Gu::Two(mat(&b("ffn_gate"))?, mat(&b("ffn_up"))?),
                    },
                    down: mat(&b("ffn_down"))?,
                    kc: zeros(&gpu, cache)?,
                    vc: zeros(&gpu, cache)?,
                })
            })
            .collect::<Result<Vec<_>>>())?;
        stamp("blocks");
        let output = if g.has("output.weight") { mat("output.weight")? } else { mat("token_embd.weight")? };
        // cos/sin per position; Llama 3's frequency factors (rope_freqs) divide the
        // frequencies when the file has them.
        let theta = g.float(".rope.freq_base").unwrap_or(10000.0);
        let half = dm.rot / 2;
        let factors = if g.has("rope_freqs.weight") { g.vector("rope_freqs.weight")? } else { vec![1.0; half] };
        let mut table = Vec::with_capacity(max_positions * half * 2);
        for p in 0..max_positions {
            for (i, f) in factors.iter().enumerate().take(half) {
                let freq = theta.powf(-((2 * i) as f32) / dm.rot as f32) / f;
                let (s, c) = (p as f32 * freq).sin_cos();
                table.push(c);
                table.push(s);
            }
        }
        let rope = upload(&gpu, bytes_of(&table))?;
        stamp("output, rope");
        let t = MAX_BATCH + PAD;
        let s = Scratch {
            x: zeros(&gpu, t * dm.n)?,
            xn: zeros(&gpu, t * dm.n)?,
            q: zeros(&gpu, t * (dm.q() + 2 * dm.kv()))?,
            att: zeros(&gpu, t * dm.q())?,
            tmp: zeros(&gpu, t * dm.n)?,
            gu: zeros(&gpu, t * 2 * dm.ff)?,
            g: zeros(&gpu, t * dm.ff)?,
            logits: zeros(&gpu, dm.vocab)?,
            xqb: zeros(&gpu, (MAX_BATCH + PAD) * (dm.ff.max(dm.n).max(dm.q()).div_ceil(128) + 1) * 36)?,
            xq: zeros(&gpu, (dm.ff.max(dm.n).max(dm.q()).div_ceil(128) + 1) * 36)?,
            part: zeros(&gpu, dm.heads * max_positions.div_ceil(16) * (dm.head_dim + 2))?,
            top_a: zeros(&gpu, 2 * (dm.vocab / 1024 + 1) * TOP_CANDIDATES)?,
            top_b: zeros(&gpu, 2 * (dm.vocab / 1024 + 1) * TOP_CANDIDATES)?,
        };
        let tl = gpu.timeline()?;
        Ok(Self {
            g,
            emb: gpu.mapped((MAX_BATCH * dm.n * 4) as u64)?,
            cand: gpu.mapped((2 * TOP_CANDIDATES * 4) as u64)?,
            rows: g.file.positional_reader().map_err(|_| "model_read_failed")?,
            out_norm: vec("output_norm.weight")?,
            output,
            rope,
            s,
            blocks,
            o,
            gpu,
            max_positions,
            capacity,
            pos: 0,
            history: Vec::new(),
            written: vec![u32::MAX; max_positions],
            points: [None; POINTS],
            tl,
            tv: 0,
            kv16,
            dims: dm,
        })
    }

    /// The tokens' embeddings into `emb` (rows read in parallel).
    fn embed(&self, tokens: &[u32]) -> Result<()> {
        use rayon::prelude::*;
        let n = self.dims.n;
        let view = self.g.file.tensor("token_embd.weight").ok_or("model_tensor_missing")?;
        let info = view.info();
        let rb = info.row_bytes() as usize;
        let dtype = info.dtype();
        let rows: Vec<Vec<f32>> = tokens
            .par_iter()
            .map(|&tok| {
                let mut bytes = vec![0u8; rb];
                self.rows.read_range_direct(view, tok as u64 * rb as u64, &mut bytes).map_err(|_| "model_read_failed")?;
                let m = crate::Matrix { dtype, rows: 1, cols: n, row_bytes: rb, bytes };
                let mut row = vec![0f32; n];
                m.decode_row(0, &mut row)?;
                Ok(row)
            })
            .collect::<Result<_>>()?;
        let flat: Vec<f32> = rows.concat();
        self.gpu.write_mapped(&self.emb, 0, &flat)
    }

    /// Runs `tokens` (at most MAX_BATCH) at the next positions; `candidates()` then holds the
    /// last token's most probable next tokens.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<()> {
        let t = tokens.len();
        let dm = self.dims.clone();
        if t == 0 || t > MAX_BATCH || self.pos + t > self.max_positions || tokens.iter().any(|&x| x as usize >= dm.vocab) {
            return Err("native_context_exceeded");
        }
        if self.pos + t > self.capacity {
            self.resize((self.pos + t).next_multiple_of(KV_STEP).min(self.max_positions))?;
        }
        self.embed(tokens)?;
        let (n, qd, kvd, ff, pos) = (dm.n, dm.q(), dm.kv(), dm.ff, self.pos);
        let qr = qd + 2 * kvd;
        let s = &self.s;
        let ggml = std::env::var_os("KUNO_LLM_OWN_MV").is_none();
        // Single tokens' products from q8_1 inputs (llama.cpp's integer-dot kernels).
        let q8 = t == 1 && ggml && self.o.quantize.is_some();
        // Batches' products from q8_1 rows on llama.cpp's mul_mmq (opt-in KUNO_LLM_MMQ: slower
        // than qmmc on the B70, 1.43 vs 0.88 s at 1.6K tokens).
        let mmq = t >= 16 && self.o.quantize.is_some() && std::env::var_os("KUNO_LLM_MMQ").is_some();
        // Else from 128 tokens on llama.cpp's cooperative-matrix mul_mm (KUNO_LLM_NO_MMC: qmmc;
        // B70, Llama 3.1 8B: 446 tokens 0.22 -> 0.15 s, 1.6K 0.89 -> 0.63 s, 6.5K 4.94 -> 3.82 s;
        // qmmc stays faster below ~128).
        let mmc = !mmq && t >= 128 && std::env::var_os("KUNO_LLM_NO_MMC").is_none();
        // Passes of CHUNK blocks, each submitted once recorded (the device starts while the
        // host records the rest), in order by the timeline.
        let profiling = Pass::profiling();
        let mut running: Vec<(Pass, Option<kuno_image::engine::gpu::Passing>)> = Vec::new();
        let mut p = Pass::new(&self.o);
        p.copy(n * t, 1, self.emb.buffer(), 0, 0, &s.x, 0, 0);
        for (l, b) in self.blocks.iter().enumerate() {
            if l > 0 && l % CHUNK == 0 {
                let done = std::mem::replace(&mut p, Pass::new(&self.o));
                running.push(self.launch(done, running.len(), profiling)?);
            }
            if t == 1 && ggml {
                self.step_block(&mut p, b, pos, q8);
                continue;
            }
            p.label("norm");
            p.rmsnorm(&s.x, 0, n, &s.xn, 0, n, &b.attn_norm, n, t, 0, dm.eps, 1);
            // q|k|v rows (qr apart), k and v then copied into the caches.
            p.label("qkv");
            if mmq {
                p.quantize_q8(&s.xn, &s.xqb, t * n);
            }
            match &b.qkv {
                Qkv::One(m) if mmq && p.mm_q8(m, &s.xqb, &s.q, qr, t) => {}
                Qkv::One(m) if mmc && p.mm_cm(m, &s.xn, &s.q, qr, t) => {}
                Qkv::One(m) => prod(&mut p, m, &s.xn, 0, n, &s.q, 0, qr, t, ggml),
                Qkv::Three(q, k, v) => {
                    prod(&mut p, q, &s.xn, 0, n, &s.q, 0, qr, t, ggml);
                    p.indep();
                    prod(&mut p, k, &s.xn, 0, n, &s.q, qd, qr, t, ggml);
                    p.indep();
                    prod(&mut p, v, &s.xn, 0, n, &s.q, qd + kvd, qr, t, ggml);
                }
            }
            p.label("rope");
            p.rope_mode(&s.q, 0, qr, &self.rope, dm.heads, dm.head_dim, dm.rot, pos, t, 1);
            p.indep();
            p.rope_mode(&s.q, qd, qr, &self.rope, dm.kv_heads, dm.head_dim, dm.rot, pos, t, 1);
            if self.kv16 {
                p.copy_half(kvd, t, &s.q, qd, qr, &b.kc, pos * kvd, kvd);
                p.indep();
                p.copy_half(kvd, t, &s.q, qd + kvd, qr, &b.vc, pos * kvd, kvd);
            } else {
                p.copy(kvd, t, &s.q, qd, qr, &b.kc, pos * kvd, kvd);
                p.indep();
                p.copy(kvd, t, &s.q, qd + kvd, qr, &b.vc, pos * kvd, kvd);
            }
            p.label("attend");
            if t == 1 {
                p.flash_decode_q8(&s.q, &b.kc, &b.vc, &s.part, &s.att, None, None, self.kv16, dm.heads, dm.kv_heads, dm.head_dim, pos + 1, self.max_positions.div_ceil(16));
            } else {
                p.flash_blocked(&s.q, qr, &b.kc, &b.vc, &s.att, qd, dm.heads, dm.kv_heads, dm.head_dim, pos, t, self.kv16);
            }
            p.label("o");
            if t == 1 && ggml {
                p.mv_ggml_add(&b.o, &s.att, 0, &s.x, 0);
            } else {
                if mmq {
                    p.quantize_q8(&s.att, &s.xqb, t * qd);
                }
                if !(mmq && p.mm_q8(&b.o, &s.xqb, &s.tmp, n, t)) && !(mmc && p.mm_cm(&b.o, &s.att, &s.tmp, n, t)) {
                    prod(&mut p, &b.o, &s.att, 0, qd, &s.tmp, 0, n, t, ggml);
                }
                p.ew(6, n * t, &s.tmp, 0, &s.tmp, 0, &s.x, 0, 1.0);
            }
            p.label("ffn");
            p.label("norm");
            p.rmsnorm(&s.x, 0, n, &s.xn, 0, n, &b.ffn_norm, n, t, 0, dm.eps, 1);
            p.label("gate up");
            if mmq {
                p.quantize_q8(&s.xn, &s.xqb, t * n);
            }
            match &b.gu {
                Gu::One(m) if mmq && p.mm_q8(m, &s.xqb, &s.gu, 2 * ff, t) => {}
                Gu::One(m) if mmc && p.mm_cm(m, &s.xn, &s.gu, 2 * ff, t) => {}
                Gu::One(m) => prod(&mut p, m, &s.xn, 0, n, &s.gu, 0, 2 * ff, t, ggml),
                Gu::Two(gm, um) => {
                    prod(&mut p, gm, &s.xn, 0, n, &s.gu, 0, 2 * ff, t, ggml);
                    p.indep();
                    prod(&mut p, um, &s.xn, 0, n, &s.gu, ff, 2 * ff, t, ggml);
                }
            }
            p.label("glu");
            p.glu(&s.gu, &s.g, ff, t, 0.0);
            p.label("down");
            if t == 1 && ggml {
                p.mv_ggml_add(&b.down, &s.g, 0, &s.x, 0);
            } else {
                if mmq {
                    p.quantize_q8(&s.g, &s.xqb, t * ff);
                }
                if !(mmq && p.mm_q8(&b.down, &s.xqb, &s.tmp, n, t)) && !(mmc && p.mm_cm(&b.down, &s.g, &s.tmp, n, t)) {
                    prod(&mut p, &b.down, &s.g, 0, ff, &s.tmp, 0, n, t, ggml);
                }
                p.ew(6, n * t, &s.tmp, 0, &s.tmp, 0, &s.x, 0, 1.0);
            }
        }
        p.label("output");
        p.rmsnorm(&s.x, (t - 1) * n, n, &s.xn, 0, n, &self.out_norm, n, 1, 0, dm.eps, 1);
        if q8 {
            p.quantize_q8(&s.xn, &s.xq, n);
            mvx(&mut p, &self.output, &s.xn, &s.xq, &s.logits, 0, false, true);
        } else if ggml {
            p.mv_ggml(&self.output, &s.xn, 0, &s.logits, 0)
        } else {
            p.mv(&self.output, 0, &s.xn, 0, &s.logits, 0, false)
        }
        p.topk(&s.logits, 0, dm.vocab, TOP_CANDIDATES, &s.top_a, &s.top_b, self.cand.buffer(), 0);
        running.push(self.launch(p, running.len(), profiling)?);
        let mut result = Ok(());
        for (_, x) in running.iter_mut() {
            if let Some(x) = x.take()
                && let Err(e) = x.wait()
            {
                result = Err(e);
            }
        }
        let used = running.len() as u64;
        drop(running);
        self.tv += used;
        result?;
        for (i, &x) in tokens.iter().enumerate() {
            self.written[pos + i] = x;
        }
        self.history.extend_from_slice(tokens);
        self.pos += t;
        Ok(())
    }

    /// One token's block (llama.cpp's mat-vec kernels; their inputs as q8_1 with `q8`).
    fn step_block<'a>(&'a self, p: &mut Pass<'a>, b: &'a Block, pos: usize, q8: bool) {
        let (dm, s) = (&self.dims, &self.s);
        let (n, qd, kvd, ff) = (dm.n, dm.q(), dm.kv(), dm.ff);
        p.label("norm");
        if !(q8 && p.rmsnorm_q8(&s.x, &b.attn_norm, &s.xn, &s.xq, n, dm.eps)) {
            p.rmsnorm(&s.x, 0, n, &s.xn, 0, n, &b.attn_norm, n, 1, 0, dm.eps, 1);
            if q8 {
                p.quantize_q8(&s.xn, &s.xq, n);
            }
        }
        // The token's q|k|v row; the attention rotates q and k and caches k and v.
        p.label("qkv");
        match &b.qkv {
            Qkv::One(m) => mvx(p, m, &s.xn, &s.xq, &s.q, 0, false, q8),
            Qkv::Three(q, k, v) => {
                mvx(p, q, &s.xn, &s.xq, &s.q, 0, false, q8);
                p.indep();
                mvx(p, k, &s.xn, &s.xq, &s.q, qd, false, q8);
                p.indep();
                mvx(p, v, &s.xn, &s.xq, &s.q, qd + kvd, false, q8);
            }
        }
        p.label("attend");
        let fused = q8 && dm.head_dim % 32 == 0;
        p.flash_decode_q8(&s.q, &b.kc, &b.vc, &s.part, &s.att, fused.then_some(&s.xq), Some((&self.rope, qd, qd + kvd, dm.rot)), self.kv16, dm.heads, dm.kv_heads, dm.head_dim, pos + 1, self.max_positions.div_ceil(16));
        p.label("o");
        if q8 && !fused {
            p.quantize_q8(&s.att, &s.xq, qd);
        }
        mvx(p, &b.o, &s.att, &s.xq, &s.x, 0, true, q8);
        p.label("norm");
        if !(q8 && p.rmsnorm_q8(&s.x, &b.ffn_norm, &s.xn, &s.xq, n, dm.eps)) {
            p.rmsnorm(&s.x, 0, n, &s.xn, 0, n, &b.ffn_norm, n, 1, 0, dm.eps, 1);
            if q8 {
                p.quantize_q8(&s.xn, &s.xq, n);
            }
        }
        p.label("gate up");
        match &b.gu {
            Gu::One(m) => mvx(p, m, &s.xn, &s.xq, &s.gu, 0, false, q8),
            Gu::Two(gm, um) => {
                mvx(p, gm, &s.xn, &s.xq, &s.gu, 0, false, q8);
                p.indep();
                mvx(p, um, &s.xn, &s.xq, &s.gu, ff, false, q8);
            }
        }
        p.label("glu");
        if !(q8 && p.glu_q8(&s.gu, &s.g, &s.xq, ff)) {
            p.glu(&s.gu, &s.g, ff, 1, 0.0);
            if q8 {
                p.quantize_q8(&s.g, &s.xq, ff);
            }
        }
        p.label("down");
        mvx(p, &b.down, &s.g, &s.xq, &s.x, 0, true, q8);
    }

    /// Submits pass `i` of a forward after pass i - 1 (the timeline), or runs it (profiling).
    fn launch<'a>(&'a self, p: Pass<'a>, i: usize, profiling: bool) -> Result<(Pass<'a>, Option<kuno_image::engine::gpu::Passing>)> {
        if profiling {
            p.run(&self.gpu)?;
            return Ok((p, None));
        }
        let v = self.tv + i as u64;
        let waits = [(&self.tl, v)];
        let signals = [(&self.tl, v + 1)];
        // SAFETY: the pass's buffers are the engine's and it is waited for before the forward
        // returns; the waits are this forward's earlier passes' signals (or reached).
        let x = unsafe { p.submit_signal(&self.gpu, if i == 0 { &[] } else { &waits }, &signals) }?;
        Ok((p, Some(x)))
    }

    /// The caches resized to `capacity` positions, block by block (each block's old caches
    /// freed as its new ones fill: the most extra memory is one block's), keeping what fits.
    fn resize(&mut self, capacity: usize) -> Result<()> {
        if capacity == self.capacity {
            return Ok(());
        }
        let per = self.dims.kv() / if self.kv16 { 2 } else { 1 };
        let words = (capacity + PAD) * per;
        let kept = ((self.capacity.min(capacity) + PAD) * per * 4) as u64;
        for l in 0..self.blocks.len() {
            for which in 0..2 {
                // (Unwritten positions zero, as the first caches were: attention reads padding.)
                let fresh = self.gpu.buffer((words * 4) as u64).map_err(|_| "native_context_memory")?;
                {
                    let mut p = Pass::new(&self.o);
                    p.ew(9, words, &fresh, 0, &fresh, 0, &fresh, 0, 0.0);
                    p.run(&self.gpu)?;
                }
                let b = &mut self.blocks[l];
                let old = if which == 0 { &mut b.kc } else { &mut b.vc };
                // On the compute queue: later passes read the copy (a copy-engine copy's fence
                // does not make its writes visible to them).
                self.gpu.copy_regions(&[(&*old, &fresh, &[(0, 0, kept)])])?;
                *old = fresh;
            }
        }
        // Positions past a smaller capacity are gone, and points past them.
        for w in self.written.iter_mut().skip(capacity) {
            *w = u32::MAX;
        }
        for pt in self.points.iter_mut() {
            if pt.is_some_and(|n| n > capacity) {
                *pt = None;
            }
        }
        self.capacity = capacity;
        Ok(())
    }

    /// Bytes one position takes in one cache.
    fn position_bytes(&self) -> u64 {
        (self.dims.kv() / if self.kv16 { 2 } else { 1 } * 4) as u64
    }

    /// The caches' first `pos` positions, copied to host memory (with `sequence()`, what
    /// `import_state` takes back).
    pub fn export_state(&self) -> Result<crate::model::State> {
        let n = self.position_bytes() * self.pos as u64;
        let total = n * 2 * self.blocks.len() as u64;
        let m = self.gpu.mapped(total.max(4))?;
        let regions: Vec<[(u64, u64, u64); 1]> = (0..2 * self.blocks.len()).map(|i| [(0, i as u64 * n, n)]).collect();
        let copies: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = self.blocks.iter().flat_map(|b| [&b.kc, &b.vc]).zip(&regions).filter(|_| n > 0).map(|(c, r)| (c, m.buffer(), r.as_slice())).collect();
        self.gpu.copy_regions(&copies)?;
        Ok(crate::model::State::new(m, total))
    }

    /// Back to the state `export_state` gave for `history` (the tokens it had run).
    pub fn import_state(&mut self, state: &crate::model::State, history: &[u32]) -> Result<()> {
        let len = history.len();
        let n = self.position_bytes() * len as u64;
        if len == 0 || len > self.max_positions || n * 2 * self.blocks.len() as u64 != state.len() {
            return Err("native_state_invalid");
        }
        self.pos = 0;
        self.history.clear();
        let need = len.next_multiple_of(KV_STEP).min(self.max_positions);
        if need > self.capacity {
            self.resize(need)?;
        }
        let regions: Vec<[(u64, u64, u64); 1]> = (0..2 * self.blocks.len()).map(|i| [(i as u64 * n, 0, n)]).collect();
        let copies: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = self.blocks.iter().flat_map(|b| [&b.kc, &b.vc]).zip(&regions).map(|(c, r)| (state.buffer(), c, r.as_slice())).collect();
        self.gpu.copy_regions(&copies)?;
        self.pos = len;
        self.history = history.to_vec();
        self.written[..len].copy_from_slice(history);
        Ok(())
    }

    /// The positions the caches hold now.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn prompt(&mut self, tokens: &[u32]) -> Result<()> {
        for c in tokens.chunks(MAX_BATCH) {
            self.forward(c)?;
        }
        Ok(())
    }

    pub fn candidates(&self) -> Result<Vec<(u32, f32)>> {
        let mut raw = vec![0f32; 2 * TOP_CANDIDATES];
        self.gpu.read_mapped(&self.cand, 0, &mut raw)?;
        Ok(raw.chunks_exact(2).map(|p| (p[1].to_bits(), p[0])).collect())
    }

    pub fn full_logits(&self) -> Result<Vec<f32>> {
        let v = self.dims.vocab;
        let rb = self.gpu.readback((v * 4) as u64)?;
        let mut out = vec![0f32; v];
        self.gpu.read_floats(&self.s.logits, 0, &rb, &mut out)?;
        Ok(out)
    }
}

impl crate::model::Model for Llama<'_> {
    fn prompt(&mut self, tokens: &[u32]) -> Result<()> {
        Llama::prompt(self, tokens)
    }
    fn candidates(&self) -> Result<Vec<(u32, f32)>> {
        Llama::candidates(self)
    }
    fn full_logits(&self) -> Result<Vec<f32>> {
        Llama::full_logits(self)
    }
    fn speculate(&mut self, x: u32, _drafts: usize, sample: &mut crate::model::Choose) -> Result<Vec<u32>> {
        self.forward(&[x])?;
        Ok(vec![sample(&self.candidates()?)])
    }
    fn draft_limit(&self) -> usize {
        0
    }
    fn sequence(&self) -> &[u32] {
        &self.history
    }
    fn position(&self) -> usize {
        self.pos
    }
    fn max_positions(&self) -> usize {
        self.max_positions
    }
    /// Whether the caches still hold `tokens` from position 0.
    fn holds(&self, tokens: &[u32]) -> bool {
        tokens.len() <= self.written.len() && self.written[..tokens.len()] == *tokens
    }
    fn point(&self, k: usize) -> Option<usize> {
        self.points.get(k).copied().flatten()
    }
    /// A point is only a length: the caches are position-indexed and nothing else is kept.
    fn save_point(&mut self, k: usize) -> Result<()> {
        *self.points.get_mut(k).ok_or("native_point_invalid")? = Some(self.pos);
        Ok(())
    }
    fn rewind(&mut self, k: usize) -> Result<bool> {
        let Some(len) = self.point(k) else { return Ok(false) };
        if len == 0 || len > self.history.len() || self.written[..len] != self.history[..len] {
            return Ok(false);
        }
        self.pos = len;
        self.history.truncate(len);
        Ok(true)
    }
    /// A new sequence: the caches shrunk to what the saved points still need (memory a long
    /// conversation took back for the next one).
    fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        self.history.clear();
        let keep = self.points.iter().flatten().copied().max().unwrap_or(0);
        let target = keep.max(1).next_multiple_of(KV_STEP).min(self.max_positions);
        if target < self.capacity {
            self.resize(target)?;
        }
        Ok(())
    }
    fn forget_points(&mut self) {
        self.points = [None; POINTS];
    }
    fn scrub(&mut self) -> Result<()> {
        let mut bufs: Vec<&Buffer> = self.blocks.iter().flat_map(|b| [&b.kc, &b.vc]).collect();
        bufs.extend([&self.s.x, &self.s.xn, &self.s.q, &self.s.att]);
        self.gpu.zero(&bufs)?;
        self.written.iter_mut().for_each(|w| *w = u32::MAX);
        self.history.iter_mut().for_each(|t| *t = 0);
        self.forget_points();
        crate::model::Model::reset(self)
    }
    fn export_state(&self) -> Result<crate::model::State> {
        Llama::export_state(self)
    }
    fn import_state(&mut self, state: &crate::model::State, history: &[u32]) -> Result<()> {
        Llama::import_state(self, state, history)
    }
}
