//! `glm5-next` (GLM 5.3 Flash): four hyper-connection streams mixed per sublayer by a
//! Sinkhorn-normalized matrix (mHC); each block's attention either KDA (Kimi delta attention:
//! a gated delta rule with per-channel decay) or DSA (multi-head latent attention, no rotary,
//! a lightning indexer choosing at most `top_k` earlier positions in pools of `kpool` once the
//! context is longer); the first `dense_lead` blocks a dense clamped SwiGLU, the rest 288
//! routed experts (8 a token, a sigmoid router choosing by score + bias) and a shared expert.
//! llama.cpp's `glm5next` graph, operation for operation (kuno-glm's CPU reference).
//!
//! The device runs everything but the routed experts held in host memory: the host computes
//! those (from the arenas, in place) while the device goes on, as for qwen4exp.
use kuno_image::engine::gpu::{Buffer, Gpu, Kernel, Mapped, Timeline, bytes_of};

use crate::experts::{Bank, Names, record_bytes};
use crate::ops::{Ops, Pass};
use crate::quant::{QMat, upload};
use crate::{Gguf, Result};

/// Candidates read back after a forward (the most probable tokens, largest first).
pub const TOP_CANDIDATES: usize = 64;
/// Tokens a forward takes at most (for now: one at a time through the host's experts).
pub const MAX_BATCH: usize = 4;
/// Device memory kept free besides the experts.
const RESERVE: u64 = 1536 << 20;

fn floats(gpu: &Gpu, v: &[f32]) -> Result<Buffer> {
    upload(gpu, bytes_of(v))
}
fn zeros(gpu: &Gpu, n: usize) -> Result<Buffer> {
    floats(gpu, &vec![0f32; n.max(4)])
}
fn f(v: f32) -> u32 {
    v.to_bits()
}

/// The model's dimensions and constants (GGUF metadata).
#[derive(Clone, Debug)]
pub struct Dims {
    pub layers: usize,
    pub n: usize,
    pub heads: usize,
    pub eps: f32,
    pub dsa: Vec<bool>,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub qk_head: usize,
    pub v_head: usize,
    pub kda_head: usize,
    pub lower: f32,
    pub sinkhorn: usize,
    pub hc_eps: f32,
    pub ff: usize,
    pub experts: usize,
    pub used: usize,
    pub ff_expert: usize,
    pub dense_lead: usize,
    pub scale: f32,
    pub norm: bool,
    pub clamp_expert: Vec<f32>,
    pub clamp_shared: Vec<f32>,
    pub vocab: usize,
    pub top_k: usize,
    pub kpool: usize,
}

impl Dims {
    pub fn read(g: &Gguf) -> Result<Self> {
        let blocks = g.uint(".block_count")?;
        let layers = blocks - g.uint(".nextn_predict_layers").unwrap_or(0);
        let dsa = g
            .meta(".attention.head_count_kv")
            .and_then(|v| v.as_array())
            .ok_or("model_metadata_invalid")?
            .iter()
            .take(layers)
            .map(|v| v.as_i64().map(|v| v != 0).ok_or("model_metadata_invalid"))
            .collect::<Result<Vec<_>>>()?;
        let list = |k: &str| -> Result<Vec<f32>> {
            g.meta(k)
                .and_then(|v| v.as_array())
                .ok_or("model_metadata_invalid")?
                .iter()
                .map(|v| v.as_f64().map(|v| v as f32).ok_or("model_metadata_invalid"))
                .collect()
        };
        let d = Self {
            layers,
            n: g.uint(".embedding_length")?,
            heads: g.uint(".attention.head_count")?,
            eps: g.float(".attention.layer_norm_rms_epsilon")?,
            dsa,
            q_lora: g.uint(".attention.q_lora_rank")?,
            kv_lora: g.uint(".attention.kv_lora_rank")?,
            qk_head: g.uint(".attention.key_length_mla")?,
            v_head: g.uint(".attention.value_length_mla")?,
            kda_head: g.uint(".kda.head_dim")?,
            lower: g.float(".kda.gate_lower_bound")?,
            sinkhorn: g.uint(".hyper_connection.sinkhorn_iterations")?,
            hc_eps: g.float(".hyper_connection.epsilon")?,
            ff: g.uint(".feed_forward_length")?,
            experts: g.uint(".expert_count")?,
            used: g.uint(".expert_used_count")?,
            ff_expert: g.uint(".expert_feed_forward_length")?,
            dense_lead: g.uint(".leading_dense_block_count")?,
            scale: g.float(".expert_weights_scale")?,
            norm: matches!(g.meta(".expert_weights_norm"), Some(kuno_text::MetadataValue::Bool(true))),
            clamp_expert: list(".swiglu_clamp_exp")?,
            clamp_shared: list(".swiglu_clamp_shexp")?,
            vocab: g.uint(".vocab_size")?,
            top_k: g.uint(".attention.indexer.top_k")?,
            kpool: g.uint(".attention.indexer.kpool")?,
        };
        // The kernels' fixed shapes (kuno-glm's): four streams, 4096 wide, KDA heads of 128,
        // a latent of 512, the indexer's 32 heads of 128 in pools of 4.
        if g.uint(".hyper_connection.count")? != 4
            || d.n != 4096
            || d.kda_head != 128
            || d.kv_lora != 512
            || d.kpool != 4
            || g.uint(".expert_gating_func")? != 2
            || d.used % 4 != 0
        {
            return Err("model_architecture_unsupported");
        }
        Ok(d)
    }
    /// KDA's channels (heads x head dim).
    pub fn d(&self) -> usize {
        self.heads * self.kda_head
    }
}

struct Kernels {
    mix: Kernel,
    post: Kernel,
    kda: Kernel,
    dsanorm: Kernel,
    mla: Kernel,
    idxstore: Kernel,
    idxscore: Kernel,
    idxselect: Kernel,
    fin: Kernel,
}

impl Kernels {
    fn new(gpu: &Gpu) -> Result<Self> {
        let sub = gpu.subgroup();
        let k = |spv: &[u8], b, c| gpu.kernel(spv, b, c, sub);
        Ok(Self {
            mix: k(include_bytes!("../../shaders/glm/glmmix.spv"), 6, 4)?,
            post: gpu.kernel(include_bytes!("../../shaders/glm/glmpost.spv"), 5, 3, None)?,
            kda: k(include_bytes!("../../shaders/glm/kda.spv"), 8, 4)?,
            dsanorm: k(include_bytes!("../../shaders/glm/dsanorm.spv"), 4, 4)?,
            mla: k(include_bytes!("../../shaders/glm/mla.spv"), 4, 4)?,
            idxstore: k(include_bytes!("../../shaders/glm/idxstore.spv"), 4, 2)?,
            idxscore: k(include_bytes!("../../shaders/glm/idxscore.spv"), 4, 3)?,
            idxselect: gpu.kernel(include_bytes!("../../shaders/glm/idxselect.spv"), 2, 4, None)?,
            fin: k(include_bytes!("../../shaders/glm/final.spv"), 3, 2)?,
        })
    }
}

/// A hyper-connection mixer: its product (24 rows over the four streams), base [24] and
/// scale [3], and the sublayer's input norm.
struct Mixer {
    f: QMat,
    params: Buffer,
    norm: Buffer,
}

#[allow(clippy::large_enum_variant)]
enum Attention {
    Kda {
        /// q, k, v rows; f_a, g_a, beta rows; f_b then g_b rows (inputs: f_a's, g_a's).
        qkv: QMat,
        small: QMat,
        fg_b: QMat,
        conv: Buffer,
        /// a [heads], out norm [128], dt bias [d]
        params: Buffer,
        out: QMat,
        hist: Buffer,
        state: Buffer,
    },
    Dsa {
        q_a: QMat,
        kv_a: QMat,
        norms: Buffer,
        q_b: QMat,
        k_b: QMat,
        v_b: QMat,
        out: QMat,
        latents: Buffer,
        /// The indexer: key|gate rows, head weights, query rows; k norm weight, bias and
        /// the pooling's position bias; the key|gate cache and pooled keys.
        idx_kg: QMat,
        idx_proj: QMat,
        idx_qb: QMat,
        idx_params: Buffer,
        idx_keys: Buffer,
        idx_pooled: Buffer,
    },
}

enum Ffn {
    Dense { gu: QMat, down: QMat },
    /// `bank`: the block's experts (index into `banks`).
    Moe { router: QMat, bias: Buffer, gu: QMat, down: QMat, bank: usize },
}

struct Block {
    attn_mix: Mixer,
    ffn_mix: Mixer,
    attention: Attention,
    ffn: Ffn,
}

/// Device scratch for MAX_BATCH tokens.
struct Scratch {
    /// The four streams [t][4][n].
    x: Buffer,
    mix: Buffer,
    coef: Buffer,
    normed: Buffer,
    a: Buffer,
    b: Buffer,
    c: Buffer,
    out: Buffer,
    /// The attention's output [t][n].
    blk: Buffer,
    /// The FFN's: shared expert (or dense FFN) [t][n], the device's routed experts [t][n].
    shared: Buffer,
    eg: Buffer,
    zero: Buffer,
    /// gate|up rows and their SwiGLU (dense FFN, shared expert, device experts).
    gu: Buffer,
    act: Buffer,
    part: Buffer,
    rl: Buffer,
    ia: Buffer,
    ib: Buffer,
    iscore: Buffer,
    iidx: Buffer,
    logits: Buffer,
    top_a: Buffer,
    top_b: Buffer,
}

/// Host-visible buffers.
struct Host {
    emb: Mapped,
    /// The FFN's input (for the host's experts), the router's choice (ids, weights per token,
    /// then the sequence word), the host's experts' sum.
    xh: Mapped,
    route: Mapped,
    eh: Mapped,
    logits: Mapped,
}

pub struct Glm<'g> {
    g: &'g Gguf,
    pub dims: Dims,
    gpu: Gpu,
    o: Ops,
    k: Kernels,
    blocks: Vec<Block>,
    out_norm: Buffer,
    output: QMat,
    pub banks: Vec<Bank>,
    s: Scratch,
    h: Host,
    pos: usize,
    max_positions: usize,
    history: Vec<u32>,
    timeline: Timeline,
    released: u64,
    seq: u32,
    /// Experts the host computed per token (statistics).
    pub host_runs: usize,
}

impl<'g> Glm<'g> {
    pub fn new(g: &'g Gguf, gpu: Gpu, max_positions: usize) -> Result<Self> {
        if g.arch != "glm5-next" {
            return Err("model_architecture_unsupported");
        }
        let dm = Dims::read(g)?;
        let o = Ops::new(&gpu)?;
        let k = Kernels::new(&gpu)?;
        let mat = |name: &str| -> Result<QMat> { QMat::upload(&gpu, &g.matrix(name)?, 1) };
        let cat = |names: &[&str]| -> Result<QMat> { QMat::upload(&gpu, &g.concat(names)?, 1) };
        let vec = |name: &str| g.vector(name);
        let (n, d) = (dm.n, dm.d());
        let mut blocks = Vec::with_capacity(dm.layers);
        let mut moe = 0;
        for il in 0..dm.layers {
            let b = |s: &str| format!("blk.{il}.{s}");
            let mixer = |part: &str, norm: &str| -> Result<Mixer> {
                let mut params = vec(&b(&format!("hc_{part}_base.weight")))?;
                params.extend(vec(&b(&format!("hc_{part}_scale.weight")))?);
                Ok(Mixer { f: mat(&b(&format!("hc_{part}_fn.weight")))?, params: floats(&gpu, &params)?, norm: floats(&gpu, &vec(&b(norm))?)? })
            };
            let attention = if dm.dsa[il] {
                let mut norms = vec(&b("attn_q_a_norm.weight"))?;
                norms.extend(vec(&b("attn_kv_a_norm.weight"))?);
                let mut ip = vec(&b("indexer.k_norm.weight"))?;
                ip.extend(vec(&b("indexer.k_norm.bias"))?);
                ip.extend(vec(&b("indexer_compressor_ape.weight"))?);
                Attention::Dsa {
                    q_a: mat(&b("attn_q_a.weight"))?,
                    kv_a: mat(&b("attn_kv_a_mqa.weight"))?,
                    norms: floats(&gpu, &norms)?,
                    q_b: mat(&b("attn_q_b.weight"))?,
                    k_b: mat(&b("attn_k_b.weight"))?,
                    v_b: mat(&b("attn_v_b.weight"))?,
                    out: mat(&b("attn_output.weight"))?,
                    latents: zeros(&gpu, max_positions * dm.kv_lora)?,
                    idx_kg: cat(&[&b("indexer.attn_k.weight"), &b("indexer_compressor_gate.weight")])?,
                    idx_proj: mat(&b("indexer.proj.weight"))?,
                    idx_qb: mat(&b("indexer.attn_q_b.weight"))?,
                    idx_params: floats(&gpu, &ip)?,
                    idx_keys: zeros(&gpu, max_positions * 256)?,
                    idx_pooled: zeros(&gpu, (max_positions / 4 + 1) * 128)?,
                }
            } else {
                let mut conv = Vec::with_capacity(3 * d * 4);
                for part in ["q", "k", "v"] {
                    conv.extend(vec(&b(&format!("ssm_conv1d_{part}.weight")))?);
                }
                let mut params = vec(&b("ssm_a"))?;
                params.extend(vec(&b("ssm_norm.weight"))?);
                params.extend(vec(&b("ssm_dt.bias"))?);
                Attention::Kda {
                    qkv: cat(&[&b("attn_q.weight"), &b("attn_k.weight"), &b("attn_v.weight")])?,
                    small: cat(&[&b("ssm_f_a.weight"), &b("ssm_g_a.weight"), &b("ssm_beta.weight")])?,
                    fg_b: cat(&[&b("ssm_f_b.weight"), &b("ssm_g_b.weight")])?,
                    conv: floats(&gpu, &conv)?,
                    params: floats(&gpu, &params)?,
                    out: mat(&b("attn_output.weight"))?,
                    hist: zeros(&gpu, 9 * d)?,
                    state: zeros(&gpu, dm.heads * dm.kda_head * dm.kda_head)?,
                }
            };
            let ffn = if il < dm.dense_lead {
                Ffn::Dense { gu: cat(&[&b("ffn_gate.weight"), &b("ffn_up.weight")])?, down: mat(&b("ffn_down.weight"))? }
            } else {
                moe += 1;
                Ffn::Moe {
                    router: mat(&b("ffn_gate_inp.weight"))?,
                    bias: floats(&gpu, &vec(&b("exp_probs_b.bias"))?)?,
                    gu: cat(&[&b("ffn_gate_shexp.weight"), &b("ffn_up_shexp.weight")])?,
                    down: mat(&b("ffn_down_shexp.weight"))?,
                    bank: moe - 1,
                }
            };
            blocks.push(Block { attn_mix: mixer("attn", "attn_norm.weight")?, ffn_mix: mixer("ffn", "ffn_norm.weight")?, attention, ffn });
        }
        let output = mat("output.weight")?;
        let out_norm = floats(&gpu, &vec("output_norm.weight")?)?;
        let t = MAX_BATCH;
        let (heads, lora, qk, used, fe) = (dm.heads, dm.kv_lora, dm.qk_head, dm.used, dm.ff_expert);
        let s = Scratch {
            x: zeros(&gpu, t * 4 * n)?,
            mix: zeros(&gpu, t * 24)?,
            coef: zeros(&gpu, t * 32)?,
            normed: zeros(&gpu, t * n)?,
            a: zeros(&gpu, t * (3 * d).max(heads * qk))?,
            b: zeros(&gpu, t * (2 * d).max(heads * lora))?,
            c: zeros(&gpu, t * (dm.q_lora + lora).max(heads * lora).max(2 * 128 + heads))?,
            out: zeros(&gpu, t * d.max(heads * dm.v_head).max(dm.q_lora))?,
            blk: zeros(&gpu, t * n)?,
            shared: zeros(&gpu, t * n)?,
            eg: zeros(&gpu, t * n)?,
            zero: zeros(&gpu, t * n)?,
            gu: zeros(&gpu, t * (2 * dm.ff).max(used * 2 * fe))?,
            act: zeros(&gpu, t * dm.ff.max(used * fe))?,
            part: zeros(&gpu, t * used * n)?,
            rl: zeros(&gpu, t * dm.experts)?,
            ia: zeros(&gpu, t * (256 + 32))?,
            ib: zeros(&gpu, t * 4096)?,
            iscore: zeros(&gpu, max_positions / 4 + 4)?,
            iidx: zeros(&gpu, dm.top_k + 2 * dm.kpool)?,
            logits: zeros(&gpu, dm.vocab)?,
            top_a: zeros(&gpu, 2 * (dm.vocab / 1024 + 1) * TOP_CANDIDATES)?,
            top_b: zeros(&gpu, 2 * (dm.vocab / 1024 + 1) * TOP_CANDIDATES)?,
        };
        let h = Host {
            emb: gpu.mapped((t * 4 * n * 4) as u64)?,
            xh: gpu.mapped((t * n * 4) as u64)?,
            route: gpu.mapped(((t * 2 * used + 4) * 4) as u64)?,
            eh: gpu.mapped((t * n * 4) as u64)?,
            logits: gpu.mapped((2 * TOP_CANDIDATES * 4) as u64)?,
        };
        // The experts: the device's memory left (less a reserve) split evenly between the MoE
        // blocks, the first experts of each placed there (trades follow their use); host
        // memory holds only the others (host_only: the model is larger than it).
        let names: Vec<(usize, Names)> = (dm.dense_lead..dm.layers)
            .map(|l| (l, Names { gate: format!("blk.{l}.ffn_gate_exps.weight"), up: format!("blk.{l}.ffn_up_exps.weight"), down: format!("blk.{l}.ffn_down_exps.weight") }))
            .collect();
        let rec = names.iter().map(|(_, n)| record_bytes(g, n)).max().transpose()?.unwrap_or(1);
        let free = gpu.free_memory().unwrap_or(0).saturating_sub(RESERVE) as usize;
        let budget = std::env::var("KUNO_LLM_EXPERT_MIB").ok().and_then(|v| v.parse::<usize>().ok()).map(|m| m << 20).unwrap_or(free);
        let per = (budget / rec / names.len().max(1)).min(dm.experts);
        let banks = {
            use rayon::prelude::*;
            let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().map_err(|_| "native_load_failed")?;
            let base: Vec<usize> = (0..per).collect();
            pool.install(|| {
                names
                    .par_iter()
                    .map(|(l, nm)| {
                        let mut b = Bank::load_split(&gpu, g, nm, &base, &[], None, true)?;
                        b.clamp = dm.clamp_expert[*l];
                        b.used = used;
                        Ok(b)
                    })
                    .collect::<Result<Vec<_>>>()
            })?
        };
        let timeline = gpu.timeline()?;
        Ok(Self {
            g,
            dims: dm,
            gpu,
            o,
            k,
            blocks,
            out_norm,
            output,
            banks,
            s,
            h,
            pos: 0,
            max_positions,
            history: Vec::new(),
            timeline,
            released: 0,
            seq: 0,
            host_runs: 0,
        })
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    fn next_seq(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1) | 1 << 31;
        self.seq
    }

    /// Mixer `m` over token rows of the streams: coef and the sublayer's normed input.
    fn mix<'a>(&'a self, p: &mut Pass<'a>, m: &'a Mixer, t: usize) {
        let (s, n) = (&self.s, self.dims.n);
        p.label("hc");
        p.mvt(&m.f, &s.x, 0, 4 * n, &s.mix, 0, 24, t);
        p.op(&self.k.mix, vec![&s.mix, &s.x, &m.params, &m.norm, &s.coef, &s.normed], vec![n as u32, self.dims.sinkhorn as u32, f(self.dims.eps), f(self.dims.hc_eps)], [t as u32, 1, 1]);
    }

    /// The mixer after a sublayer: streams += its output (o1 + o2 + o3).
    fn post<'a>(&'a self, p: &mut Pass<'a>, o1: &'a Buffer, o2: &'a Buffer, o3: &'a Buffer, t: usize) {
        let (s, n) = (&self.s, self.dims.n);
        p.label("hc");
        p.op(&self.k.post, vec![&s.x, &s.coef, o1, o2, o3], vec![n as u32, n as u32, n as u32], [(n as u32).div_ceil(256), t as u32, 1]);
    }

    /// Block `l`'s pass (or the output, l == layers), starting with the previous block's FFN
    /// sum. `seq`: the word published after the router (the host waits for it).
    fn record(&self, l: usize, pos: usize, t: usize, seq: u32) -> Result<Pass<'_>> {
        let (s, dm) = (&self.s, &self.dims);
        let n = dm.n;
        let mut p = Pass::new(&self.o);
        if l == 0 {
            p.label("misc");
            p.copy(4 * n * t, 1, self.h.emb.buffer(), 0, 0, &s.x, 0, 0);
        } else {
            // The previous block's FFN: shared (or dense) + the device's and host's experts.
            let moe = matches!(self.blocks[l - 1].ffn, Ffn::Moe { .. });
            let (o2, o3) = if moe { (&s.eg, self.h.eh.buffer()) } else { (&s.zero, &s.zero) };
            self.post(&mut p, &s.shared, o2, o3, t);
        }
        if l == dm.layers {
            p.label("output");
            p.op(&self.k.fin, vec![&s.x, &self.out_norm, &s.normed], vec![n as u32, f(dm.eps)], [1, 1, t as u32]);
            p.mv_large(&self.output, &s.normed, (t - 1) * n, &s.logits, 0);
            p.topk(&s.logits, 0, dm.vocab, TOP_CANDIDATES, &s.top_a, &s.top_b, self.h.logits.buffer(), 0);
            return Ok(p);
        }
        let b = &self.blocks[l];
        self.mix(&mut p, &b.attn_mix, t);
        self.attention(&mut p, &b.attention, pos, t)?;
        self.post(&mut p, &s.blk, &s.zero, &s.zero, t);
        self.mix(&mut p, &b.ffn_mix, t);
        match &b.ffn {
            Ffn::Dense { gu, down } => {
                p.label("dense");
                p.mvt(gu, &s.normed, 0, n, &s.gu, 0, 2 * dm.ff, t);
                p.glu(&s.gu, &s.act, dm.ff, t, dm.clamp_shared[l]);
                p.mvt(down, &s.act, 0, dm.ff, &s.shared, 0, n, t);
            }
            Ffn::Moe { router, bias, gu, down, bank } => {
                let rs = 2 * dm.used;
                p.label("router");
                p.copy(n * t, 1, &s.normed, 0, 0, self.h.xh.buffer(), 0, 0);
                p.indep();
                p.mvt(router, &s.normed, 0, n, &s.rl, 0, dm.experts, t);
                p.router_sigmoid(&s.rl, bias, self.h.route.buffer(), dm.experts, dm.used, dm.norm, dm.scale, t, rs, seq);
                if t > 1 {
                    p.word(self.h.route.buffer(), t * rs, seq);
                }
                p.indep();
                p.label("shared");
                let fs = gu.rows / 2;
                p.mvt(gu, &s.normed, 0, n, &s.gu, 0, 2 * fs, t);
                p.glu(&s.gu, &s.act, fs, t, dm.clamp_shared[l]);
                p.mvt(down, &s.act, 0, fs, &s.shared, 0, n, t);
                // The device's experts read the router's choice themselves.
                p.label("experts");
                let bank = &self.banks[*bank];
                p.moe_tokens(bank, &s.normed, 0, n, self.h.route.buffer(), 0, rs, &s.gu, &s.act, &s.eg, 0, n, dm.used, t, Some(&s.part));
            }
        }
        Ok(p)
    }

    fn attention<'a>(&'a self, p: &mut Pass<'a>, a: &'a Attention, pos: usize, t: usize) -> Result<()> {
        let (s, dm) = (&self.s, &self.dims);
        let n = dm.n;
        match a {
            Attention::Kda { qkv, small, fg_b, conv, params, out, hist, state } => {
                if t != 1 {
                    return Err("native_batch_too_large");
                }
                let d = dm.d();
                p.label("kda mv");
                p.mv(qkv, 0, &s.normed, 0, &s.a, 0, false);
                p.indep();
                p.mv(small, 0, &s.normed, 0, &s.c, 0, false);
                // f_b on f_a's 128, g_b on g_a's 128: [f | gate] in b.
                p.mv_grouped(fg_b, &s.c, 0, &s.b, 0, d, 128);
                p.label("kda");
                p.op(&self.k.kda, vec![&s.a, conv, hist, &s.b, &s.c, params, state, &s.out], vec![d as u32, f(dm.lower), f(dm.eps), 256], [dm.heads as u32, 1, 1]);
                p.label("kda mv");
                p.mv(out, 0, &s.out, 0, &s.blk, 0, false);
                let _ = n;
            }
            Attention::Dsa { q_a, kv_a, norms, q_b, k_b, v_b, out, latents, idx_kg, idx_proj, idx_qb, idx_params, idx_keys, idx_pooled } => {
                if t != 1 {
                    return Err("native_batch_too_large");
                }
                let (ql, lora) = (dm.q_lora, dm.kv_lora);
                p.label("dsa mv");
                // The indexer's key|gate and head weights, from the block's input.
                p.mv(idx_kg, 0, &s.normed, 0, &s.ia, 0, false);
                p.indep();
                p.mv(idx_proj, 0, &s.normed, 0, &s.ia, 256, false);
                p.indep();
                p.mv(q_a, 0, &s.normed, 0, &s.c, 0, false);
                p.indep();
                p.mv(kv_a, 0, &s.normed, 0, &s.c, ql, false);
                p.label("dsa");
                p.op(&self.k.dsanorm, vec![&s.c, norms, &s.out, latents], vec![ql as u32, lora as u32, pos as u32, f(dm.eps)], [1, 1, 1]);
                p.op(&self.k.idxstore, vec![&s.ia, idx_params, idx_keys, idx_pooled], vec![pos as u32, f(1e-6)], [1, 1, 1]);
                // Past top_k + kpool - 1 positions the indexer chooses the pools attended.
                let kpool = dm.kpool;
                let pools = (pos + 1) / kpool;
                let keep = dm.top_k / kpool;
                let indexed = pools > keep;
                let ntail = pos + 1 - pools * kpool;
                if indexed {
                    p.label("dsa mv");
                    p.mv(idx_qb, 0, &s.out, 0, &s.ib, 0, false);
                    p.label("dsa");
                    p.op(&self.k.idxscore, vec![&s.ib, &s.ia, idx_pooled, &s.iscore], vec![pools as u32, f(1.0 / ((128 * 32) as f32).sqrt()), 256], [(pools as u32).div_ceil(128), 1, 1]);
                    p.op(&self.k.idxselect, vec![&s.iscore, &s.iidx], vec![pools as u32, keep as u32, (pools * kpool) as u32, ntail as u32], [1, 1, 1]);
                }
                let count = if indexed { keep * kpool + ntail } else { pos + 1 };
                // q [heads][qk] in a; absorbed [heads][lora] in b; mixed in c; values in out.
                p.label("dsa mv");
                p.mv(q_b, 0, &s.out, 0, &s.a, 0, false);
                p.mv_grouped(k_b, &s.a, 0, &s.b, 0, lora, dm.qk_head);
                p.label("dsa");
                p.op(&self.k.mla, vec![&s.b, latents, &s.c, &s.iidx], vec![lora as u32, count as u32, f(1.0 / (dm.qk_head as f32).sqrt()), indexed as u32], [dm.heads as u32, 1, 1]);
                p.label("dsa mv");
                p.mv_grouped(v_b, &s.c, 0, &s.out, 0, dm.v_head, lora);
                p.mv(out, 0, &s.out, 0, &s.blk, 0, false);
            }
        }
        Ok(())
    }

    /// Runs `tokens` (one, for now) at the next positions; then `candidates()` holds the last
    /// token's most probable next tokens.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<()> {
        let t = tokens.len();
        let dm = self.dims.clone();
        let n = dm.n;
        if t == 0 || t > 1 || self.pos + t > self.max_positions || tokens.iter().any(|&x| x as usize >= dm.vocab) {
            return Err("native_context_exceeded");
        }
        let mut emb = Vec::with_capacity(t * 4 * n);
        let mut row = vec![0f32; n];
        for &tok in tokens {
            self.g.rows("token_embd.weight", tok as usize, 1)?.decode_row(0, &mut row)?;
            for _ in 0..4 {
                emb.extend_from_slice(&row);
            }
        }
        self.gpu.write_mapped(&self.h.emb, 0, &emb)?;
        let pos = self.pos;
        let blocks = dm.layers;
        let seqs: Vec<u32> = (0..blocks).map(|_| self.next_seq()).collect();
        let base = self.released;
        let mut passes = Vec::with_capacity(blocks + 1);
        for l in 0..=blocks {
            passes.push(self.record(l, pos, t, seqs.get(l).copied().unwrap_or(0))?);
        }
        // Pass l + 1 waits for release base + l + 1 (the host's experts of block l).
        let mut pending = Vec::with_capacity(passes.len());
        let mut result = Ok(());
        for (l, p) in passes.iter().enumerate() {
            let waits = [(&self.timeline, base + l as u64)];
            // SAFETY: the buffers are the engine's; every pass is waited for below, after the
            // timeline is released to its end (also on failure).
            match unsafe { p.submit(&self.gpu, if l == 0 { &[] } else { &waits }) } {
                Ok(x) => pending.push(x),
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        let mut chosen: Vec<Vec<usize>> = vec![Vec::new(); self.banks.len()];
        if result.is_ok() {
            for l in 0..blocks {
                let r = match &self.blocks[l].ffn {
                    Ffn::Dense { .. } => Ok(()),
                    Ffn::Moe { bank, .. } => self.wait_route(t, seqs[l]).and_then(|_| self.host_experts(*bank)).map(|c| chosen[*bank] = c),
                };
                if let Err(e) = r.and_then(|_| self.timeline.signal(base + l as u64 + 1)) {
                    result = Err(e);
                    break;
                }
            }
        }
        let end = base + blocks as u64;
        let release = self.timeline.signal(end);
        let mut waited = Ok(());
        for x in pending {
            if let Err(e) = x.wait() {
                waited = Err(e);
            }
        }
        drop(passes);
        self.released = end;
        release?;
        waited?;
        result?;
        self.pos += t;
        self.history.extend_from_slice(tokens);
        for (bank, c) in self.banks.iter_mut().zip(&chosen) {
            bank.note(c);
        }
        Ok(())
    }

    /// Spins until the router's word `seq` is published.
    fn wait_route(&self, t: usize, seq: u32) -> Result<()> {
        let started = std::time::Instant::now();
        let mut word = [0f32; 1];
        loop {
            self.gpu.read_mapped(&self.h.route, (t * 2 * self.dims.used * 4) as u64, &mut word)?;
            if word[0].to_bits() == seq {
                return Ok(());
            }
            if started.elapsed().as_secs() >= 30 {
                return Err("gpu_failed");
            }
            std::hint::spin_loop();
        }
    }

    /// One token's host experts of bank `bi` into `eh`; returns every expert chosen.
    fn host_experts(&self, bi: usize) -> Result<Vec<usize>> {
        let used = self.dims.used;
        let mut raw = vec![0f32; 2 * used];
        self.gpu.read_mapped(&self.h.route, 0, &mut raw)?;
        let route: Vec<(usize, f32)> = (0..used).map(|k| (raw[k].to_bits() as usize, raw[used + k])).collect();
        let bank = &self.banks[bi];
        let chosen: Vec<(usize, f32)> = route.iter().copied().filter(|(e, _)| bank.slot[*e] == u32::MAX).collect();
        let n = self.dims.n;
        if chosen.is_empty() {
            return self.gpu.write_mapped(&self.h.eh, 0, &vec![0f32; n]).map(|_| route.iter().map(|c| c.0).collect());
        }
        let mut x = vec![0f32; n];
        self.gpu.read_mapped(&self.h.xh, 0, &mut x)?;
        self.gpu.write_mapped(&self.h.eh, 0, &bank.host_sum(&chosen, &x))?;
        Ok(route.iter().map(|c| c.0).collect())
    }

    /// The last forward's most probable next tokens and their logits, largest first.
    pub fn candidates(&self) -> Result<Vec<(u32, f32)>> {
        let mut raw = vec![0f32; 2 * TOP_CANDIDATES];
        self.gpu.read_mapped(&self.h.logits, 0, &mut raw)?;
        Ok(raw.chunks_exact(2).map(|p| (p[1].to_bits(), p[0])).collect())
    }
}
