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
pub use crate::model::TOP_CANDIDATES;
/// Tokens a forward takes at most.
pub const MAX_BATCH: usize = 512;
/// Tokens a verification takes at most (its device experts read the router's choice).
pub const MAX_VERIFY: usize = 4;
/// Groups of the batch expert lists (`moe_batch`): ent = [count, 3 words a group], the
/// entries, their weights.
const GROUPS: usize = MAX_BATCH * 8;
const ENT_OFF: usize = 1 + 3 * GROUPS;
const WEIGHT_OFF: usize = ENT_OFF + GROUPS;
/// Sub-batches of MAX_BATCH a pass with streamed experts takes at most (each block's host
/// experts cross the bus once per pass: ~98 GB, about the compute of 4096 tokens).
pub const SUBS: usize = 8;
/// The shortest batch whose experts are streamed (shorter: the host computes its own).
const PREFETCH_MIN: usize = 256;

/// Long batches' experts on the device: per MoE block every host expert and extra copied by
/// the copy engine into one of two slots of the extras buffer while earlier blocks compute
/// (qwen4exp's scheme; the extras copied back after).
/// Two extras buffers (each under 4 GB: kernels address bytes in 32 bits): slot k is the
/// start of buffer k; bank i's extras are in buffer i % 2.
/// Decode's trades on the copy engine (KUNO_LLM_SYNC_TRADES: on the main queue, as prompts'):
/// a round's incoming records are copied from the host into `stage` beside compute; the next
/// forward opens with device copies (the outgoing records into trade_tmp, the staged ones into
/// their slots) and, once its first routes are out (those copies ran), the outgoing records
/// go back to the host slots the incoming left. Until then the host waits before computing
/// one of them.
struct Async {
    tl: Timeline,
    v: u64,
    turn: usize,
    /// Planned (bookkeeping not yet changed), staged by the copy that signals `staged_v`.
    staged: Vec<crate::experts::Trade>,
    staged_v: u64,
    staging: Option<kuno_image::engine::gpu::Copying>,
    /// Swapped in by the current forward's first pass; written back after its first routes.
    commit: Vec<crate::experts::Trade>,
    /// (bank, expert) whose host records the copy signalling `wb_v` writes.
    wb: Vec<(usize, usize)>,
    wb_v: u64,
    writing: Option<kuno_image::engine::gpu::Copying>,
}

/// A hybrid batch's state (as Qwen's): per MoE block after its router the host experts
/// with the most choices are copied to the start of the block's extras buffer (by parity)
/// and run on the device; the CPU runs the rest at the same time. Extras in that region
/// count as host experts during the batch and are copied back after it.
struct Hybrid {
    copied: Timeline,
    base: u64,
    mask: Mapped,
    order: Mapped,
    /// Records the region holds (of the largest size), and its bytes.
    cap: usize,
    region: usize,
}

struct Prefetch {
    exts: [std::sync::Arc<Buffer>; 2],
    order: Vec<Mapped>,
    host: Vec<Vec<u32>>,
    copied: Timeline,
    computed: Timeline,
    base: u64,
}

/// The recent share of drafts accepted above which decode drafts DRAFTS ahead (else one).
const ACCEPT_ALL: f32 = 0.75;
/// Drafts a speculative step takes at most (KDA snapshots per draft: ~150 MB).
pub const DRAFTS: usize = 2;
/// Saved points kept (the ends of recent prompts: KDA states, ~150 MB each).
pub const POINTS: usize = 2;

/// The draft block (`blk.<layers>`, NextN): a plain-residual DSA block over the next token's
/// embedding and the main model's final state at the position before; its experts on the
/// host (all of them: the host is idle while drafting).
struct Mtp {
    eh: QMat,
    enorm: Buffer,
    hnorm: Buffer,
    attn_norm: Buffer,
    ffn_norm: Buffer,
    head_norm: Buffer,
    attention: Attention,
    router: QMat,
    bias: Buffer,
    gu: QMat,
    down: QMat,
    bank: Bank,
    clamp_shared: f32,
    /// [e | h] normed inputs, eh's output (the residual), attention + residual, the end.
    cat: Buffer,
    res: Buffer,
    inp: Buffer,
    post: Buffer,
    /// h inputs [tokens][n]; the main model's state at the last position processed.
    h: Buffer,
    last: Buffer,
    emb: Mapped,
}

/// A saved point: per KDA block its state and conv history; the draft block's `last`.
struct Point {
    states: Vec<Buffer>,
    last: Buffer,
    len: Option<usize>,
}

/// The buffers one sub-batch carries from block to block.
struct Carried<'a> {
    x: &'a Buffer,
    coef: &'a Buffer,
    shared: &'a Buffer,
    eg: &'a Buffer,
}
/// The expert profile: (bank, expert) pairs by how often a mixed corpus routed to them
/// (counts only; generated with glm_greedy's PROMPTS_FILE and KUNO_LLM_PROFILE_OUT).
const PROFILE: &[u8] = include_bytes!("../../data/glm5next-expert-profile.bin");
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
    /// Batches.
    kdab: Kernel,
    dsanorm_b: Kernel,
    idxstore_b: Kernel,
    idxscore_b: Kernel,
    idxselect_b: Kernel,
    mlab: Kernel,
    mlac: Kernel,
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
            fin: k(include_bytes!("../../shaders/glm/final.spv"), 3, 3)?,
            kdab: k(include_bytes!("../../shaders/glm/kdab.spv"), 9, 10)?,
            dsanorm_b: k(include_bytes!("../../shaders/glm/dsanorm_b.spv"), 4, 6)?,
            idxstore_b: k(include_bytes!("../../shaders/glm/idxstore_b.spv"), 4, 4)?,
            idxscore_b: k(include_bytes!("../../shaders/glm/idxscore_b.spv"), 4, 8)?,
            idxselect_b: gpu.kernel(include_bytes!("../../shaders/glm/idxselect_b.spv"), 2, 5, None)?,
            mlab: k(include_bytes!("../../shaders/glm/mlab.spv"), 5, 8)?,
            mlac: k(include_bytes!("../../shaders/glm/mlac.spv"), 2, 4)?,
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
    /// mlab's partial results (small batches).
    mpart: Buffer,
    /// A long batch's routing grouped by expert (group.comp), its experts' gate|up and down
    /// results per assignment.
    lists: Buffer,
    gpos: Buffer,
    ppos: Buffer,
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
    /// A batch's device experts: groups, entries, weights (`moe_batch`).
    ent: Mapped,
}

/// Experts dropped to the model file read back into free host slots on a thread of their own
/// (nothing reads those slots until it is joined; joined before the banks change or drop).
struct Restore {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// When the model last computed (ms after `base`): the thread waits while it does.
    busy: std::sync::Arc<std::sync::atomic::AtomicU64>,
    base: std::time::Instant,
    handle: Option<std::thread::JoinHandle<Vec<(usize, usize, u32)>>>,
}

/// How long after the model's last computation the restore thread waits: replies' host
/// experts (all cores, bound by memory) go first; it reads between replies.
const RESTORE_QUIET: std::time::Duration = std::time::Duration::from_millis(300);

impl Restore {
    fn stamp(&self) {
        self.busy.store(self.base.elapsed().as_millis() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    /// The records written: (bank, expert, host slot).
    fn join(&mut self) -> Vec<(usize, usize, u32)> {
        self.handle.take().and_then(|h| h.join().ok()).unwrap_or_default()
    }
}

impl Drop for Restore {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let _ = self.join();
    }
}

/// A host slot's record, written by the restore thread.
struct Dst(*mut u8);
// SAFETY: the slot is free (nothing else reads or writes it) until the thread is joined; each
// is written by one task.
unsafe impl Send for Dst {}
unsafe impl Sync for Dst {}

pub struct Glm<'g> {
    /// (First: dropped first, the thread writing into the arenas joined while they live.)
    restore: Option<Restore>,
    /// (Next: its copies waited for while the buffers they use live.)
    asy: std::sync::Mutex<Option<Async>>,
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
    /// The image token (`<|image|>`), the next prompt's pictures, and the bound ones: (first
    /// cell, rows of the model's width) in place of their image tokens' embeddings.
    image_token: Option<u32>,
    pending_images: Vec<crate::vision::Encoded>,
    images: Vec<(usize, Vec<f32>)>,
    timeline: Timeline,
    released: u64,
    seq: u32,
    /// Experts the host computed per token (statistics).
    pub host_runs: usize,
    /// Host expert runs (token, expert pairs) so far.
    pub host_count: std::sync::atomic::AtomicUsize,
    /// Not exact (0 = exact): an expert the router chose that its CPU would compute (not on
    /// the device) is left out when its weight is below this share of the token's chosen
    /// weights (the others keep theirs). Faster, at some cost to quality.
    pub skip: f32,
    /// Host expert runs left out by `skip` so far.
    pub skipped: std::sync::atomic::AtomicUsize,
    /// Trades planned after a forward (their copies open the next one), per forward at most
    /// `trades` (a trade moves ~9 MB each way); room for the records swaps move aside.
    pending: Vec<crate::experts::Trade>,
    turn: usize,
    pub trades: usize,
    trade_tmp: Option<Buffer>,
    trade_stage: Option<Buffer>,
    trade_words: usize,
    pre: Option<Prefetch>,
    hy: Option<Hybrid>,
    /// Per sub-batch after the first: x, coef, shared, eg.
    carry: Vec<[Buffer; 4]>,
    /// Per bank: a long batch's count of each expert's choices (group.comp's).
    usage: Vec<Mapped>,
    mtp: Option<Mtp>,
    /// The main model's final state per position of the last forward [tokens][n].
    hall: Buffer,
    /// Per block (KDA): its state and history after each of a verification's first tokens.
    snaps: Vec<Option<Buffer>>,
    points: Vec<Point>,
    /// Per position the token last run there (the position-indexed caches' contents).
    written: Vec<u32>,
    /// Speculation: verifications, drafts proposed and accepted.
    pub spec_stats: [usize; 3],
    /// With KUNO_LLM_PROFILE_OUT: every routed choice counted per (bank, expert), for
    /// `write_profile` (an expert popularity profile; counts only, nothing of the text).
    counts: Option<Vec<u64>>,
    /// Per bank each expert's place in the expert profile (0: the most used), the order
    /// resizes keep among experts equally used lately.
    rank: Vec<Vec<u32>>,
    /// The device memory the experts took as loaded (`regrow` takes it back).
    pub loaded_bytes: u64,
}

/// Where a load puts the experts with `budget` device bytes for them: per bank the device's
/// own slots and (with `prefetch`'s streaming) its extras, the two extras buffers' sizes, the
/// device bytes all that takes, and the budget used (the most residents that fit: bisection).
#[allow(clippy::type_complexity)]
fn placement(ranked: &[(usize, usize)], recs: &[usize], experts: usize, rec: usize, prefetch: bool, budget: usize) -> (Vec<Vec<usize>>, Vec<Vec<usize>>, [usize; 2], usize, usize) {
    let blocks_moe = recs.len().max(1);
    let place = |budget: usize| {
        let mut res: Vec<Vec<usize>> = vec![Vec::new(); blocks_moe];
        let mut used = 0;
        let mut n = 0;
        for &(b, e) in ranked {
            if used + recs[b] > budget {
                break;
            }
            used += recs[b];
            res[b].push(e);
            n += 1;
        }
        let mut extra: Vec<Vec<usize>> = vec![Vec::new(); blocks_moe];
        let mut sizes = [0usize; 2];
        if prefetch && blocks_moe > 2 {
            let fewest = res.iter().map(Vec::len).min().unwrap_or(0);
            let target = (experts - fewest) * rec;
            let mut keep: Vec<usize> = res.iter().map(Vec::len).collect();
            let mut par = [0usize; 2];
            let mut demote = vec![0usize; blocks_moe];
            for &(b, _) in ranked[..n].iter().rev() {
                if keep[b] > fewest && par[b % 2] + recs[b] <= target {
                    keep[b] -= 1;
                    demote[b] += 1;
                    par[b % 2] += recs[b];
                }
            }
            for b in 0..blocks_moe {
                let k = res[b].len() - demote[b];
                extra[b] = res[b].split_off(k);
            }
            sizes = [target.max(par[0]), target.max(par[1])];
        }
        let total: usize = res.iter().enumerate().map(|(b, r)| r.len() * recs[b]).sum::<usize>() + sizes[0] + sizes[1];
        (res, extra, sizes, total)
    };
    // The most residents whose placement (with its extras buffers) fits: bisection.
    let (mut lo, mut hi) = (0usize, budget);
    while hi - lo > rec {
        let mid = lo + (hi - lo) / 2;
        if place(mid).3 <= budget { lo = mid } else { hi = mid }
    }
    let (base, extra, sizes, total) = place(lo);
    (base, extra, sizes, total, lo)
}

impl<'g> Glm<'g> {
    pub fn new(g: &'g Gguf, gpu: Gpu, max_positions: usize) -> Result<Self> {
        Self::build(g, gpu, max_positions, None)
    }

    /// The model loaded parked (its device busy with another's request): in host memory
    /// every expert but the most used, which a load would place on the device (left in the
    /// file: `unpark` reads them straight there), as many as keep the host's share within
    /// `host_bytes` (what a load holds there: device-visible host memory is capped by the
    /// driver); nothing on the device. What `park` leaves, so a request then only unparks.
    pub fn load_parked(g: &'g Gguf, gpu: &Gpu, host_bytes: u64) -> Result<crate::model::Parked> {
        if g.arch != "glm5-next" {
            return Err("model_architecture_unsupported");
        }
        let dm = Dims::read(g)?;
        let names: Vec<(usize, Names)> = (dm.dense_lead..dm.layers)
            .map(|l| (l, Names { gate: format!("blk.{l}.ffn_gate_exps.weight"), up: format!("blk.{l}.ffn_up_exps.weight"), down: format!("blk.{l}.ffn_down_exps.weight") }))
            .collect();
        let blocks_moe = names.len().max(1);
        let rec = names.iter().map(|(_, n)| record_bytes(g, n)).max().transpose()?.unwrap_or(1);
        let recs: Vec<usize> = names.iter().map(|(_, n)| record_bytes(g, n)).collect::<Result<_>>()?;
        let ranked: Vec<(usize, usize)> = crate::experts::read_profile(PROFILE, blocks_moe, dm.experts)
            .unwrap_or_else(|_| (0..dm.experts).flat_map(|e| (0..blocks_moe).map(move |b| (b, e))).collect());
        // (As `build` decides it: the same kernels, the same copy queue.)
        let o = Ops::new(gpu)?;
        let prefetch = o.qmec.is_some() && gpu.has_copy_queue() && std::env::var_os("KUNO_LLM_NO_PREFETCH").is_none();
        drop(o);
        let spec = std::env::var("KUNO_LLM_SPEC").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1) > 0;
        let il = dm.layers;
        let draft_names = (spec && g.has(&format!("blk.{il}.nextn.eh_proj.weight"))).then(|| {
            let b = |s: &str| format!("blk.{il}.{s}");
            Names { gate: b("ffn_gate_exps.weight"), up: b("ffn_up_exps.weight"), down: b("ffn_down_exps.weight") }
        });
        let draft_bytes = draft_names.as_ref().map(|n| crate::experts::host_bytes(g, n, 0, true)).transpose()?.unwrap_or(0);
        // (The rest of the worker's host memory: a margin.)
        let room = host_bytes.saturating_sub(draft_bytes + (2 << 30)) as usize;
        let all: usize = recs.iter().map(|r| r * dm.experts).sum();
        let host_of = |base: &[Vec<usize>]| -> usize { all - base.iter().enumerate().map(|(i, b)| b.len() * recs[i]).sum::<usize>() };
        // The least device budget whose placement leaves the host within its room: bisection.
        let (mut lo, mut hi) = (0usize, all);
        while hi - lo > rec {
            let mid = lo + (hi - lo) / 2;
            if host_of(&placement(&ranked, &recs, dm.experts, rec, prefetch, mid).0) <= room { hi = mid } else { lo = mid }
        }
        let (base, _, _, total, _) = placement(&ranked, &recs, dm.experts, rec, prefetch, hi);
        if host_of(&base) > room {
            return Err("host_memory_low");
        }
        // The whole model's host memory first (refused before anything loads).
        let host: u64 = names.iter().enumerate().map(|(i, (_, nm))| crate::experts::host_bytes(g, nm, base[i].len(), true)).sum::<Result<u64>>()?;
        kuno_image::host_memory::take(host)?;
        // SAFETY: a model's files are not changed while it is loaded (as `map_file`).
        unsafe { g.file.enable_mapped_weights() }.map_err(|_| "model_read_failed")?;
        let banks = {
            use rayon::prelude::*;
            let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().map_err(|_| "native_load_failed")?;
            pool.install(|| {
                names
                    .par_iter()
                    .enumerate()
                    .map(|(i, (l, nm))| {
                        let mut b = Bank::load_parked(gpu, g, nm, &base[i])?;
                        b.clamp = dm.clamp_expert[*l];
                        b.used = dm.used;
                        b.map_file(g, nm)?;
                        Ok(b)
                    })
                    .collect::<Result<Vec<_>>>()
            })?
        };
        let draft = draft_names.map(|n| Bank::load_host(gpu, g, &n)).transpose()?;
        // (The device memory its experts take once there, extras buffers included.)
        let loaded_bytes = total as u64;
        let host_bytes = crate::model::Parked::host_held_by(&banks);
        Ok(crate::model::Parked { arch: "glm5-next".into(), banks, draft, loaded_bytes, host_bytes, computes_from_file: true })
    }

    /// The engine again for a model `park`ed on this device: its experts from the banks it
    /// kept (host memory, or the file for those dropped there), the rest from the file.
    pub fn unpark(g: &'g Gguf, gpu: Gpu, max_positions: usize, parked: crate::model::Parked) -> Result<Self> {
        if parked.arch != "glm5-next" {
            return Err("experts_not_resizable");
        }
        Self::build(g, gpu, max_positions, Some(parked))
    }

    fn build(g: &'g Gguf, gpu: Gpu, max_positions: usize, mut parked: Option<crate::model::Parked>) -> Result<Self> {
        let built = std::time::Instant::now();
        if g.arch != "glm5-next" {
            return Err("model_architecture_unsupported");
        }
        let dm = Dims::read(g)?;
        if std::env::var_os("KUNO_LLM_BUS").is_some() {
            eprintln!("vram start: {} MiB free at {:.1} s", gpu.free_memory().unwrap_or(0) >> 20, built.elapsed().as_secs_f64());
        }
        let o = Ops::new(&gpu)?;
        let k = Kernels::new(&gpu)?;
        // Positional reads straight into the upload's staging memory (blocks load in parallel).
        let reader = g.file.positional_reader().map_err(|_| "model_read_failed")?;
        let mat = |name: &str| -> Result<QMat> { QMat::load(&gpu, g, &reader, &[name]) };
        let cat = |names: &[&str]| -> Result<QMat> { QMat::load(&gpu, g, &reader, names) };
        let vec = |name: &str| g.vector(name);
        let (n, d) = (dm.n, dm.d());
        // A DSA block's attention (also the draft block's).
        let dsa = |il: usize| -> Result<Attention> {
            let b = |s: &str| format!("blk.{il}.{s}");
            let mut norms = vec(&b("attn_q_a_norm.weight"))?;
            norms.extend(vec(&b("attn_kv_a_norm.weight"))?);
            let mut ip = vec(&b("indexer.k_norm.weight"))?;
            ip.extend(vec(&b("indexer.k_norm.bias"))?);
            ip.extend(vec(&b("indexer_compressor_ape.weight"))?);
            Ok(Attention::Dsa {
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
            })
        };
        let moe = dm.layers.saturating_sub(dm.dense_lead);
        use rayon::prelude::*;
        let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().map_err(|_| "native_load_failed")?;
        let blocks = pool.install(|| (0..dm.layers).into_par_iter().map(|il| -> Result<Block> {
            let b = |s: &str| format!("blk.{il}.{s}");
            let mixer = |part: &str, norm: &str| -> Result<Mixer> {
                let mut params = vec(&b(&format!("hc_{part}_base.weight")))?;
                params.extend(vec(&b(&format!("hc_{part}_scale.weight")))?);
                Ok(Mixer { f: mat(&b(&format!("hc_{part}_fn.weight")))?, params: floats(&gpu, &params)?, norm: floats(&gpu, &vec(&b(norm))?)? })
            };
            let attention = if dm.dsa[il] {
                dsa(il)?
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
                Ffn::Moe {
                    router: mat(&b("ffn_gate_inp.weight"))?,
                    bias: floats(&gpu, &vec(&b("exp_probs_b.bias"))?)?,
                    gu: cat(&[&b("ffn_gate_shexp.weight"), &b("ffn_up_shexp.weight")])?,
                    down: mat(&b("ffn_down_shexp.weight"))?,
                    bank: il - dm.dense_lead,
                }
            };
            Ok(Block { attn_mix: mixer("attn", "attn_norm.weight")?, ffn_mix: mixer("ffn", "ffn_norm.weight")?, attention, ffn })
        }).collect::<Result<Vec<_>>>())?;
        if std::env::var_os("KUNO_LLM_BUS").is_some() {
            eprintln!("vram blocks: {} MiB free at {:.1} s", gpu.free_memory().unwrap_or(0) >> 20, built.elapsed().as_secs_f64());
        }
        let output = mat("output.weight")?;
        let out_norm = floats(&gpu, &vec("output_norm.weight")?)?;
        let t = MAX_BATCH;
        let (heads, lora, qk, used, fe) = (dm.heads, dm.kv_lora, dm.qk_head, dm.used, dm.ff_expert);
        // Positions of a batch's grouped choices at most (group.comp pads each run to 8).
        let lp = t * used + 8 * dm.experts;
        let prefetch = o.qmec.is_some() && gpu.has_copy_queue() && std::env::var_os("KUNO_LLM_NO_PREFETCH").is_none();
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
            iscore: zeros(&gpu, t * (max_positions / 4).max(4))?,
            iidx: zeros(&gpu, t * (dm.top_k + dm.kpool))?,
            mpart: zeros(&gpu, MAX_VERIFY * heads * 16 * 514)?,
            lists: zeros(&gpu, 2 * dm.experts + lp + t * used)?,
            gpos: zeros(&gpu, lp * 2 * fe)?,
            ppos: zeros(&gpu, lp * n)?,
            logits: zeros(&gpu, MAX_VERIFY * dm.vocab)?,
            top_a: zeros(&gpu, 2 * (dm.vocab / 1024 + 1) * TOP_CANDIDATES)?,
            top_b: zeros(&gpu, 2 * (dm.vocab / 1024 + 1) * TOP_CANDIDATES)?,
        };
        let h = Host {
            emb: gpu.mapped(((if prefetch { SUBS } else { 1 }) * t * 4 * n * 4) as u64)?,
            xh: gpu.mapped((t * n * 4) as u64)?,
            route: gpu.mapped(((t * 2 * used + 4) * 4) as u64)?,
            eh: gpu.mapped((t * n * 4) as u64)?,
            logits: gpu.mapped((MAX_VERIFY * 2 * TOP_CANDIDATES * 4) as u64)?,
            ent: gpu.mapped(((WEIGHT_OFF + GROUPS) * 4) as u64)?,
        };
        // The experts: the device's memory left (less a reserve) split evenly between the MoE
        // blocks, the first experts of each placed there (trades follow their use); host
        // memory holds only the others (host_only: the model is larger than it).
        let names: Vec<(usize, Names)> = (dm.dense_lead..dm.layers)
            .map(|l| (l, Names { gate: format!("blk.{l}.ffn_gate_exps.weight"), up: format!("blk.{l}.ffn_up_exps.weight"), down: format!("blk.{l}.ffn_down_exps.weight") }))
            .collect();
        if std::env::var_os("KUNO_LLM_BUS").is_some() {
            eprintln!("vram scratch: {} MiB free at {:.1} s", gpu.free_memory().unwrap_or(0) >> 20, built.elapsed().as_secs_f64());
        }
        let rec = names.iter().map(|(_, n)| record_bytes(g, n)).max().transpose()?.unwrap_or(1);
        let hall = zeros(&gpu, SUBS * t * n)?;
        // The draft block and the KDA snapshots, with speculation.
        // (KUNO_LLM_SPEC=0 turns it off.)
        let spec = std::env::var("KUNO_LLM_SPEC").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1) > 0;
        let il = dm.layers;
        let mtp = if spec && g.has(&format!("blk.{il}.nextn.eh_proj.weight")) {
            let b = |s: &str| format!("blk.{il}.{s}");
            let nm = Names { gate: b("ffn_gate_exps.weight"), up: b("ffn_up_exps.weight"), down: b("ffn_down_exps.weight") };
            let mut bank = match parked.as_mut().and_then(|p| p.draft.take()) {
                Some(b) => b,
                None => Bank::load_host(&gpu, g, &nm)?,
            };
            bank.clamp = dm.clamp_expert.get(il).copied().unwrap_or(0.0);
            bank.used = used;
            Some(Mtp {
                eh: mat(&b("nextn.eh_proj.weight"))?,
                enorm: floats(&gpu, &vec(&b("nextn.enorm.weight"))?)?,
                hnorm: floats(&gpu, &vec(&b("nextn.hnorm.weight"))?)?,
                attn_norm: floats(&gpu, &vec(&b("attn_norm.weight"))?)?,
                ffn_norm: floats(&gpu, &vec(&b("ffn_norm.weight"))?)?,
                head_norm: floats(&gpu, &vec(&b("nextn.shared_head_norm.weight"))?)?,
                attention: dsa(il)?,
                router: mat(&b("ffn_gate_inp.weight"))?,
                bias: floats(&gpu, &vec(&b("exp_probs_b.bias"))?)?,
                gu: cat(&[&b("ffn_gate_shexp.weight"), &b("ffn_up_shexp.weight")])?,
                down: mat(&b("ffn_down_shexp.weight"))?,
                bank,
                clamp_shared: dm.clamp_shared.get(il).copied().unwrap_or(0.0),
                cat: zeros(&gpu, t * 2 * n)?,
                res: zeros(&gpu, t * n)?,
                inp: zeros(&gpu, t * n)?,
                post: zeros(&gpu, t * n)?,
                h: zeros(&gpu, t * n)?,
                last: zeros(&gpu, n)?,
                emb: gpu.mapped((t * n * 4) as u64)?,
            })
        } else {
            None
        };
        let kda_words = dm.heads * dm.kda_head * dm.kda_head + 9 * d;
        let snaps = blocks
            .iter()
            .map(|b| match (&b.attention, mtp.is_some()) {
                (Attention::Kda { .. }, true) => zeros(&gpu, DRAFTS * kda_words).map(Some),
                _ => Ok(None),
            })
            .collect::<Result<Vec<_>>>()?;
        let points = (0..POINTS)
            .map(|_| -> Result<Point> {
                let states = blocks.iter().filter(|b| matches!(b.attention, Attention::Kda { .. })).map(|_| zeros(&gpu, kda_words)).collect::<Result<Vec<_>>>()?;
                Ok(Point { states, last: zeros(&gpu, n)?, len: None })
            })
            .collect::<Result<Vec<_>>>()?;
        let carry = if prefetch {
            (1..SUBS)
                .map(|_| -> Result<[Buffer; 4]> { Ok([zeros(&gpu, t * 4 * n)?, zeros(&gpu, t * 32)?, zeros(&gpu, t * n)?, zeros(&gpu, t * n)?]) })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        if std::env::var_os("KUNO_LLM_BUS").is_some() {
            eprintln!("vram before experts: {} MiB free at {:.1} s", gpu.free_memory().unwrap_or(0) >> 20, built.elapsed().as_secs_f64());
        }
        let free = crate::experts::device_free(&gpu).saturating_sub(RESERVE) as usize;
        let budget = std::env::var("KUNO_LLM_EXPERT_MIB").ok().and_then(|v| v.parse::<usize>().ok()).map(|m| m << 20).unwrap_or(free);
        let blocks_moe = names.len().max(1);
        // The most residents per block that fit, each bank's records at their own size (the
        // blocks' formats differ). With streaming `x` of them are extras, in the extras
        // buffers between long batches, which need room for two slots of the most host
        // experts a block has (records at the largest size): blocks * x >= 2 (experts - per + x).
        let recs: Vec<usize> = names.iter().map(|(_, n)| record_bytes(g, n)).collect::<Result<_>>()?;
        // (bank, expert) pairs most used first: the expert profile (counts over a mixed corpus,
        // data/glm5next-expert-profile.bin), else every bank's experts in order, round-robin.
        let mut ranked: Vec<(usize, usize)> = crate::experts::read_profile(PROFILE, blocks_moe, dm.experts)
            .unwrap_or_else(|_| (0..dm.experts).flat_map(|e| (0..blocks_moe).map(move |b| (b, e))).collect());
        let mut rank = vec![vec![u32::MAX; dm.experts]; blocks_moe];
        for (i, &(b, e)) in ranked.iter().enumerate() {
            rank[b][e] = rank[b][e].min(i as u32);
        }
        // Parked: the most used lately first (the profile's order among equals).
        if let Some(p) = parked.as_ref() {
            if p.banks.len() != blocks_moe {
                return Err("experts_not_resizable");
            }
            let uses = |&(b, e): &(usize, usize)| p.banks[b].uses.get(e).copied().unwrap_or(0.0);
            ranked.sort_by(|x, y| uses(y).total_cmp(&uses(x)));
        }
        // Residents in rank order while the budget lasts (busier blocks get more); with
        // streaming, the least used of them (each block keeping at least the fewest any block
        // has) move to the two extras buffers (banks by parity), which need room for a slot of
        // the most host experts a block has at the largest record size.
        let (base, mut extra, sizes, total, lo) = placement(&ranked, &recs, dm.experts, rec, prefetch, budget);
        if std::env::var_os("KUNO_LLM_BUS").is_some() {
            let res: usize = base.iter().enumerate().map(|(b, r)| r.len() * recs[b]).sum();
            let ex: usize = extra.iter().enumerate().map(|(b, r)| r.len() * recs[b]).sum();
            eprintln!("placement: budget {} MiB, fill {} MiB, total {} MiB, residents {} MiB, extras {} MiB in buffers {:?} MiB, recs {:?} KiB",
                budget >> 20, lo >> 20, total >> 20, res >> 20, ex >> 20, sizes.map(|z| z >> 20), recs.iter().map(|r| r >> 10).collect::<std::collections::BTreeSet<_>>());
        }
        let per = base.iter().zip(&extra).map(|(a, b)| a.len() + b.len()).sum::<usize>() / blocks_moe;
        let keep = base.iter().map(Vec::len).min().unwrap_or(0);
        let x = extra.iter().map(Vec::len).sum::<usize>() / blocks_moe;
        let exts = if extra.iter().any(|e| !e.is_empty()) {
            if sizes.iter().any(|&z| z as u64 > u32::MAX as u64) {
                return Err("model_too_large");
            }
            Some([std::sync::Arc::new(gpu.buffer(sizes[0] as u64)?), std::sync::Arc::new(gpu.buffer(sizes[1] as u64)?)])
        } else {
            None
        };
        // Each bank's extras: after the earlier banks' of its parity.
        let mut xoffs = vec![0usize; blocks_moe];
        let mut at = [0usize; 2];
        for b in 0..blocks_moe {
            xoffs[b] = at[b % 2] / 4;
            at[b % 2] += extra[b].len() * recs[b];
        }
        let loaded = parked.as_ref().map(|p| p.loaded_bytes);
        let banks = if let Some(p) = parked.take() {
            // Extras need host records (hybrid batches copy them back from there): those only
            // in the file are read back first; one the host has no room for is left out
            // (the extras' buffers are sized already: it may not join the device's own).
            let mut banks = p.banks;
            // (Banks in parallel, as a load places them.)
            use rayon::prelude::*;
            let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().map_err(|_| "native_load_failed")?;
            pool.install(|| {
                banks.par_iter_mut().zip(extra.par_iter_mut()).enumerate().try_for_each(|(i, (b, extra))| -> Result<()> {
                    // (Into free host slots only: new host memory now, beside what the device is
                    // about to take, can fail the unpark; `regrow` reads the rest back later.)
                    let mut missing: Vec<usize> = extra.iter().copied().filter(|&e| b.host_at(e).is_none()).collect();
                    missing.truncate(b.free_hslots.len());
                    if !missing.is_empty() {
                        let _ = b.restore(&gpu, &missing);
                    }
                    extra.retain(|&e| b.host_at(e).is_some());
                    let xb = exts.as_ref().filter(|_| !extra.is_empty()).map(|e| (&e[i % 2], xoffs[i]));
                    b.place_from_host(&gpu, g, &names[i].1, &base[i], extra, xb)
                })
            })?;
            banks
        } else {
        // The whole model's host memory first (refused before anything loads).
        let host: u64 = names.iter().enumerate().map(|(i, (_, nm))| crate::experts::host_bytes(g, nm, base[i].len(), true)).sum::<Result<u64>>()?;
        kuno_image::host_memory::take(host)?;
        {
            use rayon::prelude::*;
            let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().map_err(|_| "native_load_failed")?;
            pool.install(|| {
                names
                    .par_iter()
                    .enumerate()
                    .map(|(i, (l, nm))| {
                        let xb = exts.as_ref().filter(|_| !extra[i].is_empty()).map(|e| (&e[i % 2], xoffs[i]));
                        let mut b = Bank::load_split(&gpu, g, nm, &base[i], &extra[i], xb, true)?;
                        b.clamp = dm.clamp_expert[*l];
                        b.used = used;
                        Ok(b)
                    })
                    .collect::<Result<Vec<_>>>()
            })?
        }
        };
        let pre = match &exts {
            Some(e) => Some(Prefetch {
                exts: [e[0].clone(), e[1].clone()],
                order: (0..banks.len()).map(|_| gpu.mapped((dm.experts * 4) as u64)).collect::<Result<Vec<_>>>()?,
                host: vec![Vec::new(); banks.len()],
                copied: gpu.timeline()?,
                computed: gpu.timeline()?,
                base: 0,
            }),
            None => None,
        };
        let usage = (0..banks.len()).map(|_| gpu.mapped((dm.experts * 4) as u64)).collect::<Result<Vec<_>>>()?;
        let hy = match &pre {
            // (Every extra needs a host copy: the region's run from it.)
            Some(pf) if banks.iter().all(|b| !b.arena.is_empty() && (0..b.extra).all(|i| b.host_at(b.resident[b.capacity + i]).is_some())) && std::env::var_os("KUNO_LLM_NO_HYBRID").is_none() => {
                let max_rec = banks.iter().map(|b| b.rec_words * 4).max().unwrap_or(0).max(1);
                let want: usize = std::env::var("KUNO_LLM_STREAM").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
                let cap = want.min(pf.exts[0].bytes().min(pf.exts[1].bytes()) as usize / max_rec);
                if cap > 0 {
                    Some(Hybrid { copied: gpu.timeline()?, base: 0, mask: gpu.mapped((dm.experts * 4) as u64)?, order: gpu.mapped((cap * 4) as u64)?, cap, region: cap * max_rec })
                } else {
                    None
                }
            }
            _ => None,
        };
        if std::env::var_os("KUNO_LLM_BUS").is_some() {
            eprintln!("experts: {per} per block on the device ({keep} + {x} extras), record {} KiB, streaming {}", rec >> 10, pre.is_some());
        }
        if std::env::var_os("KUNO_LLM_BUS").is_some() {
            eprintln!("vram after experts: {} MiB free at {:.1} s", gpu.free_memory().unwrap_or(0) >> 20, built.elapsed().as_secs_f64());
        }
        let counts = std::env::var_os("KUNO_LLM_PROFILE_OUT").map(|_| vec![0u64; moe * dm.experts]);
        let timeline = gpu.timeline()?;
        let trades = std::env::var("KUNO_LLM_TRADES").ok().and_then(|v| v.parse().ok()).unwrap_or(16usize);
        let trade_tmp = if trades > 0 { Some(gpu.buffer((trades * rec) as u64)?) } else { None };
        let asy = if trades > 0 && gpu.has_copy_queue() && std::env::var_os("KUNO_LLM_SYNC_TRADES").is_none() {
            Some(Async {
                tl: gpu.timeline()?,
                v: 0,
                turn: 0,
                staged: Vec::new(),
                staged_v: 0,
                staging: None,
                commit: Vec::new(),
                wb: Vec::new(),
                wb_v: 0,
                writing: None,
            })
        } else {
            None
        };
        let trade_stage = if asy.is_some() { Some(gpu.buffer((trades * rec) as u64)?) } else { None };
        if std::env::var_os("KUNO_LLM_BUS").is_some() {
            eprintln!("vram at the end: {} MiB free at {:.1} s", gpu.free_memory().unwrap_or(0) >> 20, built.elapsed().as_secs_f64());
        }
        let image_token = match g.meta("tokenizer.ggml.tokens") {
            Some(kuno_text::MetadataValue::Array(a)) => a.iter().position(|v| matches!(v, kuno_text::MetadataValue::String(t) if t == "<|image|>")).map(|i| i as u32),
            _ => None,
        };
        let mut glm = Self {
            restore: None,
            asy: std::sync::Mutex::new(asy),
            trade_stage,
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
            image_token,
            pending_images: Vec::new(),
            images: Vec::new(),
            timeline,
            released: 0,
            seq: 0,
            host_runs: 0,
            host_count: Default::default(),
            skip: 0.0,
            skipped: Default::default(),
            pending: Vec::new(),
            turn: 0,
            trades,
            trade_tmp,
            trade_words: rec / 4,
            hy,
            pre,
            carry,
            usage,
            mtp,
            hall,
            snaps,
            points,
            written: vec![u32::MAX; max_positions],
            spec_stats: [0; 3],
            counts,
            rank,
            loaded_bytes: 0,
        };
        glm.loaded_bytes = loaded.unwrap_or_else(|| glm.expert_bytes());
        Ok(glm)
    }

    /// The device memory the routed experts take: the banks' own slots and the extras buffers.
    pub fn expert_bytes(&self) -> u64 {
        self.banks.iter().map(|b| b.device_bytes()).sum::<u64>() + self.pre.as_ref().map_or(0, |p| p.exts.iter().map(|e| e.bytes()).sum())
    }

    /// Whether some expert is held only in the model file.
    fn any_dropped(&self) -> bool {
        self.banks.iter().any(|b| b.disk.iter().any(|&d| d))
    }

    /// Every trade's copies done and its bookkeeping settled, the restore thread joined.
    fn settle(&mut self) -> Result<()> {
        self.drain_trades()?;
        if !self.pending.is_empty() {
            let mut p = Pass::new(&self.o);
            crate::experts::record_trades(&mut p, &self.banks, &self.pending, self.trade_tmp.as_ref(), self.trade_words);
            p.run(&self.gpu)?;
            drop(p);
            self.pending.clear();
        }
        if let Some(r) = self.restore.as_ref() {
            r.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        self.poll_restore(true);
        Ok(())
    }

    /// Waits for the experts being read back from the file; returns those still there only.
    pub fn finish_restore(&mut self) -> usize {
        self.poll_restore(true);
        self.banks.iter().map(|b| b.disk.iter().filter(|&&d| d).count()).sum()
    }

    /// The banks pointed at the model file's mapping (once), for experts dropped to it.
    fn map_file(&mut self) -> Result<()> {
        if self.banks.iter().all(|b| b.file.is_some()) {
            return Ok(());
        }
        // SAFETY: a model's files are not changed while it is loaded (Kuno's store writes new
        // files, never in place; reads check the files' identity).
        unsafe { self.g.file.enable_mapped_weights() }.map_err(|_| "model_read_failed")?;
        let lead = self.dims.dense_lead;
        for (i, b) in self.banks.iter_mut().enumerate() {
            let l = lead + i;
            let n = Names { gate: format!("blk.{l}.ffn_gate_exps.weight"), up: format!("blk.{l}.ffn_up_exps.weight"), down: format!("blk.{l}.ffn_down_exps.weight") };
            b.map_file(self.g, &n)?;
        }
        Ok(())
    }

    /// Bank `b`'s expert `e` by recent use, then by the profile (larger: more used).
    fn heat(&self, b: usize, e: usize) -> (f32, std::cmp::Reverse<u32>) {
        (self.banks[b].uses[e], std::cmp::Reverse(self.rank[b][e]))
    }

    /// Frees `bytes` of device memory (at least; less when the banks' own slots run out):
    /// the least used experts in the banks' own slots move to host memory, each into the host
    /// slot of one of its bank's least used host experts, which is left in the model file
    /// (the host computes it from there; `regrow` reads it back). Host memory stays as it is.
    /// Returns the bytes freed. Between requests only.
    pub fn shrink_experts(&mut self, bytes: u64) -> Result<u64> {
        self.settle()?;
        self.map_file()?;
        let before = self.expert_bytes();
        let nb = self.banks.len();
        let mut on_device: Vec<(usize, usize)> = (0..nb).flat_map(|i| self.banks[i].resident[..self.banks[i].capacity].iter().map(move |&e| (i, e))).collect();
        on_device.sort_by(|a, b| self.heat(a.0, a.1).partial_cmp(&self.heat(b.0, b.1)).unwrap_or(std::cmp::Ordering::Equal));
        // Per bank its host experts that can be dropped, least used first.
        let mut droppable: Vec<Vec<usize>> = (0..nb)
            .map(|i| {
                let b = &self.banks[i];
                let mut d: Vec<usize> = (0..b.slot.len()).filter(|&e| b.slot[e] == u32::MAX && !b.disk[e] && b.hslot[e] != u32::MAX).collect();
                d.sort_by(|&x, &y| self.heat(i, x).partial_cmp(&self.heat(i, y)).unwrap_or(std::cmp::Ordering::Equal));
                d
            })
            .collect();
        let mut left: Vec<usize> = self.banks.iter().map(|b| b.capacity).collect();
        let mut victims: Vec<Vec<usize>> = vec![Vec::new(); nb];
        let mut freed = 0u64;
        for (i, e) in on_device {
            if freed >= bytes {
                break;
            }
            let keep = usize::from(self.banks[i].extra > 0);
            if victims[i].len() >= droppable[i].len() || left[i] <= keep {
                continue;
            }
            victims[i].push(e);
            left[i] -= 1;
            freed += self.banks[i].record_bytes() as u64;
        }
        for i in 0..nb {
            let drops: Vec<usize> = droppable[i].drain(..).take(victims[i].len()).collect();
            self.banks[i].demote(&self.gpu, &victims[i], &drops)?;
        }
        Ok(before.saturating_sub(self.expert_bytes()))
    }

    /// `Model::park`: every device expert moves to host memory (into the host slots of its
    /// bank's least used host experts, left in the file), the extras forget their device
    /// copies; the engine goes, the banks (and the draft block's) stay.
    pub fn park(mut self) -> Result<crate::model::Parked> {
        self.settle()?;
        self.map_file()?;
        for i in 0..self.banks.len() {
            let mut droppable: Vec<usize> = {
                let b = &self.banks[i];
                (0..b.slot.len()).filter(|&e| b.slot[e] == u32::MAX && !b.disk[e] && b.hslot[e] != u32::MAX).collect()
            };
            droppable.sort_by(|&x, &y| self.heat(i, x).partial_cmp(&self.heat(i, y)).unwrap_or(std::cmp::Ordering::Equal));
            let b = &mut self.banks[i];
            b.drop_extras()?;
            let victims: Vec<usize> = b.resident[..b.capacity].to_vec();
            if droppable.len() < victims.len() {
                return Err("experts_not_resizable");
            }
            b.demote(&self.gpu, &victims, &droppable[..victims.len()])?;
            b.release_device(&self.gpu)?;
        }
        let host_bytes = crate::model::Parked::host_held_by(&self.banks);
        Ok(crate::model::Parked {
            arch: "glm5-next".into(),
            banks: std::mem::take(&mut self.banks),
            draft: self.mtp.take().map(|m| m.bank),
            loaded_bytes: self.loaded_bytes,
            host_bytes,
            computes_from_file: true,
        })
    }

    /// After `shrink_experts`: the most used host experts back on the device as far as its
    /// free memory allows (up to the size as loaded), then the experts dropped to the file
    /// read back into the host slots that leaves free (and new ones for the rest, if host
    /// memory allows), on a thread of their own (meanwhile the host computes them from the
    /// file). Before a request.
    pub fn regrow(&mut self) -> Result<bool> {
        self.poll_restore(false);
        let now = self.expert_bytes();
        let mut grew = false;
        if now < self.loaded_bytes {
            // (A bank's slots are copied into a larger buffer while the old one lives.)
            let largest = self.banks.iter().map(|b| b.device_bytes()).max().unwrap_or(0);
            let free = crate::experts::device_free(&self.gpu).saturating_sub(RESERVE + largest);
            let budget = free.min(self.loaded_bytes - now);
            if budget >= (1u64 << 30).min(self.loaded_bytes - now) {
                self.settle()?;
                let nb = self.banks.len();
                let mut on_host: Vec<(usize, usize)> = (0..nb)
                    .flat_map(|i| {
                        let b = &self.banks[i];
                        (0..b.slot.len()).filter(move |&e| b.slot[e] == u32::MAX && !b.disk[e] && b.hslot[e] != u32::MAX).map(move |e| (i, e))
                    })
                    .collect();
                on_host.sort_by(|a, b| self.heat(b.0, b.1).partial_cmp(&self.heat(a.0, a.1)).unwrap_or(std::cmp::Ordering::Equal));
                // First as many per bank as it has in the file (their host slots then take
                // those back), then the most used of the rest.
                let mut promote: Vec<Vec<usize>> = vec![Vec::new(); nb];
                let mut owed: Vec<usize> = self.banks.iter().map(|b| b.disk.iter().filter(|&&d| d).count().saturating_sub(b.free_hslots.len())).collect();
                let mut used = 0u64;
                let mut rest = Vec::new();
                for (i, e) in on_host {
                    if owed[i] == 0 {
                        rest.push((i, e));
                        continue;
                    }
                    let rec = self.banks[i].record_bytes() as u64;
                    if used + rec <= budget {
                        used += rec;
                        owed[i] -= 1;
                        promote[i].push(e);
                    }
                }
                for (i, e) in rest {
                    let rec = self.banks[i].record_bytes() as u64;
                    if used + rec > budget {
                        break;
                    }
                    used += rec;
                    promote[i].push(e);
                }
                for (i, p) in promote.iter().enumerate() {
                    self.banks[i].promote(&self.gpu, p)?;
                }
                grew = used > 0;
            }
        }
        // Experts it gave up to the file: read back now, at the disk's speed, when the host
        // has memory for all of them (computing them from the file instead is far slower on
        // long prompts, measured 2026-12-06), before the request runs.
        if self.restore.is_none() && self.banks.iter().any(|b| b.disk.iter().any(|&d| d)) {
            let t = std::time::Instant::now();
            let given: usize = self.banks.iter().map(|b| b.disk.iter().filter(|&&d| d).count() * b.record_bytes()).sum();
            let lead = self.dims.dense_lead;
            let names: Vec<Names> = (0..self.banks.len())
                .map(|i| {
                    let l = lead + i;
                    Names { gate: format!("blk.{l}.ffn_gate_exps.weight"), up: format!("blk.{l}.ffn_up_exps.weight"), down: format!("blk.{l}.ffn_down_exps.weight") }
                })
                .collect();
            // (Not all of them: the rest are computed from the file, read by the thread below.)
            let all = Bank::restore_banks(&mut self.banks, &self.gpu, self.g, &names).is_ok();
            // (Sizes and times only.)
            eprintln!("kuno-llm: read_back mib={} s={:.2} all={all}", given >> 20, t.elapsed().as_secs_f64());
        }
        // Experts the host slots do not cover (the device took back less than it gave, or
        // the host had too little memory for all of them just now): new host memory for
        // them, a chunk at a time as far as the host has it, read by a thread between replies.
        if self.restore.is_none() {
            let gpu = &self.gpu;
            'host: for b in self.banks.iter_mut() {
                loop {
                    let short = b.disk.iter().filter(|&&d| d).count().saturating_sub(b.free_hslots.len());
                    if short == 0 {
                        break;
                    }
                    if b.add_host_slots(gpu, short.min(b.per_chunk.max(1))).is_err() {
                        break 'host;
                    }
                }
            }
        }
        self.start_restore();
        Ok(grew)
    }

    /// The restore thread's records taken into the banks (`wait`: joined, else only once it
    /// has finished; `settle` stops it first).
    fn poll_restore(&mut self, wait: bool) {
        let Some(r) = self.restore.as_mut() else { return };
        if !wait && !r.handle.as_ref().is_some_and(|h| h.is_finished()) {
            return;
        }
        for (b, e, hs) in r.join() {
            self.banks[b].restored(e, hs);
        }
        self.restore = None;
    }

    /// Starts reading dropped experts (the most used first) into their banks' free host slots.
    fn start_restore(&mut self) {
        if self.restore.is_some() {
            return;
        }
        let mut jobs = Vec::new();
        for (i, b) in self.banks.iter().enumerate() {
            let Some(file) = b.file else { continue };
            let mut dropped: Vec<usize> = (0..b.disk.len()).filter(|&e| b.disk[e]).collect();
            dropped.sort_by(|&x, &y| self.heat(i, y).partial_cmp(&self.heat(i, x)).unwrap_or(std::cmp::Ordering::Equal));
            for (&e, &hs) in dropped.iter().zip(&b.free_hslots) {
                let (chunk, at) = b.host_slot_at(hs as usize);
                // SAFETY: the slot is free: no pass, copy or host computation touches it.
                let dst = unsafe { b.arena[chunk].bytes_mut()[at * 4..].as_mut_ptr() };
                jobs.push((i, e, hs, Dst(dst), file, b.record_bytes(), b.up_off, b.down_off));
            }
        }
        if jobs.is_empty() {
            return;
        }
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = stop.clone();
        let base = std::time::Instant::now();
        let busy = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let last = busy.clone();
        let handle = std::thread::Builder::new().name("kuno-restore".into()).spawn(move || {
            use rayon::prelude::*;
            // A few threads (page faults on the file overlap), leaving the rest to replies.
            let run = |jobs: Vec<(usize, usize, u32, Dst, crate::experts::FileRecords, usize, usize, usize)>| {
                jobs.into_par_iter()
                    .filter_map(|(i, e, hs, dst, file, rec, up, down)| {
                        use std::sync::atomic::Ordering::Relaxed;
                        loop {
                            if flag.load(Relaxed) {
                                return None;
                            }
                            let at = last.load(Relaxed);
                            if at == 0 || (base.elapsed().as_millis() as u64).saturating_sub(at) >= RESTORE_QUIET.as_millis() as u64 {
                                break;
                            }
                            std::thread::sleep(std::time::Duration::from_millis(20));
                        }
                        // SAFETY: as above; the slot's record is `rec` bytes inside its arena chunk.
                        let out = unsafe { std::slice::from_raw_parts_mut(dst.0, rec) };
                        file.write(e, out, up, down).ok().map(|_| (i, e, hs))
                    })
                    .collect::<Vec<_>>()
            };
            match rayon::ThreadPoolBuilder::new().num_threads(4).build() {
                Ok(pool) => pool.install(|| run(jobs)),
                Err(_) => Vec::new(),
            }
        });
        if let Ok(h) = handle {
            self.restore = Some(Restore { stop, busy, base, handle: Some(h) });
        }
    }

    fn carried(&self, sub: usize) -> Carried<'_> {
        match sub.checked_sub(1).and_then(|k| self.carry.get(k)) {
            Some([x, coef, shared, eg]) => Carried { x, coef, shared, eg },
            None => Carried { x: &self.s.x, coef: &self.s.coef, shared: &self.s.shared, eg: &self.s.eg },
        }
    }

    /// Tokens one prompt pass takes at most.
    pub fn max_pass(&self) -> usize {
        if self.pre.is_some() { MAX_BATCH * SUBS } else { MAX_BATCH }
    }

    /// A long batch's experts of bank `bi` on the device: grouped by expert, its residents
    /// from the bank, the rest from the slot the copy engine filled (block parity), summed
    /// per token into `eg`.
    fn device_experts<'a>(&'a self, p: &mut Pass<'a>, bi: usize, t: usize, eg: &'a Buffer) {
        let (s, dm) = (&self.s, &self.dims);
        let (Some(pf), b) = (self.pre.as_ref(), &self.banks[bi]) else { return };
        let (rs, lp) = (2 * dm.used, MAX_BATCH * dm.used + 8 * dm.experts);
        p.label("experts");
        p.group(self.h.route.buffer(), &s.lists, self.usage[bi].buffer(), t, dm.used, dm.experts, rs, lp);
        let nh = pf.host[bi].len();
        for mode in 0..2u32 {
            let (x, xs, y) = if mode == 0 { (&s.normed, dm.n, &s.gpos) } else { (&s.gpos, 0, &s.ppos) };
            if let Some(w) = &b.w {
                p.label("experts dev");
                p.qmec(b, mode, w, &b.resident_buf, 0, b.capacity, false, x, xs, y, &s.lists, t, dm.experts, 0);
                if nh > 0 {
                    p.indep();
                }
            }
            if nh > 0 {
                p.label("experts host");
                p.qmec(b, mode, &pf.exts[bi % 2], pf.order[bi].buffer(), 0, nh, false, x, xs, y, &s.lists, t, dm.experts, 0);
            }
        }
        p.ecomb(&s.ppos, eg, self.h.route.buffer(), &s.lists, dm.n, dm.used, t, rs, dm.experts, lp);
    }

    /// The longest prompt read hybrid (in MAX_BATCH passes; 0 without).
    fn hybrid_max(&self) -> usize {
        if self.hy.is_none() {
            return 0;
        }
        std::env::var("KUNO_LLM_HYBRID_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_BATCH)
    }

    /// Reads a prompt: passes of up to `max_pass` tokens.
    pub fn prompt(&mut self, tokens: &[u32]) -> Result<()> {
        if let Err(e) = self.bind_images(self.pos, tokens) {
            self.images.clear();
            return Err(e);
        }
        let r = self.prompt_chunks(tokens);
        // (Bound pictures serve this prompt only: later cells are text.)
        self.images.clear();
        r
    }

    /// Pictures for the next prompt, in order (each fills the next run of image tokens).
    pub fn set_images(&mut self, images: Vec<crate::vision::Encoded>) -> Result<()> {
        if self.image_token.is_none() && !images.is_empty() {
            return Err("native_images_unsupported");
        }
        self.pending_images = images;
        Ok(())
    }

    /// The pending pictures matched to `tokens`' runs of image tokens (from cell `base`).
    fn bind_images(&mut self, base: usize, tokens: &[u32]) -> Result<()> {
        self.images.clear();
        let pending = std::mem::take(&mut self.pending_images);
        let Some(pad) = self.image_token else {
            return if pending.is_empty() { Ok(()) } else { Err("native_images_unsupported") };
        };
        let n = self.dims.n;
        let mut queue = pending.into_iter();
        let mut i = 0;
        while i < tokens.len() {
            if tokens[i] != pad {
                i += 1;
                continue;
            }
            let run = tokens[i..].iter().take_while(|&&x| x == pad).count();
            let img = queue.next().ok_or("native_image_count_mismatch")?;
            if img.nx * img.ny != run || img.rows.len() != run * n {
                return Err("native_image_count_mismatch");
            }
            self.images.push((base + i, img.rows));
            i += run;
        }
        if queue.next().is_some() || tokens.last() == Some(&pad) {
            return Err("native_image_count_mismatch");
        }
        Ok(())
    }

    /// Cell `cell`'s input row: a bound picture's row there, else token `tok`'s embedding.
    fn embed_row(&self, cell: usize, tok: u32, row: &mut [f32]) -> Result<()> {
        let n = self.dims.n;
        for (start, rows) in &self.images {
            if cell >= *start && cell < start + rows.len() / n {
                row.copy_from_slice(&rows[(cell - start) * n..][..n]);
                return Ok(());
            }
        }
        self.g.rows("token_embd.weight", tok as usize, 1)?.decode_row(0, row)
    }

    fn prompt_chunks(&mut self, tokens: &[u32]) -> Result<()> {
        for chunk in tokens.chunks(self.max_pass()) {
            // (Streaming copies every host expert from host memory: none may be in the file only.)
            if self.pre.is_some() && chunk.len() >= PREFETCH_MIN && chunk.len() > self.hybrid_max() && !self.any_dropped() {
                self.forward_device(chunk)?;
            } else {
                for c in chunk.chunks(MAX_BATCH) {
                    self.forward(c)?;
                }
            }
        }
        Ok(())
    }

    /// A long batch entirely on the device, its host experts streamed on the copy engine:
    /// sub-batches of MAX_BATCH, block-major (a block's experts copied once for all).
    fn forward_device(&mut self, tokens: &[u32]) -> Result<()> {
        if let Some(r) = &self.restore {
            r.stamp();
        }
        let r = self.forward_device_inner(tokens);
        if std::env::var_os("KUNO_LLM_BUS").is_some() {
            eprintln!("vram after a long batch: {} MiB free", self.gpu.free_memory().unwrap_or(0) >> 20);
        }
        r
    }

    fn forward_device_inner(&mut self, tokens: &[u32]) -> Result<()> {
        let t = tokens.len();
        let dm = self.dims.clone();
        let n = dm.n;
        if t > self.max_pass() || self.pos + t > self.max_positions || tokens.iter().any(|&x| x as usize >= dm.vocab) {
            return Err("native_context_exceeded");
        }
        let nsub = t.div_ceil(MAX_BATCH);
        let subs: Vec<(usize, usize)> = (0..nsub)
            .map(|k| {
                let a = k * t / nsub;
                (a, (k + 1) * t / nsub - a)
            })
            .collect();
        let mut row = vec![0f32; n];
        for (k, &(a, len)) in subs.iter().enumerate() {
            let mut emb = Vec::with_capacity(len * 4 * n);
            for (i, &tok) in tokens[a..a + len].iter().enumerate() {
                self.embed_row(self.pos + a + i, tok, &mut row)?;
                for _ in 0..4 {
                    emb.extend_from_slice(&row);
                }
            }
            self.gpu.write_mapped(&self.h.emb, (k * MAX_BATCH * 4 * n * 4) as u64, &emb)?;
        }
        self.drain_trades()?;
        // Pending trades first, alone: the copy engine reads host slots they rewrite.
        if !self.pending.is_empty() {
            let mut p = Pass::new(&self.o);
            crate::experts::record_trades(&mut p, &self.banks, &self.pending, self.trade_tmp.as_ref(), self.trade_words);
            p.run(&self.gpu)?;
            drop(p);
            self.pending.clear();
        }
        // Every bank's streamed experts: host and extras.
        if let Some(pf) = self.pre.as_mut() {
            for (i, b) in self.banks.iter().enumerate() {
                pf.host[i] = (0..dm.experts as u32).filter(|&e| b.slot[e as usize] == u32::MAX || b.slot[e as usize] as usize >= b.capacity).collect();
                let mut words = pf.host[i].clone();
                words.resize(dm.experts, u32::MAX);
                let f: Vec<f32> = words.iter().map(|w| f32::from_bits(*w)).collect();
                self.gpu.write_mapped(&pf.order[i], 0, &f)?;
            }
        }
        let pos = self.pos;
        let blocks = dm.layers;
        let mut passes = Vec::with_capacity(blocks * nsub + 1);
        // Per pass: (bank, first of the block, last of the block) for MoE blocks.
        let mut tags: Vec<Option<(usize, bool, bool)>> = Vec::new();
        for l in 0..blocks {
            let bank = match &self.blocks[l].ffn {
                Ffn::Moe { bank, .. } => Some(*bank),
                Ffn::Dense { .. } => None,
            };
            for (k, &(a, len)) in subs.iter().enumerate() {
                passes.push(self.record(l, pos + a, len, 0, k, true, &[], 0, 0)?);
                tags.push(bank.map(|b| (b, k == 0, k + 1 == nsub)));
            }
        }
        // Every sub-batch's output pass (its final states into hall; the last one's logits).
        for (k, &(a, len)) in subs.iter().enumerate() {
            let rows = if k + 1 == nsub { vec![len - 1] } else { Vec::new() };
            passes.push(self.record(blocks, pos + a, len, 0, k, true, &rows, a, 0)?);
            tags.push(None);
        }
        let pf = self.pre.as_ref().ok_or("native_worker_failed")?;
        let nb = self.banks.len();
        // Bank b's copy: runs of consecutive host slots within an arena chunk, into slot b % 2.
        let copy = |b: usize, waits: &[(&Timeline, u64)]| -> Result<kuno_image::engine::gpu::Copying> {
            let bank = &self.banks[b];
            let rec = (bank.rec_words * 4) as u64;
            let mut runs: Vec<Vec<(u64, u64, u64)>> = vec![Vec::new(); bank.arena.len()];
            let host = &pf.host[b];
            let hs = |k: usize| bank.hslot[host[k] as usize] as usize;
            let mut k = 0;
            while k < host.len() {
                let h = hs(k);
                let c = h / bank.per_chunk;
                let mut m = 1;
                while k + m < host.len() && hs(k + m) == h + m && (h + m) / bank.per_chunk == c {
                    m += 1;
                }
                runs[c].push((((h % bank.per_chunk) as u64) * rec, k as u64 * rec, m as u64 * rec));
                k += m;
            }
            let list: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = bank.arena.iter().zip(&runs).map(|(a, r)| (a.buffer(), &*pf.exts[b % 2], r.as_slice())).collect();
            // SAFETY: the arenas and the extras buffer outlive the copy (waited for below);
            // the slot's earlier reader is waited for on the device.
            unsafe { self.gpu.copy_regions_begin(&list, waits, &[(&pf.copied, pf.base + b as u64 + 1)]) }
        };
        let mut pending = Vec::with_capacity(passes.len());
        let mut copies = Vec::new();
        let mut result = Ok(());
        let mut started = 0;
        for (i, p) in passes.iter().enumerate() {
            let submitted = match tags[i] {
                Some((b, first, last)) => {
                    // Copies run two banks ahead of the passes.
                    let mut ok = Ok(());
                    if first {
                        while started < nb && started < b + 2 {
                            let w = started.checked_sub(2).map(|k| (&pf.computed, pf.base + k as u64 + 1));
                            let ws: Vec<(&Timeline, u64)> = w.into_iter().collect();
                            match copy(started, &ws) {
                                Ok(x) => copies.push(x),
                                Err(e) => ok = Err(e),
                            }
                            started += 1;
                        }
                    }
                    ok.and_then(|_| {
                        let v = pf.base + b as u64 + 1;
                        let waits = [(&pf.copied, v)];
                        let signals = [(&pf.computed, v)];
                        // SAFETY: the buffers are the engine's; every pass is waited for below.
                        unsafe { p.submit_signal(&self.gpu, if first { &waits[..] } else { &[] }, if last { &signals[..] } else { &[] }) }
                    })
                }
                // SAFETY: as above.
                None => unsafe { p.submit(&self.gpu, &[]) },
            };
            match submitted {
                Ok(x) => pending.push(x),
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        for x in pending {
            if let Err(e) = x.wait() {
                result = Err(e);
            }
        }
        for x in copies {
            if let Err(e) = x.wait() {
                result = Err(e);
            }
        }
        // The extras back (the streaming overwrote them).
        if result.is_ok() {
            let mut lists: std::collections::BTreeMap<(usize, usize), Vec<(u64, u64, u64)>> = Default::default();
            for (i, b) in self.banks.iter().enumerate() {
                let rec = (b.rec_words * 4) as u64;
                for j in 0..b.extra {
                    let e = b.resident[b.capacity + j];
                    let Some((c, at)) = b.host_at(e) else { continue };
                    lists.entry((i, c)).or_default().push(((at * 4) as u64, ((b.xoff + j * b.rec_words) * 4) as u64, rec));
                }
            }
            let list: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = lists.iter().map(|(&(i, c), r)| (self.banks[i].arena[c].buffer(), &*pf.exts[i % 2], r.as_slice())).collect();
            // On the compute queue: the next passes must see them (a copy-engine copy's fence
            // does not make its writes visible to them).
            if let Err(e) = self.gpu.copy_regions(&list) {
                result = Err(e);
            }
        }
        drop(passes);
        if let Some(pf) = self.pre.as_mut() {
            pf.base += nb as u64;
        }
        result?;
        self.advance(tokens)?;
        let mut all_counts = Vec::with_capacity(self.banks.len());
        for (bank, u) in self.banks.iter_mut().zip(&self.usage) {
            let mut counts = vec![0f32; dm.experts];
            self.gpu.read_mapped(u, 0, &mut counts)?;
            let counts: Vec<u32> = counts.iter().map(|v| v.to_bits()).collect();
            bank.note_counts(&counts, subs[nsub - 1].1);
            all_counts.push(counts);
        }
        if let Some(c) = self.counts.as_mut() {
            let e = dm.experts;
            for (b, cs) in all_counts.iter().enumerate() {
                for (x, &n) in cs.iter().enumerate() {
                    c[b * e + x] += n as u64;
                }
            }
        }
        if self.trade_tmp.is_some() {
            crate::experts::plan_trades(&mut self.banks, &mut self.pending, &mut self.turn, self.trades);
        }
        self.mtp_follow(tokens, pos)
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    fn next_seq(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1) | 1 << 31;
        self.seq
    }

    /// Mixer `m` over token rows of the streams: coef and the sublayer's normed input.
    fn mix<'a>(&'a self, p: &mut Pass<'a>, m: &'a Mixer, t: usize, sub: usize) {
        let (s, n) = (&self.s, self.dims.n);
        let c = self.carried(sub);
        p.label("hc");
        p.mvt(&m.f, c.x, 0, 4 * n, &s.mix, 0, 24, t);
        p.op(&self.k.mix, vec![&s.mix, c.x, &m.params, &m.norm, c.coef, &s.normed], vec![n as u32, self.dims.sinkhorn as u32, f(self.dims.eps), f(self.dims.hc_eps)], [t as u32, 1, 1]);
    }

    /// The mixer after a sublayer: streams += its output (o1 + o2 + o3).
    fn post<'a>(&'a self, p: &mut Pass<'a>, o1: &'a Buffer, o2: &'a Buffer, o3: &'a Buffer, t: usize, sub: usize) {
        let n = self.dims.n;
        let c = self.carried(sub);
        p.label("hc");
        p.op(&self.k.post, vec![c.x, c.coef, o1, o2, o3], vec![n as u32, n as u32, n as u32], [(n as u32).div_ceil(256), t as u32, 1]);
    }

    /// Block `l`'s head pass (or the output, l == layers), starting with the previous block's
    /// FFN sum and ending with the router's choice (`seq` published after it) and the shared
    /// expert; with at most MAX_VERIFY tokens the device's experts follow (reading the route
    /// themselves), else they are `record_experts`' pass (after the host's lists).
    /// `rows`: the output pass's logits rows (of this sub-batch's tokens), `hrow` the row of
    /// `hall` its first token's final state goes to; `snaps`: KDA snapshots after each of the
    /// first `snaps` tokens (a verification's).
    #[allow(clippy::too_many_arguments)]
    fn record(&self, l: usize, pos: usize, t: usize, seq: u32, sub: usize, dev: bool, rows: &[usize], hrow: usize, snaps: u32) -> Result<Pass<'_>> {
        let (s, dm) = (&self.s, &self.dims);
        let c = self.carried(sub);
        let n = dm.n;
        let mut p = Pass::new(&self.o);
        if l == 0 {
            p.label("misc");
            p.copy(4 * n * t, 1, self.h.emb.buffer(), sub * MAX_BATCH * 4 * n, 0, c.x, 0, 0);
        } else {
            // The previous block's FFN: shared (or dense) + the device's and host's experts.
            let moe = matches!(self.blocks[l - 1].ffn, Ffn::Moe { .. });
            let (o2, o3) = match (moe, dev) {
                (true, false) => (c.eg, self.h.eh.buffer()),
                (true, true) => (c.eg, &s.zero),
                _ => (&s.zero, &s.zero),
            };
            self.post(&mut p, c.shared, o2, o3, t, sub);
        }
        if l == dm.layers {
            p.label("output");
            p.op(&self.k.fin, vec![c.x, &self.out_norm, &self.hall], vec![n as u32, f(dm.eps), (hrow * n) as u32], [1, 1, t as u32]);
            for (i, &r) in rows.iter().enumerate() {
                if i > 0 {
                    p.indep();
                }
                p.mv_large(&self.output, &self.hall, (hrow + r) * n, &s.logits, i * dm.vocab);
            }
            for i in 0..rows.len() {
                p.topk(&s.logits, i * dm.vocab, dm.vocab, TOP_CANDIDATES, &s.top_a, &s.top_b, self.h.logits.buffer(), i * 2 * TOP_CANDIDATES);
            }
            return Ok(p);
        }
        let b = &self.blocks[l];
        self.mix(&mut p, &b.attn_mix, t, sub);
        self.attention(&mut p, &b.attention, pos, t, self.snaps[l].as_ref().filter(|_| snaps > 0).map(|b| (b, snaps)));
        self.post(&mut p, &s.blk, &s.zero, &s.zero, t, sub);
        self.mix(&mut p, &b.ffn_mix, t, sub);
        match &b.ffn {
            Ffn::Dense { gu, down } => {
                p.label("dense");
                p.mvt(gu, &s.normed, 0, n, &s.gu, 0, 2 * dm.ff, t);
                p.glu(&s.gu, &s.act, dm.ff, t, dm.clamp_shared[l]);
                p.mvt(down, &s.act, 0, dm.ff, c.shared, 0, n, t);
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
                p.mvt(down, &s.act, 0, fs, c.shared, 0, n, t);
                if dev {
                    // Every expert on the device: its own and the host's streamed in.
                    self.device_experts(&mut p, *bank, t, c.eg);
                } else if t <= MAX_VERIFY {
                    // The device's experts read the router's choice themselves.
                    p.label("experts");
                    let bank = &self.banks[*bank];
                    p.moe_tokens(bank, &s.normed, 0, n, self.h.route.buffer(), 0, rs, &s.gu, &s.act, c.eg, 0, n, dm.used, t, Some(&s.part));
                }
            }
        }
        Ok(p)
    }

    /// A batch's device experts of bank `bi` (after the host's lists in `ent`).
    /// A hybrid batch's device experts of bank `bi`: the routes grouped and the residents and
    /// extras (`streamed` false; the region's extras compute stale rows the sum skips), or
    /// the streamed experts (after their copy) and the sum of the choices the mask marks.
    fn record_hybrid(&self, bi: usize, t: usize, streamed: bool) -> Pass<'_> {
        let (s, dm) = (&self.s, &self.dims);
        let mut p = Pass::new(&self.o);
        let (Some(hy), Some(pf)) = (self.hy.as_ref(), self.pre.as_ref()) else { return p };
        let b = &self.banks[bi];
        let (rs, lp) = (2 * dm.used, MAX_BATCH * dm.used + 8 * dm.experts);
        if !streamed {
            p.label("experts");
            p.group(self.h.route.buffer(), &s.lists, self.usage[bi].buffer(), t, dm.used, dm.experts, rs, lp);
            for mode in 0..2u32 {
                let (x, xs, y) = if mode == 0 { (&s.normed, dm.n, &s.gpos) } else { (&s.gpos, 0, &s.ppos) };
                if let Some(w) = &b.w {
                    p.qmec(b, mode, w, &b.resident_buf, 0, b.capacity, false, x, xs, y, &s.lists, t, dm.experts, 0);
                    if b.extra > 0 {
                        p.indep();
                    }
                }
                if b.extra > 0 {
                    p.qmec(b, mode, &pf.exts[bi % 2], &b.resident_buf, b.capacity, b.extra, false, x, xs, y, &s.lists, t, dm.experts, b.xoff);
                }
            }
            return p;
        }
        p.label("experts streamed");
        for mode in 0..2u32 {
            let (x, xs, y) = if mode == 0 { (&s.normed, dm.n, &s.gpos) } else { (&s.gpos, 0, &s.ppos) };
            p.qmec(b, mode, &pf.exts[bi % 2], hy.order.buffer(), 0, hy.cap, false, x, xs, y, &s.lists, t, dm.experts, 0);
        }
        p.ecomb_masked(&s.ppos, &s.eg, self.h.route.buffer(), &s.lists, hy.mask.buffer(), dm.n, dm.used, t, rs, dm.experts, lp);
        p
    }

    /// A hybrid batch's split of bank `bi`'s host choices (and the region's extras'): the
    /// busiest copied to the region and run there (the mask and order written), the rest
    /// returned for the CPU. The copy signals `value` (the host does without one).
    fn hybrid_lists(&self, bi: usize, routes: &[Vec<(usize, f32)>], clob: &[bool], value: u64) -> Result<(Vec<(usize, usize, f32)>, Option<kuno_image::engine::gpu::Copying>)> {
        let (Some(hy), Some(pf)) = (self.hy.as_ref(), self.pre.as_ref()) else { return Err("gpu_failed") };
        let experts = self.dims.experts;
        let bank = &self.banks[bi];
        let on_host = |e: usize| bank.slot[e] == u32::MAX || clob[e];
        let mut count = vec![0usize; experts];
        for r in routes {
            for &(e, _) in r {
                if on_host(e) {
                    count[e] += 1;
                }
            }
        }
        // Costs in choices: a copy per record, the CPU per expert plus per choice (measured on
        // the B70's bus, ~13 GB/s, against 16 threads reading ~22 GB/s of records).
        let num = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (copy_cost, fixed) = (num("KUNO_LLM_STREAM_COST", 36.0), num("KUNO_LLM_CPU_FIXED", 22.0));
        let mut busy: Vec<usize> = (0..experts).filter(|&e| count[e] > 0).collect();
        busy.sort_by_key(|&e| std::cmp::Reverse(count[e]));
        let mut cpu: f64 = busy.iter().map(|&e| count[e] as f64 + fixed).sum();
        let mut copies = 0.0;
        let mut stream = vec![u32::MAX; experts];
        let mut streamed = Vec::new();
        for &e in &busy {
            let c = count[e] as f64 + fixed;
            if streamed.len() >= hy.cap || copies + copy_cost > cpu - c {
                break;
            }
            // (One in the model file only: the host computes it from there.)
            if bank.disk[e] {
                continue;
            }
            copies += copy_cost;
            cpu -= c;
            stream[e] = streamed.len() as u32;
            streamed.push(e);
        }
        let mut host = Vec::new();
        for (t, r) in routes.iter().enumerate() {
            for &(e, w) in r {
                if stream[e] == u32::MAX && on_host(e) {
                    host.push((t, e, w));
                }
            }
        }
        let as_f = |v: &[u32]| v.iter().map(|w| f32::from_bits(*w)).collect::<Vec<_>>();
        let mut order: Vec<u32> = streamed.iter().map(|&e| e as u32).collect();
        order.resize(hy.cap, u32::MAX);
        self.gpu.write_mapped(&hy.order, 0, &as_f(&order))?;
        let mask: Vec<u32> = (0..experts).map(|e| if stream[e] != u32::MAX || !on_host(e) { 0 } else { u32::MAX }).collect();
        self.gpu.write_mapped(&hy.mask, 0, &as_f(&mask))?;
        if std::env::var_os("KUNO_LLM_HYBRID_STATS").is_some() {
            eprintln!("hybrid bank {bi}: {} streamed ({} choices), cpu {} choices of {} experts", streamed.len(), streamed.iter().map(|&e| count[e]).sum::<usize>(), host.len(), busy.len() - streamed.len());
        }
        let copy = if streamed.is_empty() {
            // (The previous block's copy signalled before this router ran: values rise.)
            hy.copied.signal(value)?;
            None
        } else {
            let rec = (bank.rec_words * 4) as u64;
            let mut runs: Vec<Vec<(u64, u64, u64)>> = vec![Vec::new(); bank.arena.len()];
            for (k, &e) in streamed.iter().enumerate() {
                let (c, w) = bank.host_at(e).ok_or("gpu_failed")?;
                runs[c].push(((w * 4) as u64, k as u64 * rec, rec));
            }
            let dst = &*pf.exts[bi % 2];
            let list: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = bank.arena.iter().zip(&runs).filter(|(_, r)| !r.is_empty()).map(|(a, r)| (a.buffer(), dst, r.as_slice())).collect();
            // SAFETY: the arenas and extras buffers are the engine's and outlive the copy
            // (waited for at the batch's end); the region's last reader (the bank two MoE
            // blocks back, same parity) finished before this block's router ran.
            Some(unsafe { self.gpu.copy_regions_begin(&list, &[], &[(&hy.copied, value)]) }?)
        };
        Ok((host, copy))
    }

    /// The extras in the hybrid region copied back from their host records.
    fn restore_region(&self, clob: &[Vec<bool>]) -> Result<()> {
        let Some(pf) = self.pre.as_ref() else { return Ok(()) };
        let mut lists: std::collections::BTreeMap<(usize, usize), Vec<(u64, u64, u64)>> = Default::default();
        for (i, b) in self.banks.iter().enumerate() {
            let rec = (b.rec_words * 4) as u64;
            for j in 0..b.extra {
                let e = b.resident[b.capacity + j];
                if !clob[i][e] {
                    continue;
                }
                let (c, at) = b.host_at(e).ok_or("gpu_failed")?;
                lists.entry((i, c)).or_default().push(((at * 4) as u64, ((b.xoff + j * b.rec_words) * 4) as u64, rec));
            }
        }
        let list: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = lists.iter().map(|(&(i, c), r)| (self.banks[i].arena[c].buffer(), &*pf.exts[i % 2], r.as_slice())).collect();
        if list.is_empty() {
            return Ok(());
        }
        // On the compute queue: the next passes must see them (a copy-engine copy's fence
        // does not make its writes visible to them).
        self.gpu.copy_regions(&list)
    }

    fn record_experts(&self, bi: usize, t: usize) -> Pass<'_> {
        let (s, dm) = (&self.s, &self.dims);
        let mut p = Pass::new(&self.o);
        p.label("experts");
        p.moe_batch(&self.banks[bi], &s.normed, dm.n, self.h.ent.buffer(), t * dm.used, [ENT_OFF, WEIGHT_OFF], &s.gu, &s.act, &s.part, self.h.route.buffer(), 2 * dm.used, &s.eg, dm.used, t);
        p
    }

    fn attention<'a>(&'a self, p: &mut Pass<'a>, a: &'a Attention, pos: usize, t: usize, snap: Option<(&'a Buffer, u32)>) {
        let (s, dm) = (&self.s, &self.dims);
        let n = dm.n;
        let tu = t as u32;
        match a {
            Attention::Kda { qkv, small, fg_b, conv, params, out, hist, state } => {
                let (d, sr) = (dm.d(), small.rows);
                p.label("kda mv");
                p.mvt(qkv, &s.normed, 0, n, &s.a, 0, 3 * d, t);
                p.indep();
                p.mvt(small, &s.normed, 0, n, &s.c, 0, sr, t);
                // f_b on f_a's 128, g_b on g_a's 128: [f | gate] in b.
                p.mvt_grouped(fg_b, &s.c, 0, sr, &s.b, 0, 2 * d, t, d, 128);
                p.label("kda");
                if t == 1 && snap.is_none() {
                    p.op(&self.k.kda, vec![&s.a, conv, hist, &s.b, &s.c, params, state, &s.out], vec![d as u32, f(dm.lower), f(dm.eps), 256], [dm.heads as u32, 1, 1]);
                } else {
                    let (sb, sn) = snap.unwrap_or((&s.zero, 0));
                    p.op(
                        &self.k.kdab,
                        vec![&s.a, conv, hist, &s.b, &s.c, params, state, &s.out, sb],
                        vec![d as u32, f(dm.lower), f(dm.eps), 256, tu, (3 * d) as u32, (2 * d) as u32, sr as u32, d as u32, sn],
                        [dm.heads as u32, 1, 1],
                    );
                }
                p.label("kda mv");
                p.mvt(out, &s.out, 0, d, &s.blk, 0, n, t);
            }
            Attention::Dsa { q_a, kv_a, norms, q_b, k_b, v_b, out, latents, idx_kg, idx_proj, idx_qb, idx_params, idx_keys, idx_pooled } => {
                let (ql, lora) = (dm.q_lora, dm.kv_lora);
                let qa = ql + lora;
                let (hq, hl, hv) = (dm.heads * dm.qk_head, dm.heads * lora, dm.heads * dm.v_head);
                let kpool = dm.kpool;
                let keep = dm.top_k / kpool;
                let score_st = (self.max_positions / 4).max(4);
                let idx_st = dm.top_k + kpool;
                // The indexer's key|gate and head weights, from the block's input.
                p.label("dsa mv");
                p.mvt(idx_kg, &s.normed, 0, n, &s.ia, 0, 288, t);
                p.indep();
                p.mvt(idx_proj, &s.normed, 0, n, &s.ia, 256, 288, t);
                p.indep();
                p.mvt(q_a, &s.normed, 0, n, &s.c, 0, qa, t);
                p.indep();
                p.mvt(kv_a, &s.normed, 0, n, &s.c, ql, qa, t);
                p.label("dsa");
                if t == 1 {
                    p.op(&self.k.dsanorm, vec![&s.c, norms, &s.out, latents], vec![ql as u32, lora as u32, pos as u32, f(dm.eps)], [1, 1, 1]);
                    p.op(&self.k.idxstore, vec![&s.ia, idx_params, idx_keys, idx_pooled], vec![pos as u32, f(1e-6)], [1, 1, 1]);
                    // Past top_k + kpool - 1 positions the indexer chooses the pools attended.
                    let pools = (pos + 1) / kpool;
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
                    return;
                }
                p.op(&self.k.dsanorm_b, vec![&s.c, norms, &s.out, latents], vec![ql as u32, lora as u32, pos as u32, f(dm.eps), qa as u32, ql as u32], [1, 1, tu]);
                for phase in [1u32, 2] {
                    p.op(&self.k.idxstore_b, vec![&s.ia, idx_params, idx_keys, idx_pooled], vec![pos as u32, f(1e-6), 288, phase], [1, 1, tu]);
                }
                let last_pools = (pos + t) / kpool;
                if last_pools > keep {
                    p.label("dsa mv");
                    p.mvt(idx_qb, &s.out, 0, ql, &s.ib, 0, 4096, t);
                    p.label("dsa");
                    p.op(
                        &self.k.idxscore_b,
                        vec![&s.ib, &s.ia, idx_pooled, &s.iscore],
                        vec![0, f(1.0 / ((128 * 32) as f32).sqrt()), 256, pos as u32, keep as u32, kpool as u32, 288, score_st as u32],
                        [(last_pools as u32).div_ceil(128), 1, tu],
                    );
                    p.op(&self.k.idxselect_b, vec![&s.iscore, &s.iidx], vec![pos as u32, keep as u32, kpool as u32, score_st as u32, idx_st as u32], [1, 1, tu]);
                }
                p.label("dsa mv");
                p.mvt(q_b, &s.out, 0, ql, &s.a, 0, hq, t);
                p.mvt_grouped(k_b, &s.a, 0, hq, &s.b, 0, hl, t, lora, dm.qk_head);
                // Small batches: each token's positions in runs over several workgroups
                // (merged by mlac), so the device has work for all its cores.
                let splits = if t < 16 { (64 / (4 * t)).clamp(1, 16) as u32 } else { 1 };
                p.label("dsa");
                p.op(
                    &self.k.mlab,
                    vec![&s.b, latents, &s.c, &s.iidx, &s.mpart],
                    vec![lora as u32, f(1.0 / (dm.qk_head as f32).sqrt()), pos as u32, dm.top_k as u32, kpool as u32, hl as u32, hl as u32, idx_st as u32],
                    [(dm.heads / 16) as u32, tu, splits],
                );
                if splits > 1 {
                    p.op(&self.k.mlac, vec![&s.mpart, &s.c], vec![lora as u32, splits, hl as u32, dm.heads as u32], [dm.heads as u32, tu, 1]);
                }
                p.label("dsa mv");
                p.mvt_grouped(v_b, &s.c, 0, hl, &s.out, 0, hv, t, dm.v_head, lora);
                p.mvt(out, &s.out, 0, hv, &s.blk, 0, n, t);
            }
        }
    }

    /// Runs `tokens` (at most MAX_BATCH) at the next positions; then `candidates()` holds the
    /// last token's most probable next tokens.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<()> {
        self.forward_snap(tokens, false, 0)
    }

    /// `forward`; with `all` every token's candidates (`candidates_at`, at most MAX_VERIFY
    /// tokens), with `snaps` KDA snapshots after each of the first `snaps` tokens (rollback).
    pub fn forward_snap(&mut self, tokens: &[u32], all: bool, snaps: u32) -> Result<()> {
        if let Some(r) = &self.restore {
            r.stamp();
        }
        let t = tokens.len();
        if (all && t > MAX_VERIFY) || snaps as usize > DRAFTS {
            return Err("native_batch_too_large");
        }
        let dm = self.dims.clone();
        let n = dm.n;
        if t == 0 || t > MAX_BATCH || self.pos + t > self.max_positions || tokens.iter().any(|&x| x as usize >= dm.vocab) {
            return Err("native_context_exceeded");
        }
        let mut emb = Vec::with_capacity(t * 4 * n);
        let mut row = vec![0f32; n];
        for (i, &tok) in tokens.iter().enumerate() {
            self.embed_row(self.pos + i, tok, &mut row)?;
            for _ in 0..4 {
                emb.extend_from_slice(&row);
            }
        }
        self.gpu.write_mapped(&self.h.emb, 0, &emb)?;
        let pos = self.pos;
        let blocks = dm.layers;
        let seqs: Vec<u32> = (0..blocks).map(|_| self.next_seq()).collect();
        // Passes: per block its head (and with a batch its device experts); per block two
        // releases: the host's lists (the experts pass waits for them) and the host's experts
        // (the next block's head waits). Block l's head waits for 2l, its experts for 2l + 1.
        let single = t <= MAX_VERIFY;
        let base = self.released;
        let committed = if self.pending.is_empty() { self.commit_trades()? } else { Vec::new() };
        let hybrid = !single && self.hy.is_some();
        let hbase = self.hy.as_ref().map_or(0, |h| h.base);
        // Per bank the extras in the hybrid region (host experts for this batch).
        let clob: Vec<Vec<bool>> = match self.hy.as_ref().filter(|_| hybrid) {
            Some(hy) => self
                .banks
                .iter()
                .map(|b| {
                    let mut c = vec![false; dm.experts];
                    for i in 0..b.extra {
                        if (b.xoff + i * b.rec_words) * 4 < hy.region {
                            c[b.resident[b.capacity + i]] = true;
                        }
                    }
                    c
                })
                .collect(),
            None => Vec::new(),
        };
        let mut passes: Vec<(Pass, u64)> = Vec::with_capacity(2 * blocks + 2);
        let mut hwait: Vec<Option<u64>> = Vec::new();
        if !self.pending.is_empty() {
            // The trades' copies first (the host computes no expert of this forward before
            // they ran: it waits for routes published after them).
            let mut p = Pass::new(&self.o);
            crate::experts::record_trades(&mut p, &self.banks, &self.pending, self.trade_tmp.as_ref(), self.trade_words);
            passes.push((p, base));
        } else if !committed.is_empty() {
            passes.push((self.record_commit(&committed)?, base));
        }
        let rows: Vec<usize> = if all { (0..t).collect() } else { vec![t - 1] };
        for l in 0..=blocks {
            passes.push((self.record(l, pos, t, seqs.get(l).copied().unwrap_or(0), 0, false, &rows, 0, snaps)?, base + 2 * l as u64));
            if !single && l < blocks {
                if let Ffn::Moe { bank, .. } = &self.blocks[l].ffn {
                    if hybrid {
                        // (The device's experts group the routes themselves: no host step.)
                        hwait.resize(passes.len(), None);
                        passes.push((self.record_hybrid(*bank, t, false), base));
                        hwait.resize(passes.len(), None);
                        passes.push((self.record_hybrid(*bank, t, true), base));
                        hwait.push(Some(hbase + l as u64 + 1));
                    } else {
                        passes.push((self.record_experts(*bank, t), base + 2 * l as u64 + 1));
                    }
                }
            }
        }
        hwait.resize(passes.len(), None);
        if Pass::profiling() && !hybrid {
            // One pass at a time, the host's work timed apart ("host lists", "host experts").
            let mut chosen: Vec<Vec<usize>> = vec![Vec::new(); self.banks.len()];
            let mut i = 0;
            if !self.pending.is_empty() {
                passes[0].0.run(&self.gpu)?;
                i = 1;
            }
            for l in 0..=blocks {
                passes[i].0.run(&self.gpu)?;
                i += 1;
                if l == blocks {
                    break;
                }
                if let Ffn::Moe { bank, .. } = &self.blocks[l].ffn {
                    let c = std::time::Instant::now();
                    let routes = self.routes(t)?;
                    let b = &self.banks[*bank];
                    let (mut host, mut device) = (Vec::new(), Vec::new());
                    for (j, r) in routes.iter().enumerate() {
                        for (k, &(e, w)) in r.iter().enumerate() {
                            chosen[*bank].push(e);
                            if b.slot[e] == u32::MAX { host.push((j, e, w)) } else { device.push((b.slot[e], j * dm.used + k, w)) }
                        }
                    }
                    if !single {
                        self.write_lists(&mut device)?;
                        passes[i].0.run(&self.gpu)?;
                        i += 1;
                    }
                    self.trades_after_route(*bank, &host)?;
                    let h = std::time::Instant::now();
                    self.host_batch(*bank, &host, t)?;
                    if let Ok(mut pr) = crate::ops::PROFILE.lock()
                        && let Some(map) = pr.as_mut()
                    {
                        let e = map.entry("host experts").or_insert((0.0, 0));
                        e.0 += h.elapsed().as_secs_f64() * 1e9;
                        e.1 += 1;
                        let e = map.entry("host lists").or_insert((0.0, 0));
                        e.0 += (h - c).as_secs_f64() * 1e9;
                        e.1 += 1;
                    }
                }
            }
            drop(passes);
            self.advance(tokens)?;
            self.adapt(&chosen);
            return self.mtp_follow(tokens, pos);
        }
        let mut pending = Vec::with_capacity(passes.len());
        let mut result = Ok(());
        for (i, (p, at)) in passes.iter().enumerate() {
            let mut waits = Vec::with_capacity(2);
            if *at != base {
                waits.push((&self.timeline, *at));
            }
            if let (Some(v), Some(hy)) = (hwait[i], self.hy.as_ref()) {
                waits.push((&hy.copied, v));
            }
            // SAFETY: the buffers are the engine's; every pass is waited for below, after the
            // timelines are released to their ends (also on failure).
            match unsafe { p.submit(&self.gpu, &waits) } {
                Ok(x) => pending.push(x),
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        let mut chosen: Vec<Vec<usize>> = vec![Vec::new(); self.banks.len()];
        let mut copies: Vec<kuno_image::engine::gpu::Copying> = Vec::new();
        let mut streamed = false;
        if result.is_ok() {
            for l in 0..blocks {
                let r = (|| -> Result<()> {
                    let Ffn::Moe { bank, .. } = &self.blocks[l].ffn else {
                        if hybrid && let Some(hy) = self.hy.as_ref() {
                            hy.copied.signal(hbase + l as u64 + 1)?;
                        }
                        self.timeline.signal(base + 2 * l as u64 + 1)?;
                        return self.timeline.signal(base + 2 * l as u64 + 2);
                    };
                    if hybrid {
                        self.wait_route(t, seqs[l])?;
                        let routes = self.routes(t)?;
                        for r in &routes {
                            chosen[*bank].extend(r.iter().map(|c| c.0));
                        }
                        let (mut host, copy) = self.hybrid_lists(*bank, &routes, &clob[*bank], hbase + l as u64 + 1)?;
                        streamed |= copy.is_some();
                        copies.extend(copy);
                        self.timeline.signal(base + 2 * l as u64 + 1)?;
                        self.host_count.fetch_add(host.len(), std::sync::atomic::Ordering::Relaxed);
                        self.trades_after_route(*bank, &host)?;
                        self.skip_light(&routes, &mut host);
                        self.host_batch(*bank, &host, t)?;
                        return self.timeline.signal(base + 2 * l as u64 + 2);
                    }
                    self.wait_route(t, seqs[l])?;
                    let routes = self.routes(t)?;
                    let b = &self.banks[*bank];
                    let mut host = Vec::new();
                    let mut device: Vec<(u32, usize, f32)> = Vec::new();
                    for (i, r) in routes.iter().enumerate() {
                        for (k, &(e, w)) in r.iter().enumerate() {
                            chosen[*bank].push(e);
                            if b.slot[e] == u32::MAX {
                                host.push((i, e, w));
                            } else {
                                device.push((b.slot[e], i * dm.used + k, w));
                            }
                        }
                    }
                    if !single {
                        self.write_lists(&mut device)?;
                    }
                    self.timeline.signal(base + 2 * l as u64 + 1)?;
                    self.host_count.fetch_add(host.len(), std::sync::atomic::Ordering::Relaxed);
                    self.trades_after_route(*bank, &host)?;
                    self.skip_light(&routes, &mut host);
                    self.host_batch(*bank, &host, t)?;
                    self.timeline.signal(base + 2 * l as u64 + 2)
                })();
                if let Err(e) = r {
                    result = Err(e);
                    break;
                }
            }
        }
        let end = base + 2 * blocks as u64;
        let release = self.timeline.signal(end);
        // (Copies may still be signalling below the end: those finish first.)
        let hend = hbase + blocks as u64;
        let mut hrelease = Ok(());
        if let Some(hy) = self.hy.as_ref().filter(|_| hybrid) {
            for x in copies.drain(..) {
                if let Err(e) = x.wait() {
                    hrelease = Err(e);
                }
            }
            if hy.copied.value().map_or(true, |v| v < hend) {
                hrelease = hrelease.and(hy.copied.signal(hend));
            }
        }
        let mut waited = Ok(());
        for x in pending {
            if let Err(e) = x.wait() {
                waited = Err(e);
            }
        }
        drop(passes);
        if let Some(hy) = self.hy.as_mut().filter(|_| hybrid) {
            hy.base = hend;
        }
        if streamed && hrelease.is_ok() && waited.is_ok() {
            waited = self.restore_region(&clob);
        }
        self.released = end;
        hrelease?;
        release?;
        waited?;
        result?;
        self.advance(tokens)?;
        self.adapt(&chosen);
        self.mtp_follow(tokens, pos)
    }

    /// The positions just run: history and the caches' record.
    fn advance(&mut self, tokens: &[u32]) -> Result<()> {
        for (i, &tok) in tokens.iter().enumerate() {
            if let Some(w) = self.written.get_mut(self.pos + i) {
                *w = tok;
            }
        }
        self.pos += tokens.len();
        self.history.extend_from_slice(tokens);
        Ok(())
    }

    /// Records differing from the file's over every bank (trade copies finished first).
    pub fn check_records(&mut self) -> Result<usize> {
        self.drain_trades()?;
        if !self.pending.is_empty() {
            let mut p = Pass::new(&self.o);
            crate::experts::record_trades(&mut p, &self.banks, &self.pending, self.trade_tmp.as_ref(), self.trade_words);
            p.run(&self.gpu)?;
            drop(p);
            self.pending.clear();
        }
        let dm = self.dims.clone();
        let mut bad = 0;
        let mut b = 0;
        for l in 0..dm.layers {
            if let Ffn::Moe { bank, .. } = &self.blocks[l].ffn {
                let n = Names { gate: format!("blk.{l}.ffn_gate_exps.weight"), up: format!("blk.{l}.ffn_up_exps.weight"), down: format!("blk.{l}.ffn_down_exps.weight") };
                bad += self.banks[*bank].check_records(&self.gpu, self.g, &n)?;
                b += 1;
            }
        }
        eprintln!("checked {b} banks");
        Ok(bad)
    }

    /// The ranked (bank, expert) pairs of the counted choices, in Strata's STRP format.
    pub fn write_profile(&self, path: &std::path::Path) -> Result<()> {
        let c = self.counts.as_ref().ok_or("profile_not_counted")?;
        let e = self.dims.experts;
        let mut pairs: Vec<(u64, usize)> = c.iter().copied().enumerate().map(|(i, n)| (n, i)).collect();
        pairs.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut out = b"STRP".to_vec();
        for w in [1u32, self.banks.len() as u32, e as u32, 0, pairs.len() as u32] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for (_, i) in pairs {
            out.extend_from_slice(&((i / e) as u16).to_le_bytes());
            out.extend_from_slice(&((i % e) as u16).to_le_bytes());
        }
        std::fs::write(path, out).map_err(|_| "profile_write_failed")
    }

    /// The banks learn the forward's choices; the next trades are planned.
    fn adapt(&mut self, chosen: &[Vec<usize>]) {
        if let Some(c) = self.counts.as_mut() {
            let e = self.dims.experts;
            for (b, ch) in chosen.iter().enumerate() {
                for &x in ch {
                    c[b * e + x] += 1;
                }
            }
        }
        self.pending.clear();
        for (bank, c) in self.banks.iter_mut().zip(chosen) {
            bank.note(c);
        }
        if self.trade_tmp.is_some() {
            if self.asy.lock().map(|a| a.is_some()).unwrap_or(false) {
                let _ = self.stage_trades();
            } else {
                crate::experts::plan_trades(&mut self.banks, &mut self.pending, &mut self.turn, self.trades);
            }
        }
    }

    /// Plans a round of trades (one per bank at most) and starts copying their incoming
    /// records into the stage, unless a round is under way.
    fn stage_trades(&mut self) -> Result<()> {
        let mut guard = self.asy.lock().map_err(|_| "gpu_failed")?;
        let Some(a) = guard.as_mut() else { return Ok(()) };
        if !a.wb.is_empty() && a.writing.is_some() && a.tl.value()? >= a.wb_v {
            if let Some(c) = a.writing.take() {
                c.wait()?;
            }
            a.wb.clear();
        }
        self.stage_round(a)
    }

    /// `stage_trades` with the state held. Experts whose host records are being written
    /// back are not brought in (their slots are in flux).
    fn stage_round(&self, a: &mut Async) -> Result<()> {
        if !a.staged.is_empty() || !a.commit.is_empty() || a.staging.is_some() {
            return Ok(());
        }
        let blocks = self.banks.len();
        let mut plan = Vec::new();
        for i in 0..blocks {
            if plan.len() >= self.trades {
                break;
            }
            let l = (a.turn + i) % blocks;
            let avoid: Vec<usize> = a.wb.iter().filter(|w| w.0 == l).map(|w| w.1).collect();
            if let Some((s, hot, cold, hs)) = self.banks[l].peek_trade(&avoid) {
                plan.push((l, s, hot, cold, hs));
            }
        }
        a.turn = (a.turn + 1) % blocks.max(1);
        if plan.is_empty() {
            return Ok(());
        }
        let words = self.trade_words;
        let stage = self.trade_stage.as_ref().ok_or("gpu_failed")?;
        let copies: Vec<(&Buffer, &Buffer, Vec<(u64, u64, u64)>)> = plan
            .iter()
            .enumerate()
            .map(|(i, &(l, _, _, _, hs))| {
                let b = &self.banks[l];
                let (chunk, at) = b.host_slot_at(hs);
                (b.arena[chunk].buffer(), stage, vec![(at as u64 * 4, (i * words * 4) as u64, b.record_bytes() as u64)])
            })
            .collect();
        let list: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = copies.iter().map(|(f, t, r)| (*f, *t, r.as_slice())).collect();
        a.v += 1;
        // (After a write-back under way: the timeline's values complete in order.)
        let after = [(&a.tl, a.wb_v)];
        let waits: &[(&Timeline, u64)] = if a.writing.is_some() { &after } else { &[] };
        // SAFETY: the arena and stage are the engine's; the copy is waited for (commit_trades,
        // drain_trades) before the stage is reused or the engine dropped.
        a.staging = Some(unsafe { self.gpu.copy_regions_begin(&list, waits, &[(&a.tl, a.v)]) }?);
        a.staged_v = a.v;
        a.staged = plan;
        Ok(())
    }

    /// A staged round's device copies and bookkeeping (the forward's first pass), when its
    /// records are in and the last write-back (from trade_tmp) is done.
    fn commit_trades(&mut self) -> Result<Vec<(usize, crate::experts::Trade)>> {
        let mut guard = self.asy.lock().map_err(|_| "gpu_failed")?;
        let Some(a) = guard.as_mut() else { return Ok(Vec::new()) };
        if a.staged.is_empty() || a.tl.value()? < a.staged_v || (!a.wb.is_empty() && a.tl.value()? < a.wb_v) {
            return Ok(Vec::new());
        }
        if let Some(c) = a.staging.take() {
            c.wait()?;
        }
        if let Some(c) = a.writing.take() {
            c.wait()?;
        }
        a.wb.clear();
        let plan = std::mem::take(&mut a.staged);
        // (i: the trade's place in the stage and trade_tmp.)
        let mut done = Vec::new();
        for (i, &(l, s, hot, cold, hs)) in plan.iter().enumerate() {
            if self.banks[l].apply_trade(s, hot, cold, hs) {
                done.push((i, (l, s, hot, cold, hs)));
            }
        }
        // The trade_tmp place of each committed trade is its stage place: commit keeps them.
        a.commit = plan.iter().map(|&x| if done.iter().any(|d| d.1 == x) { x } else { (usize::MAX, 0, 0, 0, 0) }).collect();
        Ok(done)
    }

    /// The committed trades' device copies: the outgoing records of swaps into trade_tmp,
    /// the staged ones into their slots, then the slot tables.
    fn record_commit(&self, done: &[(usize, crate::experts::Trade)]) -> Result<Pass<'_>> {
        let words = self.trade_words;
        let tmp = self.trade_tmp.as_ref().ok_or("gpu_failed")?;
        let stage = self.trade_stage.as_ref().ok_or("gpu_failed")?;
        let mut p = Pass::new(&self.o);
        p.label("trades");
        let swaps: Vec<&(usize, (usize, usize, usize, usize, usize))> = done.iter().filter(|d| self.banks[d.1.0].swaps(d.1.1)).collect();
        for (k, &&(i, (l, s, ..))) in swaps.iter().enumerate() {
            let b = &self.banks[l];
            let (in_x, word) = b.slot_word(s);
            let w = b.w.as_ref().ok_or("gpu_failed")?;
            let src = if in_x { b.xbuf.as_deref().unwrap_or(w) } else { w };
            p.copyw(b.record_bytes() / 4, src, word, tmp, i * words);
            if k + 1 < swaps.len() {
                p.indep();
            }
        }
        for &(i, (l, s, ..)) in done {
            let b = &self.banks[l];
            let (in_x, word) = b.slot_word(s);
            let w = b.w.as_ref().ok_or("gpu_failed")?;
            let dst = if in_x { b.xbuf.as_deref().unwrap_or(w) } else { w };
            p.copyw(b.record_bytes() / 4, stage, i * words, dst, word);
            p.indep();
        }
        for &(_, (l, s, hot, cold, _)) in done {
            let b = &self.banks[l];
            p.word(&b.slots, hot, s as u32);
            p.indep();
            p.word(&b.slots, cold, u32::MAX);
            p.indep();
            p.word(&b.resident_buf, s, hot as u32);
            p.indep();
        }
        Ok(p)
    }

    /// Called with a block's routes out: the committed round's write-back starts (its device
    /// copies ran before the routes); a host expert still being written back is waited for.
    fn trades_after_route(&self, bank: usize, host: &[(usize, usize, f32)]) -> Result<()> {
        let mut guard = self.asy.lock().map_err(|_| "gpu_failed")?;
        let Some(a) = guard.as_mut() else { return Ok(()) };
        if a.commit.iter().any(|c| c.0 != usize::MAX) {
            let words = self.trade_words;
            let tmp = self.trade_tmp.as_ref().ok_or("gpu_failed")?;
            let mut copies = Vec::new();
            let mut wb = Vec::new();
            for (i, &(l, s, _, cold, hs)) in a.commit.iter().enumerate() {
                if l == usize::MAX || !self.banks[l].swaps(s) {
                    continue;
                }
                let b = &self.banks[l];
                let (chunk, at) = b.host_slot_at(hs);
                copies.push((tmp, b.arena[chunk].buffer(), vec![((i * words * 4) as u64, at as u64 * 4, b.record_bytes() as u64)]));
                wb.push((l, cold));
            }
            a.commit.clear();
            if !copies.is_empty() {
                let list: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = copies.iter().map(|(f, t, r)| (*f, *t, r.as_slice())).collect();
                a.v += 1;
                // SAFETY: trade_tmp and the arena are the engine's; the copy is waited for
                // before trade_tmp is reused, the slots read, or the engine dropped.
                a.writing = Some(unsafe { self.gpu.copy_regions_begin(&list, &[], &[(&a.tl, a.v)]) }?);
                a.wb_v = a.v;
                a.wb = wb;
            }
            // The next round now, its copies behind the write-back (in by the next forward).
            if bank != usize::MAX {
                self.stage_round(a)?;
            }
        }
        if !a.wb.is_empty() && host.iter().any(|h| a.wb.contains(&(bank, h.1))) {
            if let Some(c) = a.writing.take() {
                c.wait()?;
            }
            a.wb.clear();
        }
        Ok(())
    }

    /// Every trade copy finished; a staged round not yet committed is dropped (its
    /// bookkeeping never changed), a committed one written back.
    fn drain_trades(&mut self) -> Result<()> {
        self.trades_after_route(usize::MAX, &[])?;
        let mut guard = self.asy.lock().map_err(|_| "gpu_failed")?;
        let Some(a) = guard.as_mut() else { return Ok(()) };
        if let Some(c) = a.staging.take() {
            c.wait()?;
        }
        if let Some(c) = a.writing.take() {
            c.wait()?;
        }
        a.staged.clear();
        a.wb.clear();
        Ok(())
    }

    /// The router's choices for `t` tokens: (expert, weight) per token.
    fn routes(&self, t: usize) -> Result<Vec<Vec<(usize, f32)>>> {
        let used = self.dims.used;
        let mut raw = vec![0f32; t * 2 * used];
        self.gpu.read_mapped(&self.h.route, 0, &mut raw)?;
        raw.chunks_exact(2 * used)
            .map(|r| {
                (0..used)
                    .map(|k| {
                        let e = r[k].to_bits() as usize;
                        if e >= self.dims.experts { Err("router_failed") } else { Ok((e, r[used + k])) }
                    })
                    .collect()
            })
            .collect()
    }

    /// A batch's device choices (slot, assignment, weight), grouped by slot (at most 8 a
    /// group), into `ent` for `moe_batch`.
    fn write_lists(&self, device: &mut [(u32, usize, f32)]) -> Result<()> {
        device.sort_by_key(|d| (d.0, d.1));
        let mut groups = vec![0u32; ENT_OFF];
        let mut entries = vec![0u32; GROUPS];
        let mut weights = vec![0f32; GROUPS];
        let (mut g, mut i) = (0, 0);
        while i < device.len() {
            let slot = device[i].0;
            let mut c = 0;
            while i + c < device.len() && device[i + c].0 == slot && c < 8 {
                c += 1;
            }
            groups[1 + 3 * g] = slot;
            groups[2 + 3 * g] = c as u32;
            groups[3 + 3 * g] = i as u32;
            for j in 0..c {
                entries[i + j] = device[i + j].1 as u32;
                weights[i + j] = device[i + j].2;
            }
            g += 1;
            i += c;
        }
        groups[0] = g as u32;
        let as_f = |v: &[u32]| v.iter().map(|w| f32::from_bits(*w)).collect::<Vec<_>>();
        self.gpu.write_mapped(&self.h.ent, 0, &as_f(&groups))?;
        self.gpu.write_mapped(&self.h.ent, (ENT_OFF * 4) as u64, &as_f(&entries))?;
        self.gpu.write_mapped(&self.h.ent, (WEIGHT_OFF * 4) as u64, &weights)
    }

    /// The host's experts of bank `bi` for a batch's picks (token, expert, weight) into `eh`.
    fn host_batch(&self, bi: usize, picks: &[(usize, usize, f32)], t: usize) -> Result<()> {
        let n = self.dims.n;
        let bank = &self.banks[bi];
        let out = if picks.is_empty() {
            vec![0f32; t * n]
        } else {
            let mut xs = vec![0f32; t * n];
            self.gpu.read_mapped(&self.h.xh, 0, &mut xs)?;
            if t == 1 {
                let c: Vec<(usize, f32)> = picks.iter().map(|p| (p.1, p.2)).collect();
                bank.host_sum(&c, &xs)
            } else {
                bank.host_batch(picks, &xs, t)
            }
        };
        self.gpu.write_mapped(&self.h.eh, 0, &out)
    }

    /// Leaves out of `host` (token, expert, weight) the runs `skip` drops.
    fn skip_light(&self, routes: &[Vec<(usize, f32)>], host: &mut Vec<(usize, usize, f32)>) {
        if self.skip <= 0.0 {
            return;
        }
        let before = host.len();
        host.retain(|&(j, _, w)| w >= self.skip * routes[j].iter().map(|c| c.1).sum::<f32>());
        self.skipped.fetch_add(before - host.len(), std::sync::atomic::Ordering::Relaxed);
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

    /// The last forward's most probable next tokens and their logits, largest first.
    pub fn candidates(&self) -> Result<Vec<(u32, f32)>> {
        let mut raw = vec![0f32; 2 * TOP_CANDIDATES];
        self.gpu.read_mapped(&self.h.logits, 0, &mut raw)?;
        Ok(raw.chunks_exact(2).map(|p| (p[1].to_bits(), p[0])).collect())
    }
}

impl<'g> Glm<'g> {
    /// The draft block up to its attention's input (in `normed`): the normed embedding and h
    /// side by side, eh_proj into `res`, attn_norm.
    fn mtp_front<'a>(&'a self, p: &mut Pass<'a>, m: &'a Mtp, t: usize) {
        let (s, dm) = (&self.s, &self.dims);
        let n = dm.n;
        p.label("mtp");
        p.rmsnorm(m.emb.buffer(), 0, n, &m.cat, 0, 2 * n, &m.enorm, n, t, 0, dm.eps, 1);
        p.indep();
        p.rmsnorm(&m.h, 0, n, &m.cat, n, 2 * n, &m.hnorm, n, t, 0, dm.eps, 1);
        p.mvt(&m.eh, &m.cat, 0, 2 * n, &m.res, 0, n, t);
        p.rmsnorm(&m.res, 0, n, &s.normed, 0, n, &m.attn_norm, n, t, 0, dm.eps, 1);
    }

    /// The draft block catches up on the positions `tokens` were just run at (from `pos`):
    /// cell p reads the embedding of the token at p and the main model's final state at
    /// p - 1, and writes its caches at p. Its `last` becomes the last position's state.
    fn mtp_follow(&mut self, tokens: &[u32], pos: usize) -> Result<()> {
        let Some(m) = &self.mtp else { return Ok(()) };
        let n = self.dims.n;
        let t = tokens.len();
        let mut row = vec![0f32; n];
        for a in (0..t).step_by(MAX_BATCH) {
            let len = (t - a).min(MAX_BATCH);
            let mut emb = Vec::with_capacity(len * n);
            for (i, &tok) in tokens[a..a + len].iter().enumerate() {
                self.embed_row(pos + a + i, tok, &mut row)?;
                emb.extend_from_slice(&row);
            }
            self.gpu.write_mapped(&m.emb, 0, &emb)?;
            let mut p = Pass::new(&self.o);
            p.label("mtp");
            if a == 0 {
                p.copyw(n, &m.last, 0, &m.h, 0);
            } else {
                p.copyw(n, &self.hall, (a - 1) * n, &m.h, 0);
            }
            if len > 1 {
                p.indep();
                p.copyw((len - 1) * n, &self.hall, a * n, &m.h, n);
            }
            self.mtp_front(&mut p, m, len);
            self.attention(&mut p, &m.attention, pos + a, len, None);
            p.run(&self.gpu)?;
        }
        let mut p = Pass::new(&self.o);
        p.copyw(n, &self.hall, (t - 1) * n, &m.last, 0);
        p.run(&self.gpu)
    }

    /// One draft: the draft block on `token` at `pos`, h from its `h` row 0 (then its own
    /// output state, the next draft's input). Returns its candidates.
    fn mtp_draft(&mut self, token: u32, pos: usize) -> Result<Vec<(u32, f32)>> {
        let seq = self.next_seq();
        let Some(m) = &self.mtp else { return Err("native_worker_failed") };
        let (s, dm) = (&self.s, &self.dims);
        let n = dm.n;
        let mut row = vec![0f32; n];
        self.g.rows("token_embd.weight", token as usize, 1)?.decode_row(0, &mut row)?;
        self.gpu.write_mapped(&m.emb, 0, &row)?;
        let mut p = Pass::new(&self.o);
        self.mtp_front(&mut p, m, 1);
        self.attention(&mut p, &m.attention, pos, 1, None);
        p.label("mtp");
        p.ew(4, n, &m.res, 0, &s.blk, 0, &m.inp, 0, 0.0);
        p.rmsnorm(&m.inp, 0, n, &s.normed, 0, n, &m.ffn_norm, n, 1, 0, dm.eps, 1);
        p.copy(n, 1, &s.normed, 0, 0, self.h.xh.buffer(), 0, 0);
        p.indep();
        p.mvt(&m.router, &s.normed, 0, n, &s.rl, 0, dm.experts, 1);
        p.router_sigmoid(&s.rl, &m.bias, self.h.route.buffer(), dm.experts, dm.used, dm.norm, dm.scale, 1, 2 * dm.used, seq);
        p.indep();
        let fs = m.gu.rows / 2;
        p.mvt(&m.gu, &s.normed, 0, n, &s.gu, 0, 2 * fs, 1);
        p.glu(&s.gu, &s.act, fs, 1, m.clamp_shared);
        p.mvt(&m.down, &s.act, 0, fs, &s.shared, 0, n, 1);
        p.run(&self.gpu)?;
        drop(p);
        // Its routed experts on the host.
        let route = self.routes(1)?.remove(0);
        let mut x = vec![0f32; n];
        self.gpu.read_mapped(&self.h.xh, 0, &mut x)?;
        self.gpu.write_mapped(&self.h.eh, 0, &m.bank.host_sum(&route, &x))?;
        let mut p = Pass::new(&self.o);
        p.label("mtp");
        p.ew(4, n, &m.inp, 0, &s.shared, 0, &m.post, 0, 0.0);
        p.ew(4, n, &m.post, 0, self.h.eh.buffer(), 0, &m.post, 0, 0.0);
        p.rmsnorm(&m.post, 0, n, &m.h, 0, n, &m.head_norm, n, 1, 0, dm.eps, 1);
        p.mv_large(&self.output, &m.h, 0, &s.logits, 0);
        p.topk(&s.logits, 0, dm.vocab, TOP_CANDIDATES, &s.top_a, &s.top_b, self.h.logits.buffer(), 0);
        p.run(&self.gpu)?;
        self.candidates()
    }

    /// One speculative step: `x` is the token decided for the next position (not yet run).
    /// The draft block proposes up to `drafts` tokens; one forward checks them with `x`;
    /// `sample` picks each position's token. Returns the tokens decided (the last, not yet
    /// run, is the next `x`).
    pub fn speculate(&mut self, x: u32, drafts: usize, sample: &mut dyn FnMut(&[(u32, f32)]) -> u32) -> Result<Vec<u32>> {
        let drafts = drafts.min(DRAFTS).min(self.max_positions.saturating_sub(self.pos + 1));
        if self.mtp.is_none() || drafts == 0 {
            self.forward(&[x])?;
            return Ok(vec![sample(&self.candidates()?)]);
        }
        let start = self.pos;
        if let Some(m) = &self.mtp {
            let mut p = Pass::new(&self.o);
            p.copyw(self.dims.n, &m.last, 0, &m.h, 0);
            p.run(&self.gpu)?;
        }
        let mut batch = vec![x];
        let mut y = x;
        for i in 0..drafts {
            let c = self.mtp_draft(y, start + i)?;
            y = sample(&c);
            batch.push(y);
        }
        self.forward_snap(&batch, true, drafts as u32)?;
        let mut z = Vec::with_capacity(batch.len());
        for i in 0..batch.len() {
            let zi = sample(&self.candidates_at(i)?);
            z.push(zi);
            if i + 1 >= batch.len() || batch[i + 1] != zi {
                break;
            }
        }
        let accepted = z.len() - 1;
        self.spec_stats[0] += 1;
        self.spec_stats[1] += drafts;
        self.spec_stats[2] += accepted;
        if accepted < drafts {
            self.rollback(batch.len(), accepted + 1)?;
        }
        Ok(z)
    }

    /// After a verification of `t` tokens keeps its first `keep`: the KDA states and
    /// histories from their snapshots, the draft block's `last` from that position.
    fn rollback(&mut self, t: usize, keep: usize) -> Result<()> {
        if keep == 0 || keep >= t || keep > DRAFTS {
            return Err("native_rollback_invalid");
        }
        let dm = &self.dims;
        let (d, n) = (dm.d(), dm.n);
        let state = dm.heads * dm.kda_head * dm.kda_head;
        let stride = state + 9 * d;
        let mut p = Pass::new(&self.o);
        for (b, sn) in self.blocks.iter().zip(&self.snaps) {
            if let (Attention::Kda { hist, state: st, .. }, Some(sn)) = (&b.attention, sn) {
                p.copyw(state, sn, (keep - 1) * stride, st, 0);
                p.indep();
                p.copyw(9 * d, sn, (keep - 1) * stride + state, hist, 0);
                p.indep();
            }
        }
        if let Some(m) = &self.mtp {
            p.copyw(n, &self.hall, (keep - 1) * n, &m.last, 0);
        }
        p.run(&self.gpu)?;
        drop(p);
        self.pos -= t - keep;
        self.history.truncate(self.pos);
        Ok(())
    }

    /// Row `i` of the last forward's candidates (a verification's every token).
    pub fn candidates_at(&self, i: usize) -> Result<Vec<(u32, f32)>> {
        let mut raw = vec![0f32; 2 * TOP_CANDIDATES];
        self.gpu.read_mapped(&self.h.logits, (i * 2 * TOP_CANDIDATES * 4) as u64, &mut raw)?;
        Ok(raw.chunks_exact(2).map(|p| (p[1].to_bits(), p[0])).collect())
    }

    /// The last forward's first logits row in full (constrained first tokens).
    pub fn full_logits(&self) -> Result<Vec<f32>> {
        let v = self.dims.vocab;
        let rb = self.gpu.readback((v * 4) as u64)?;
        let mut out = vec![0f32; v];
        self.gpu.read_floats(&self.s.logits, 0, &rb, &mut out)?;
        Ok(out)
    }

    pub fn sequence(&self) -> &[u32] {
        &self.history
    }
    pub fn max_positions(&self) -> usize {
        self.max_positions
    }
    /// Whether the position-indexed caches still hold `tokens` from position 0.
    pub fn holds(&self, tokens: &[u32]) -> bool {
        tokens.len() <= self.written.len() && self.written[..tokens.len()] == *tokens
    }
    pub fn point(&self, k: usize) -> Option<usize> {
        self.points.get(k).and_then(|p| p.len)
    }
    pub fn forget_points(&mut self) {
        self.points.iter_mut().for_each(|p| p.len = None);
    }

    fn copy_point(&self, k: usize, save: bool) -> Result<()> {
        let pt = self.points.get(k).ok_or("native_point_invalid")?;
        let dm = &self.dims;
        let state = dm.heads * dm.kda_head * dm.kda_head;
        let d = dm.d();
        let mut p = Pass::new(&self.o);
        let kda = self.blocks.iter().filter_map(|b| match &b.attention {
            Attention::Kda { hist, state, .. } => Some((hist, state)),
            _ => None,
        });
        for ((hist, st), buf) in kda.zip(&pt.states) {
            if save {
                p.copyw(state, st, 0, buf, 0);
                p.indep();
                p.copyw(9 * d, hist, 0, buf, state);
            } else {
                p.copyw(state, buf, 0, st, 0);
                p.indep();
                p.copyw(9 * d, buf, state, hist, 0);
            }
            p.indep();
        }
        if let Some(m) = &self.mtp {
            if save { p.copyw(dm.n, &m.last, 0, &pt.last, 0) } else { p.copyw(dm.n, &pt.last, 0, &m.last, 0) }
        }
        p.run(&self.gpu)
    }

    /// Saves the live state (right after a prompt) as point `k`.
    pub fn save_point(&mut self, k: usize) -> Result<()> {
        self.copy_point(k, true)?;
        self.points[k].len = Some(self.pos);
        Ok(())
    }

    /// Returns to point `k` (false if it is not saved, or the caches no longer hold it).
    pub fn rewind(&mut self, k: usize) -> Result<bool> {
        let Some(len) = self.point(k) else { return Ok(false) };
        if len == 0 || len > self.history.len() || !self.holds(&self.history[..len].to_vec()) {
            return Ok(false);
        }
        self.copy_point(k, false)?;
        self.pos = len;
        self.history.truncate(len);
        Ok(true)
    }

    /// Every buffer holding the sequence's state, with the bytes of it the first `pos`
    /// positions take (position-indexed caches: that prefix; KDA states: all of them).
    fn state_parts(&self, pos: usize) -> Vec<(&Buffer, u64)> {
        let (pos, max) = (pos as u64, self.max_positions as u64);
        let mut parts = Vec::new();
        let atts = self.blocks.iter().map(|b| &b.attention).chain(self.mtp.as_ref().map(|m| &m.attention));
        for a in atts {
            match a {
                Attention::Dsa { latents, idx_keys, idx_pooled, .. } => {
                    parts.push((latents, latents.bytes() / max * pos));
                    parts.push((idx_keys, idx_keys.bytes() / max * pos));
                    let rows = max / 4 + 1;
                    parts.push((idx_pooled, idx_pooled.bytes() / rows * (pos / 4 + 1).min(rows)));
                }
                Attention::Kda { hist, state, .. } => {
                    parts.push((hist, hist.bytes()));
                    parts.push((state, state.bytes()));
                }
            }
        }
        if let Some(m) = &self.mtp {
            parts.push((&m.last, m.last.bytes()));
        }
        parts
    }

    /// The sequence's state, copied to host memory (with `sequence()`, what `import_state`
    /// takes back).
    pub fn export_state(&self) -> Result<crate::model::State> {
        let parts = self.state_parts(self.pos);
        let total: u64 = parts.iter().map(|p| p.1).sum();
        let m = self.gpu.mapped(total.max(4))?;
        let mut at = 0;
        let regions: Vec<Vec<(u64, u64, u64)>> = parts.iter().map(|&(_, n)| { let r = vec![(0, at, n)]; at += n; r }).collect();
        let copies: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = parts.iter().zip(&regions).filter(|(p, _)| p.1 > 0).map(|(p, r)| (p.0, m.buffer(), r.as_slice())).collect();
        self.gpu.copy_regions(&copies)?;
        Ok(crate::model::State::new(m, total))
    }

    /// Back to the state `export_state` gave for `history` (the tokens it had run).
    pub fn import_state(&mut self, state: &crate::model::State, history: &[u32]) -> Result<()> {
        if history.len() > self.max_positions {
            return Err("native_state_invalid");
        }
        let total: u64 = self.state_parts(history.len()).iter().map(|p| p.1).sum();
        if total != state.len() {
            return Err("native_state_invalid");
        }
        self.reset()?;
        let parts = self.state_parts(history.len());
        let mut at = 0;
        let regions: Vec<Vec<(u64, u64, u64)>> = parts.iter().map(|&(_, n)| { let r = vec![(at, 0, n)]; at += n; r }).collect();
        let copies: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = parts.iter().zip(&regions).filter(|(p, _)| p.1 > 0).map(|(p, r)| (state.buffer(), p.0, r.as_slice())).collect();
        self.gpu.copy_regions(&copies)?;
        self.pos = history.len();
        self.history = history.to_vec();
        self.written[..history.len()].copy_from_slice(history);
        Ok(())
    }

    /// Back to an empty sequence with every cache, state, point, snapshot and the last
    /// forward's streams zeroed, and the token history too (`Model::scrub`).
    pub fn scrub(&mut self) -> Result<()> {
        let mut bufs: Vec<&Buffer> = self.state_parts(self.max_positions).into_iter().map(|p| p.0).collect();
        for pt in &self.points {
            bufs.extend(pt.states.iter());
            bufs.push(&pt.last);
        }
        bufs.extend(self.snaps.iter().flatten());
        bufs.extend([&self.hall, &self.s.x, &self.s.normed, &self.s.blk, &self.s.out]);
        bufs.extend(self.carry.iter().flatten());
        if let Some(m) = &self.mtp {
            bufs.extend([&m.res, &m.h, &m.cat, &m.inp, &m.post]);
        }
        self.gpu.zero(&bufs)?;
        self.forget_points();
        self.history.iter_mut().for_each(|t| *t = 0);
        self.reset()
    }

    /// Back to an empty sequence: every KDA state and history cleared (the position-indexed
    /// caches are overwritten as positions are run).
    pub fn reset(&mut self) -> Result<()> {
        let mut p = Pass::new(&self.o);
        for b in &self.blocks {
            if let Attention::Kda { hist, state, .. } = &b.attention {
                for buf in [hist, state] {
                    let n = (buf.bytes() / 4) as usize;
                    p.ew(9, n, buf, 0, buf, 0, buf, 0, 0.0);
                    p.indep();
                }
            }
        }
        if let Some(m) = &self.mtp {
            p.ew(9, self.dims.n, &m.last, 0, &m.last, 0, &m.last, 0, 0.0);
        }
        p.run(&self.gpu)?;
        drop(p);
        self.pos = 0;
        self.history.clear();
        self.written.iter_mut().for_each(|w| *w = u32::MAX);
        Ok(())
    }

}

impl crate::model::Model for Glm<'_> {
    fn set_skip(&mut self, skip: f32) -> bool {
        let changed = self.skip != skip;
        self.skip = skip;
        changed
    }
    fn prompt(&mut self, tokens: &[u32]) -> Result<()> {
        Glm::prompt(self, tokens)
    }
    fn candidates(&self) -> Result<Vec<(u32, f32)>> {
        Glm::candidates(self)
    }
    fn full_logits(&self) -> Result<Vec<f32>> {
        Glm::full_logits(self)
    }
    fn speculate(&mut self, x: u32, drafts: usize, sample: &mut crate::model::Choose) -> Result<Vec<u32>> {
        Glm::speculate(self, x, drafts, sample)
    }
    fn draft_threshold(&self) -> Option<f32> {
        Some(ACCEPT_ALL)
    }
    fn draft_limit(&self) -> usize {
        if self.mtp.is_some() { DRAFTS } else { 0 }
    }
    fn sequence(&self) -> &[u32] {
        Glm::sequence(self)
    }
    fn position(&self) -> usize {
        Glm::position(self)
    }
    fn max_positions(&self) -> usize {
        Glm::max_positions(self)
    }
    fn holds(&self, tokens: &[u32]) -> bool {
        Glm::holds(self, tokens)
    }
    fn point(&self, k: usize) -> Option<usize> {
        Glm::point(self, k)
    }
    fn save_point(&mut self, k: usize) -> Result<()> {
        Glm::save_point(self, k)
    }
    fn rewind(&mut self, k: usize) -> Result<bool> {
        Glm::rewind(self, k)
    }
    fn reset(&mut self) -> Result<()> {
        Glm::reset(self)
    }
    fn scrub(&mut self) -> Result<()> {
        Glm::scrub(self)
    }
    fn forget_points(&mut self) {
        Glm::forget_points(self)
    }
    fn set_images(&mut self, images: Vec<crate::vision::Encoded>) -> Result<()> {
        Glm::set_images(self, images)
    }
    fn free_device(&mut self, bytes: u64) -> Result<u64> {
        self.shrink_experts(bytes)
    }
    fn regrow(&mut self) -> Result<()> {
        Glm::regrow(self).map(|_| ())
    }
    fn parkable(&self) -> bool {
        true
    }
    fn park(self: Box<Self>) -> Result<crate::model::Parked> {
        Glm::park(*self)
    }
    fn export_state(&self) -> Result<crate::model::State> {
        Glm::export_state(self)
    }
    fn import_state(&mut self, state: &crate::model::State, history: &[u32]) -> Result<()> {
        Glm::import_state(self, state, history)
    }
}
