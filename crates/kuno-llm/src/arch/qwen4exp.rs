//! `qwen4exp` (Qwen3.8 Flash Next): four residual streams joined by low-rank gated
//! hyper-connections; three of every four blocks a gated delta rule (GDN), the fourth sparse
//! attention (QSA: blocks of keys chosen by an indexer, all of them up to its budget); every
//! block a mixture of 512 experts (10 chosen) plus a gated shared expert; block 1 adds a
//! hashed n-gram embedding (PLE). The reference is kuno-text's `model::Qwen4Exp`.
#![allow(non_snake_case)] // (sizes bound per model keep their constant names)
use kuno_image::engine::gpu::{Buffer, Gpu, Mapped, Timeline, bytes_of};
use kuno_text::ops::{PleHashConfig, PleTokenHistory};

use crate::ops::{Ops, Pass};
use crate::quant::{QMat, upload};
use crate::experts::{Bank, Names, record_bytes};
use crate::{Gguf, Matrix, Result};

const HC: usize = 4;
const EPS: f32 = 1e-6;
// GDN
const GK: usize = 16;
const GD: usize = 128;
const CONV: usize = 4;
// QSA
const KVH: usize = 2;
const HD: usize = 256;
const ROT: usize = 64;
const IH: usize = 4;
const ID: usize = 128;
const BUDGET: usize = 2048;
/// QSA's block of positions (the indexer scores blocks).
const BS: usize = 4;
/// Positions a token's QSA choice holds at most (the budget and an incomplete block).
const SEL: usize = BUDGET + BS;
// PLE
const PLE_DILATION: usize = 3;
/// Device memory kept free after the expert banks.
const RESERVE: u64 = 1536 << 20;
/// Strata's public routing-frequency profile of this model's experts (data/NOTICE.md).
const PROFILE: &[u8] = include_bytes!("../../data/qwen4exp-expert-profile.bin");
/// Trades staged per token at most.
const MAX_TRADES: usize = 24;
/// Logits the host receives (the most probable; the sampler's top_k is at most this).
pub use crate::model::TOP_CANDIDATES;
/// Tokens a pass takes at most (with every expert on the device; CPU_BATCH when the host
/// runs its own).
pub const MAX_BATCH: usize = 2048;
pub const CPU_BATCH: usize = 512;
/// Logits rows a pass produces at most (a verification's).
pub const MAX_LOGITS: usize = 16;

/// The sizes that differ between this architecture's models (Qwen3.8 Flash Next, Qwen4
/// 35B-A3B), from the file's metadata; the others are fixed (checked in `Dims::read`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub d: usize,
    /// The hyper-connections' rank.
    pub lr: usize,
    pub experts: usize,
    /// Experts each token chooses.
    pub top_k: usize,
    /// A routed (and the shared) expert's width.
    pub ff: usize,
    /// GDN value heads.
    pub gv: usize,
    /// QSA query heads.
    pub qh: usize,
    /// The PLE's row width (one n-gram head's).
    pub ple_dim: usize,
}

/// Experts a token chooses at most (the router kernel's limit).
pub const MAX_TOP_K: usize = 16;

impl Dims {
    pub fn read(g: &Gguf) -> Result<Self> {
        let u = |k: &str| g.uint(k);
        let dm = Self {
            d: u(".embedding_length")?,
            lr: u(".hyper_connection.low_rank")?,
            experts: u(".expert_count")?,
            top_k: u(".expert_used_count")?,
            ff: u(".expert_feed_forward_length")?,
            gv: u(".ssm.time_step_rank")?,
            qh: u(".attention.head_count")?,
            ple_dim: u(".embedding_length_per_layer_input")?,
        };
        let fixed = [
            (".hyper_connection.count", HC),
            (".ssm.group_count", GK),
            (".ssm.state_size", GD),
            (".ssm.conv_kernel", CONV),
            (".attention.head_count_kv", KVH),
            (".attention.key_length", HD),
            (".attention.value_length", HD),
            (".rope.dimension_count", ROT),
            (".attention.indexer.head_count", IH),
            (".attention.indexer.key_length", ID),
            (".attention.indexer.top_k", BUDGET),
            (".expert_shared_feed_forward_length", dm.ff),
            (".ssm.inner_size", dm.gv * GD),
            (".ple.ngram_size", PLE_DILATION),
            (".ple.conv_kernel", CONV),
        ];
        let words = dm.d % 128 == 0 && dm.ff % 128 == 0 && dm.lr % 32 == 0;
        // A token's n-gram rows (two orders of heads_per_ngram heads) fill one model-wide row.
        let ple_heads = (PLE_DILATION - 1) * u(".ple.heads_per_ngram")?;
        if ple_heads * dm.ple_dim != dm.d {
            return Err("model_architecture_unsupported");
        }
        if fixed.iter().any(|&(k, v)| u(k).ok() != Some(v)) || !words || dm.top_k == 0 || dm.top_k > MAX_TOP_K || dm.top_k > dm.experts {
            return Err("model_architecture_unsupported");
        }
        Ok(dm)
    }
    /// A hyper-connection's down rows (LR) and injection weights (HC), padded to 16 rows: one
    /// product on cooperative matrices takes them all. (Floats per token of the
    /// hyper-connections' low-rank values, and the injection's.)
    pub fn low(&self) -> usize {
        (self.lr + HC).next_multiple_of(16)
    }
    /// Words per token of the router's output (ids, weights).
    pub fn rs(&self) -> usize {
        2 * self.top_k
    }
    /// Words of the batch expert lists: groups (3 words each), entries, weights.
    pub fn groups(&self) -> usize {
        CPU_BATCH * self.top_k
    }
    pub fn ent_off(&self) -> usize {
        1 + 3 * self.groups()
    }
    pub fn weight_off(&self) -> usize {
        self.ent_off() + self.groups()
    }
    /// Positions of a batch's grouped choices at most (group.comp pads each expert's run to 8).
    pub fn lp(&self) -> usize {
        MAX_BATCH * self.top_k + 8 * self.experts
    }
}

struct Hc {
    norm: Buffer,
    /// down rows [LR], then (with injection) the injection's [HC]
    down: QMat,
    up: QMat,
}

enum Mixer {
    Gdn {
        qkv: QMat,
        gate: QMat,
        /// alpha rows [48], beta rows [48]
        ab: QMat,
        conv: Buffer,
        /// a [48], dt [48], norm [128]
        prm: Buffer,
        out: QMat,
        hist: Buffer,
        state: Buffer,
    },
    Qsa {
        q: QMat,
        k: QMat,
        v: QMat,
        qn: Buffer,
        kn: Buffer,
        ik: QMat,
        iq: QMat,
        iqn: Buffer,
        ikn: Buffer,
        out: QMat,
        kc: Buffer,
        vc: Buffer,
        ikeys: Buffer,
        /// Pooled indexer keys per complete block of BS positions.
        pooled: Buffer,
    },
}

struct Layer {
    attn: Hc,
    ffn: Hc,
    mixer: Mixer,
    router: QMat,
    sh_gate: QMat,
    sh_up: QMat,
    sh_down: QMat,
    sh_inp: QMat,
}

struct Ple {
    key: QMat,
    value: QMat,
    /// key, query and conv gammas [3][hc*d]
    prm: Buffer,
    conv: Buffer,
    hist: Buffer,
    hash: PleHashConfig,
    history: PleTokenHistory,
}

struct Scratch {
    /// The PLE's gates per token and stream (batches).
    pg: Buffer,
    /// A batch's QSA block scores (summed over the indexer heads) and one head's.
    qsum: Buffer,
    qtmp: Buffer,
    res: Buffer,
    norm: Buffer,
    up: Buffer,
    low: Buffer,
    low2: Buffer,
    x: Buffer,
    a: Buffer,
    b: Buffer,
    c: Buffer,
    d: Buffer,
    ab: Buffer,
    blk: Buffer,
    rl: Buffer,
    sg: Buffer,
    su: Buffer,
    sa: Buffer,
    shared: Buffer,
    scal: Buffer,
    gu: Buffer,
    act: Buffer,
    eg: Buffer,
    pk: Buffer,
    logits: Buffer,
    top_a: Buffer,
    top_b: Buffer,
    pv: Buffer,
    part: Buffer,
    iq: Buffer,
    graw: Buffer,
    lists: Buffer,
    hl: Buffer,
    gpos: Buffer,
    ppos: Buffer,
    zero: Buffer,
    sel: Buffer,
    cnt: Buffer,
}

/// Host-visible: the embedding (four streams), the PLE input, the FFN input for the host's
/// experts, the router's choice, the host experts' sum, the logits.
struct Host {
    emb: Mapped,
    ple: Mapped,
    xh: Mapped,
    route: Mapped,
    eh: Mapped,
    logits: Mapped,
    /// A batch's device experts: groups, entries, weights (`moe_batch`).
    ent: Mapped,
}

pub struct Qwen4Exp<'g> {
    g: &'g Gguf,
    /// The model's sizes.
    dm: Dims,
    /// Positional reads (no shared file lock) for the rows a batch reads from the file.
    rows: kuno_text::gguf::PositionalReader<'g>,
    gpu: Gpu,
    o: Ops,
    layers: Vec<Layer>,
    out_hc: Hc,
    output: QMat,
    ple: Ple,
    rope: Buffer,
    /// The rotary table's base (M-RoPE entries for image prompts are written from it).
    rope_theta: f32,
    /// Interleaved M-RoPE (rope.dimension_sections): pair i rotates by stream i % 3 (time,
    /// height, width) of its cell. Per cell, the rotary position after it (text after an image
    /// continues at p + max(nx, ny)) and whether its table entry differs from the identity.
    rot_next: Vec<u32>,
    rot_dirty: Vec<bool>,
    /// The image token (`.ple.image_token_id`) and the next prompt's images: their rows
    /// replace the embeddings of the image tokens' runs (first cell, nx, ny, rows).
    image_token: Option<u32>,
    pending_images: Vec<crate::vision::Encoded>,
    images: Vec<(usize, usize, usize, Vec<f32>)>,
    s: Scratch,
    h: Host,
    vocab: usize,
    max_positions: usize,
    pos: usize,
    /// Per block its routed experts (device bank and host).
    banks: Vec<Bank>,
    /// Seconds in device passes and in the host's experts, and host experts run.
    pub timing: [f64; 2],
    /// Seconds waiting for routers, in host experts, in trades.
    pub split: [f64; 3],
    /// Seconds before the host loop: preparing the input, recording, submitting.
    pub prep: [f64; 3],
    pub host_count: std::sync::atomic::AtomicUsize,
    /// The passes' timeline (the host releases each block's pass) and its value; the
    /// router's last sequence word.
    timeline: kuno_image::engine::gpu::Timeline,
    released: u64,
    seq: u32,
    /// Trades per token, and the block the next round starts from.
    pub trades: usize,
    turn: usize,
    /// Trades waiting for their device copy (block, slot, expert, staged at byte), and the
    /// staging they come from.
    pending: Vec<(usize, usize, usize, usize, usize)>,
    pub capacity: usize,
    /// Drafts a step takes at most (with a draft block).
    max_drafts: usize,
    /// Run single tokens through the batch path (checks).
    pub force_batch: bool,
    /// Per block how often the last device-only batch chose each expert (host-visible).
    usage: Vec<Mapped>,
    /// When set (profiling only), the streams after each pass of the last forward.
    pub trace: Option<Vec<Vec<f32>>>,
    /// Per block the recurrent state and convolution history after each of a verification's
    /// tokens but the last; the PLE convolution's.
    snaps: Vec<LayerSnap>,
    ple_snap: Buffer,
    /// The tokens at every position run so far, and per position the token last run there
    /// (the position-indexed caches' contents).
    history: Vec<u32>,
    written: Vec<u32>,
    /// The ring of device slots long batches stage host experts in (without a copy queue).
    stage: Option<Buffer>,
    pre: Option<Prefetch>,
    /// Hybrid batches: the host's busiest experts streamed to the device, the rest on the CPU.
    hy: Option<Hybrid>,
    /// Whether the forward being recorded runs every expert on the device (gpu_experts of
    /// its whole batch: sub-batches are recorded alike).
    device_pass: std::cell::Cell<bool>,
    /// Device room for the records swaps move aside (host_only banks), per trade.
    trade_tmp: Option<Buffer>,
    trade_rec_words: usize,
    /// Per sub-batch after the first (SUBS - 1, with prefetching): res, eg, shared, scal, low.
    carry: Vec<[Buffer; 5]>,
    /// Saved points: recurrent states at the end of recent prompts (device memory).
    points: Vec<Point>,
    /// The draft block (speculation), when its file was given.
    mtp: Option<Mtp>,
    /// The next MTP cell, and the row of the last forward's streams holding R(mtp_pos).
    mtp_pos: usize,
    mtp_row: usize,
    /// Speculation statistics: verification passes and drafts accepted.
    pub spec_stats: [usize; 2],
    /// Verifications that accepted 0, 1, 2, 3 drafts.
    pub spec_hist: [usize; MAX_VERIFY],
    /// Seconds per speculation phase: drafting, verifying, rollback.
    pub spec_time: [f64; 3],
    /// The load's rank of (block, expert) pairs (the public profile, else expert order),
    /// every block's record bytes, and whether long batches prefetch (`resize_experts`).
    ranked: Vec<(usize, usize)>,
    records: Vec<usize>,
    prefetch: bool,
    /// The experts' device bytes at load (what `regrow` returns to).
    loaded_bytes: u64,
}

struct LayerSnap {
    state: Buffer,
    conv: Buffer,
}

/// Tokens a verification takes at most (the token and three drafts).
pub const MAX_VERIFY: usize = 4;

/// Host experts per staging group, and groups the device's ring holds.
const STAGE_GROUP: usize = 64;
const STAGE_RING: usize = 3;
/// Pieces the device's experts are split into (their compute hides the first copies).
const DEV_PIECES: usize = 3;

/// Long batches' host experts streamed on the copy engine: per block every expert held on
/// the host (in expert order), copied to one of two device slots while earlier blocks
/// compute. Block l's pass waits for its copy; the copy into a slot waits for the pass two
/// blocks back (the slot's last reader).
/// A hybrid batch's state: per block (after its router) the host experts with the most
/// choices are copied to a region at the start of the extras buffer (two halves, by block
/// parity) and run there; the CPU runs the rest at the same time. Extras whose records lie in
/// the region count as host experts during the batch and are copied back after it.
struct Hybrid {
    /// Copy completions (the host signals blocks without copies).
    copied: Timeline,
    base: u64,
    /// Per expert u32::MAX unless the device sums its choices (ksum's mask), and the
    /// streamed experts' groups (ent's layout).
    mask: Mapped,
    order: Mapped,
    /// Experts per half and the half's words.
    cap: usize,
    half_words: usize,
}

impl Prefetch {
    fn new(gpu: &Gpu, ext: std::sync::Arc<Buffer>, slot_words: usize, blocks: usize, experts: usize) -> Result<Self> {
        Ok(Prefetch {
            ext,
            slot_words,
            order: (0..blocks).map(|_| gpu.mapped((experts * 4) as u64)).collect::<Result<Vec<_>>>()?,
            host: vec![Vec::new(); blocks],
            copied: gpu.timeline()?,
            computed: gpu.timeline()?,
            base: 0,
        })
    }
}

impl Hybrid {
    #[allow(non_snake_case)]
    fn for_banks(gpu: &Gpu, pre: Option<&Prefetch>, banks: &[Bank], EXPERTS: usize) -> Result<Option<Self>> {
        Ok(match pre {
            // (Every expert needs a host copy: extras in the region run from it.)
            Some(pf) if banks.iter().all(|b| !b.host_only && !b.arena.is_empty()) && std::env::var_os("KUNO_LLM_NO_HYBRID").is_none() => {
                let max_rec = banks.iter().map(|b| b.rec_words).max().unwrap_or(0);
                let want: usize = std::env::var("KUNO_LLM_STREAM").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
                let cap = want.min(pf.ext.bytes() as usize / (2 * max_rec * 4).max(1));
                if cap > 0 {
                    Some(Hybrid {
                        copied: gpu.timeline()?,
                        base: 0,
                        mask: gpu.mapped((EXPERTS * 4) as u64)?,
                        order: gpu.mapped((EXPERTS * 4) as u64)?,
                        cap,
                        half_words: cap * max_rec,
                    })
                } else {
                    None
                }
            }
            _ => None,
        })
    }
}

struct Prefetch {
    /// The extras buffer; slot k (block parity) from word k * slot_words.
    ext: std::sync::Arc<Buffer>,
    slot_words: usize,
    /// Per block its host experts (device copy for qmec's order, and here).
    order: Vec<Mapped>,
    host: Vec<Vec<u32>>,
    copied: Timeline,
    computed: Timeline,
    /// The timelines' value before the next forward's first block.
    base: u64,
}

/// Sub-batches of MAX_BATCH a prompt pass takes at most with prefetched experts (each
/// block's experts copied once for all of them).
pub const SUBS: usize = 4;

/// The shortest batch whose host experts are prefetched (shorter: the CPU's; measured on the
/// B70: 56 tokens 0.5 s against 2.1 s, 196 tokens 1.2 s against 2.1 s).
const PREFETCH_MIN: usize = 384;

/// The buffers carried from one block's pass to the next for one sub-batch: the streams and
/// the FFN's parts (combined at the next block's start).
struct Carried<'a> {
    res: &'a Buffer,
    eg: &'a Buffer,
    shared: &'a Buffer,
    scal: &'a Buffer,
    low: &'a Buffer,
}

/// Saved points kept (the ends of recent prompts).
pub const POINTS: usize = 2;

struct Point {
    states: Vec<Buffer>,
    ple: Buffer,
    /// The main model's streams at the point's last position (the draft block's next cell).
    r: Buffer,
    len: Option<usize>,
}

fn floats(gpu: &Gpu, v: &[f32]) -> Result<Buffer> {
    upload(gpu, bytes_of(v))
}

/// A hyper-connection's down rows with zero rows up to LOW (zero bytes decode to zeros in
/// every format).
fn padded(mut m: crate::Matrix, low: usize) -> crate::Matrix {
    let pad = low.saturating_sub(m.rows);
    m.bytes.extend(std::iter::repeat_n(0u8, pad * m.row_bytes));
    m.rows += pad;
    m
}

fn zeros(gpu: &Gpu, n: usize) -> Result<Buffer> {
    floats(gpu, &vec![0f32; n])
}

/// Where the routed experts live on the device for `budget` bytes: per block the residents
/// (in rank order), those kept in the block's own slots (`base`) and those in the shared
/// extras buffer (`extra`, from word `xoffs`), the extras buffer's bytes and one prefetch
/// slot's words. At load and whenever the engine is resized (`resize_experts`).
struct Placement {
    resident: Vec<Vec<usize>>,
    base: Vec<Vec<usize>>,
    extra: Vec<Vec<usize>>,
    xoffs: Vec<usize>,
    ext_bytes: usize,
    slot_words: usize,
}

#[allow(non_snake_case)]
fn place(records: &[usize], ranked: &[(usize, usize)], budget: usize, prefetch: bool, blocks: usize, EXPERTS: usize) -> Placement {
    let fill = |budget: usize| {
        let mut resident: Vec<Vec<usize>> = vec![Vec::new(); blocks];
        let mut used = 0;
        for &(l, e) in ranked {
            if used + records[l] > budget {
                break;
            }
            used += records[l];
            resident[l].push(e);
        }
        resident
    };
    let mut resident = fill(budget);
    // With prefetching, the extras buffer (two slots of the most host experts any block
    // has) must fit too: what demotion cannot cover comes off the residents' budget.
    if prefetch {
        let max_rec = records.iter().max().copied().unwrap_or(0);
        let mut shrink = 0;
        for _ in 0..8 {
            let fewest = resident.iter().map(Vec::len).min().unwrap_or(0);
            let used: usize = resident.iter().enumerate().map(|(l, r)| r.len() * records[l]).sum();
            // Demotion moves residents above each block's fewest into the buffer.
            let movable: usize = resident.iter().enumerate().map(|(l, r)| (r.len() - fewest) * records[l]).sum();
            let bytes = 2 * (EXPERTS - fewest) * max_rec;
            let total = used - movable.min(bytes) + bytes;
            if total <= budget {
                break;
            }
            shrink += total - budget;
            resident = fill(budget.saturating_sub(shrink));
        }
    }
    // With prefetching, the least used residents (while each block keeps at least the
    // fewest any block has) move to the shared extras buffer: two slots of the most host
    // experts any block has (records of the largest size). Long batches overwrite it
    // with the blocks' streamed experts and copy the extras back after.
    let mut base = resident.clone();
    let mut extra: Vec<Vec<usize>> = vec![Vec::new(); blocks];
    let mut ext_bytes = 0usize;
    let mut slot_words = 0;
    let mut xoffs = vec![0usize; blocks];
    if prefetch {
        let fewest = resident.iter().map(Vec::len).min().unwrap_or(0);
        let most_host = EXPERTS - fewest;
        let max_rec = records.iter().max().copied().unwrap_or(0);
        let bytes = 2 * most_host * max_rec;
        let n: usize = resident.iter().map(Vec::len).sum();
        let mut used = 0;
        let mut demoted = vec![0usize; blocks];
        for &(l, _) in ranked[..n].iter().rev() {
            if base[l].len() - demoted[l] > fewest && used + records[l] <= bytes {
                demoted[l] += 1;
                used += records[l];
            }
        }
        let mut word = 0;
        for l in 0..blocks {
            let keep = base[l].len() - demoted[l];
            extra[l] = base[l].split_off(keep);
            xoffs[l] = word;
            word += extra[l].len() * records[l] / 4;
        }
        slot_words = most_host * max_rec / 4;
        if most_host > 0 {
            ext_bytes = bytes;
        }
        if std::env::var_os("KUNO_LLM_BUS").is_some() {
            eprintln!(
                "extras {} MiB ({} experts, {} MiB used); host experts per block at most {most_host}; residents {}",
                bytes >> 20,
                extra.iter().map(Vec::len).sum::<usize>(),
                used >> 20,
                n
            );
        }
    }
    Placement { resident, base, extra, xoffs, ext_bytes, slot_words }
}

impl<'g> Qwen4Exp<'g> {
    pub fn new(g: &'g Gguf, gpu: Gpu, max_positions: usize) -> Result<Self> {
        Self::with_mtp(g, gpu, max_positions, None, None)
    }

    /// `new` with the draft block (Strata's `mtp-q2_0.gguf`) and a draft vocabulary (token
    /// ids its head scores; None: Strata's multilingual default), loaded before the banks.
    pub fn with_mtp(g: &'g Gguf, gpu: Gpu, max_positions: usize, mtp_file: Option<&Gguf>, draft_vocab: Option<Vec<u32>>) -> Result<Self> {
        Self::build(g, gpu, max_positions, mtp_file, draft_vocab, None)
    }

    /// The engine again for a model `park`ed on this device: its experts from the banks it
    /// kept in host memory, the rest from the files.
    pub fn unpark(g: &'g Gguf, gpu: Gpu, max_positions: usize, mtp_file: Option<&Gguf>, parked: crate::model::Parked) -> Result<Self> {
        if parked.arch != "qwen4exp" {
            return Err("experts_not_resizable");
        }
        Self::build(g, gpu, max_positions, mtp_file, None, Some(parked))
    }

    /// The model loaded parked (its device busy with another's request): every expert in
    /// host memory, as a load keeps them (the device's are copies), nothing on the device.
    /// What `park` leaves, so a request then only unparks (places the device's share).
    pub fn load_parked(g: &'g Gguf, gpu: &Gpu) -> Result<crate::model::Parked> {
        if g.arch != "qwen4exp" {
            return Err("model_architecture_unsupported");
        }
        let top_k = Dims::read(g)?.top_k;
        let blocks = g.uint(".block_count")?;
        let names: Vec<Names> = (0..blocks)
            .map(|l| Names { gate: format!("blk.{l}.ffn_gate_exps.weight"), up: format!("blk.{l}.ffn_up_exps.weight"), down: format!("blk.{l}.ffn_down_exps.weight") })
            .collect();
        // The whole model's host memory first (refused before anything loads).
        let host: u64 = names.iter().map(|n| crate::experts::host_bytes(g, n, 0, false)).sum::<Result<u64>>()?;
        kuno_image::host_memory::take(host)?;
        // (Pointed at the file too, as `park` leaves them: they can give host memory up.)
        // SAFETY: a model's files are not changed while it is loaded (as `park`).
        let mapped = unsafe { g.file.enable_mapped_weights() }.is_ok();
        let banks = {
            use rayon::prelude::*;
            let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().map_err(|_| "native_load_failed")?;
            pool.install(|| {
                names
                    .par_iter()
                    .map(|n| {
                        let mut b = Bank::load_split(gpu, g, n, &[], &[], None, false)?;
                        b.used = top_k;
                        if mapped {
                            let _ = b.map_file(g, n);
                        }
                        Ok(b)
                    })
                    .collect::<Result<Vec<_>>>()
            })?
        };
        // (`loaded_bytes` 0: the unpark takes the device's room, as a load.)
        Ok(crate::model::Parked { arch: "qwen4exp".into(), banks, draft: None, loaded_bytes: 0, host_bytes: 0, computes_from_file: false })
    }

    fn build(g: &'g Gguf, gpu: Gpu, max_positions: usize, mtp_file: Option<&Gguf>, draft_vocab: Option<Vec<u32>>, parked: Option<crate::model::Parked>) -> Result<Self> {
        if g.arch != "qwen4exp" {
            return Err("model_architecture_unsupported");
        }
        let dm = Dims::read(g)?;
        let (D, EXPERTS, TOP_K, FF, GV, QH, LOW, RS, GROUPS, WEIGHT_OFF, LP) = (dm.d, dm.experts, dm.top_k, dm.ff, dm.gv, dm.qh, dm.low(), dm.rs(), dm.groups(), dm.weight_off(), dm.lp());
        if g.arch != "qwen4exp" {
            return Err("model_architecture_unsupported");
        }
        let lt = std::time::Instant::now();
        let mark = |what: &str| {
            if std::env::var_os("KUNO_LLM_LOADTIME").is_some() {
                eprintln!("load {what}: {:.1} s", lt.elapsed().as_secs_f64());
            }
        };
        let o = Ops::new(&gpu)?;
        mark("kernels");
        let mat = |name: &str| -> Result<QMat> { QMat::upload(&gpu, &g.matrix(name)?, 1) };
        let vecb = |name: &str| -> Result<Buffer> { floats(&gpu, &g.vector(name)?) };
        let hc = |base: &str, inject: bool| -> Result<Hc> {
            let down = format!("{base}_down.weight");
            let inj = format!("{base}_inject.weight");
            let names: Vec<&str> = if inject { vec![&down, &inj] } else { vec![&down] };
            // Newer converters store [down | inject] as one weight, the same rows.
            let merged = format!("{base}_down_inject.weight");
            let rows = if inject && !g.has(&down) { g.matrix(&merged)? } else { g.concat(&names)? };
            Ok(Hc {
                norm: vecb(&format!("{base}_norm.weight"))?,
                down: QMat::upload(&gpu, &padded(rows, LOW), 1)?,
                up: mat(&format!("{base}_up.weight"))?,
            })
        };
        let blocks = g.uint(".block_count")?;
        let interval = g.uint(".full_attention_interval")?;
        let mut layers = Vec::with_capacity(blocks);
        for l in 0..blocks {
            let b = format!("blk.{l}.");
            let mixer = if l % interval == interval - 1 {
                Mixer::Qsa {
                    q: mat(&format!("{b}attn_q.weight"))?,
                    k: mat(&format!("{b}attn_k.weight"))?,
                    v: mat(&format!("{b}attn_v.weight"))?,
                    qn: vecb(&format!("{b}attn_q_norm.weight"))?,
                    kn: vecb(&format!("{b}attn_k_norm.weight"))?,
                    ik: mat(&format!("{b}indexer.k_proj.weight"))?,
                    iq: mat(&format!("{b}indexer.q_proj.weight"))?,
                    iqn: vecb(&format!("{b}indexer.q_norm.weight"))?,
                    ikn: vecb(&format!("{b}indexer.k_norm.weight"))?,
                    // (Room for the scored selection's rows rounded up to 16.)
                    pooled: zeros(&gpu, (max_positions / BS + 16) * ID)?,
                    out: mat(&format!("{b}attn_output.weight"))?,
                    kc: zeros(&gpu, max_positions * KVH * HD)?,
                    vc: zeros(&gpu, max_positions * KVH * HD)?,
                    ikeys: zeros(&gpu, max_positions * ID)?,
                }
            } else {
                let mut prm = g.vector(&format!("{b}ssm_a"))?;
                prm.extend(g.vector(&format!("{b}ssm_dt.bias"))?);
                prm.extend(g.vector(&format!("{b}ssm_norm.weight"))?);
                // Newer converters merge [qkv | gate] and [beta | alpha] (each by rows).
                let (qkv, gate, ab) = if g.has(&format!("{b}attn_qkv.weight")) {
                    (
                        g.matrix(&format!("{b}attn_qkv.weight"))?,
                        g.matrix(&format!("{b}attn_gate.weight"))?,
                        g.concat(&[&format!("{b}ssm_alpha.weight"), &format!("{b}ssm_beta.weight")])?,
                    )
                } else {
                    let (n_qkv, n_v) = (2 * GK * GD + GV * GD, GV * GD);
                    let qg = format!("{b}attn_qkv_gate.weight");
                    let ba = format!("{b}ssm_beta_alpha.weight");
                    let mut ab = g.rows(&ba, GV, GV)?;
                    ab.rows += GV;
                    ab.bytes.extend_from_slice(&g.rows(&ba, 0, GV)?.bytes);
                    (g.rows(&qg, 0, n_qkv)?, g.rows(&qg, n_qkv, n_v)?, ab)
                };
                Mixer::Gdn {
                    qkv: QMat::upload(&gpu, &qkv, 1)?,
                    gate: QMat::upload(&gpu, &gate, 1)?,
                    ab: QMat::upload(&gpu, &ab, 1)?,
                    conv: vecb(&format!("{b}ssm_conv1d.weight"))?,
                    prm: floats(&gpu, &prm)?,
                    out: mat(&format!("{b}ssm_out.weight"))?,
                    hist: zeros(&gpu, (2 * GK * GD + GV * GD) * (CONV - 1))?,
                    state: zeros(&gpu, GV * GD * GD)?,
                }
            };
            layers.push(Layer {
                attn: hc(&format!("{b}hc_attn"), true)?,
                ffn: hc(&format!("{b}hc_ffn"), true)?,
                mixer,
                router: mat(&format!("{b}ffn_gate_inp.weight"))?,
                sh_gate: mat(&format!("{b}ffn_gate_shexp.weight"))?,
                sh_up: mat(&format!("{b}ffn_up_shexp.weight"))?,
                sh_down: mat(&format!("{b}ffn_down_shexp.weight"))?,
                sh_inp: mat(&format!("{b}ffn_gate_inp_shexp.weight"))?,
            });
        }
        let mut pprm = g.vector("blk.1.ple_norm_key.weight")?;
        pprm.extend(g.vector("blk.1.ple_norm_query.weight")?);
        pprm.extend(g.vector("blk.1.ple_norm_conv.weight")?);
        let ple_rows = g.file.tensors()["per_layer_token_embd.weight"].row_count();
        let vocab = g.file.tensors()["output.weight"].row_count() as usize;
        let hash = PleHashConfig::new(
            g.uints(".ple.layer_multipliers")?.into_iter().map(|v| v as u64).collect(),
            g.uints(".ple.head_vocab_sizes")?.into_iter().map(|v| v as u64).collect(),
            g.uints(".ple.head_offsets")?.into_iter().map(|v| v as u64).collect(),
            g.uint(".ple.heads_per_ngram")?,
            g.uint(".ple.eos_token_id")? as i32,
            vocab as u32,
            ple_rows,
        )
        .map_err(|_| "model_metadata_invalid")?;
        let history = PleTokenHistory::new(&hash);
        let ple = Ple {
            key: mat("blk.1.ple_key.weight")?,
            value: mat("blk.1.ple_value.weight")?,
            prm: floats(&gpu, &pprm)?,
            conv: vecb("blk.1.ple_conv1d.weight")?,
            hist: zeros(&gpu, HC * D * (CONV - 1) * PLE_DILATION)?,
            hash,
            history,
        };
        // cos/sin per position as the reference computes them (f32).
        let theta = g.float(".rope.freq_base")?;
        let half = ROT / 2;
        let mut table = Vec::with_capacity(max_positions * half * 2);
        for p in 0..max_positions {
            for i in 0..half {
                let angle = p as f32 * theta.powf(-(i as f32) / half as f32);
                let (s, c) = angle.sin_cos();
                table.push(c);
                table.push(s);
            }
        }
        let rope = floats(&gpu, &table)?;
        let t = MAX_BATCH;
        let s = Scratch {
            res: zeros(&gpu, t * HC * D)?,
            norm: zeros(&gpu, t * HC * D)?,
            up: zeros(&gpu, t * HC * D)?,
            low: zeros(&gpu, t * LOW)?,
            low2: zeros(&gpu, t * LOW)?,
            x: zeros(&gpu, t * D)?,
            a: zeros(&gpu, t * QH * 2 * HD)?,
            b: zeros(&gpu, t * (2 * GK * GD + GV * GD))?,
            c: zeros(&gpu, t * GV * GD)?,
            d: zeros(&gpu, t * GV * GD)?,
            ab: zeros(&gpu, t * 2 * GV)?,
            blk: zeros(&gpu, t * D)?,
            rl: zeros(&gpu, t * EXPERTS)?,
            sg: zeros(&gpu, t * 2 * FF)?,
            su: zeros(&gpu, t * FF)?,
            sa: zeros(&gpu, t * FF)?,
            shared: zeros(&gpu, t * D)?,
            scal: zeros(&gpu, t.max(4))?,
            gu: zeros(&gpu, CPU_BATCH * TOP_K * 2 * FF)?,
            act: zeros(&gpu, CPU_BATCH * TOP_K * FF)?,
            eg: zeros(&gpu, t * D)?,
            pk: zeros(&gpu, t * HC * D)?,
            pg: zeros(&gpu, t * HC)?,
            logits: zeros(&gpu, MAX_LOGITS * vocab)?,
            top_a: zeros(&gpu, 2 * (vocab / 1024 + 1) * TOP_CANDIDATES)?,
            top_b: zeros(&gpu, 2 * (vocab / 1024 + 1) * TOP_CANDIDATES)?,
            pv: zeros(&gpu, t * D)?,
            part: zeros(&gpu, CPU_BATCH * TOP_K * D)?,
            iq: zeros(&gpu, t * IH * ID)?,
            graw: zeros(&gpu, t * GV * GD)?,
            lists: zeros(&gpu, 2 * EXPERTS + LP + t * TOP_K)?,
            hl: zeros(&gpu, EXPERTS)?,
            gpos: zeros(&gpu, LP * 2 * FF)?,
            ppos: zeros(&gpu, LP * D)?,
            zero: zeros(&gpu, t * D)?,
            sel: zeros(&gpu, t * SEL)?,
            qsum: zeros(&gpu, t.next_multiple_of(8) * (max_positions / BS).next_multiple_of(16))?,
            qtmp: zeros(&gpu, t.next_multiple_of(8) * (max_positions / BS).next_multiple_of(16))?,
            cnt: zeros(&gpu, t)?,
        };
        let h = Host {
            emb: gpu.mapped((SUBS * t * HC * D * 4) as u64)?,
            ple: gpu.mapped((SUBS * t * D * 4) as u64)?,
            xh: gpu.mapped((t * D * 4) as u64)?,
            route: gpu.mapped(((t * RS + 1) * 4) as u64)?,
            eh: gpu.mapped((t * D * 4) as u64)?,
            logits: gpu.mapped((MAX_LOGITS * 2 * TOP_CANDIDATES * 4) as u64)?,
            ent: gpu.mapped(((WEIGHT_OFF + GROUPS) * 4) as u64)?,
        };
        let timeline = gpu.timeline()?;
        let usage = (0..blocks).map(|_| gpu.mapped((EXPERTS * 4) as u64)).collect::<Result<Vec<_>>>()?;
        // A point's buffers: per GDN block its state and convolution history.
        let snaps_layout: Vec<usize> = layers
            .iter()
            .flat_map(|l| match l.mixer {
                Mixer::Gdn { .. } => vec![GV * GD * GD, (2 * GK * GD + GV * GD) * (CONV - 1)],
                Mixer::Qsa { .. } => vec![],
            })
            .collect();
        let gpu_points = gpu.clone();
        let ple_snap = zeros(&gpu, HC * D * (CONV - 1) * PLE_DILATION * (MAX_VERIFY - 1))?;
        let snaps = layers
            .iter()
            .map(|l| -> Result<LayerSnap> {
                Ok(match l.mixer {
                    Mixer::Gdn { .. } => LayerSnap {
                        state: zeros(&gpu, GV * GD * GD * (MAX_VERIFY - 1))?,
                        conv: zeros(&gpu, (2 * GK * GD + GV * GD) * (CONV - 1) * (MAX_VERIFY - 1))?,
                    },
                    Mixer::Qsa { .. } => LayerSnap { state: zeros(&gpu, 4)?, conv: zeros(&gpu, 4)? },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        mark("blocks");
        let out_hc = hc("output_hc", false)?;
        let output = mat("output.weight")?;
        // The few-token kernels of every weight format in the model, made now (not mid-reply).
        let kinds: std::collections::BTreeSet<u32> = g.file.tensors().values().map(|i| i.dtype().gguf_id()).collect();
        for &kind in &kinds {
            for cols in 2..=MAX_VERIFY as u32 {
                let _ = o.ggml_cols(kind, cols);
            }
            let _ = o.qmmc_kind(kind);
        }
        // The device's memory left (less a reserve) holds the same number of experts per block.
        let names: Vec<Names> = (0..blocks)
            .map(|l| Names {
                gate: format!("blk.{l}.ffn_gate_exps.weight"),
                up: format!("blk.{l}.ffn_up_exps.weight"),
                down: format!("blk.{l}.ffn_down_exps.weight"),
            })
            .collect();
        mark("output and few-token kernels");
        let mtp = match mtp_file {
            Some(m) => {
                // Strata's subset is of Qwen3.8's vocabulary (pretokenizer qwen35); others' drafts
                // score every token.
                let qwen38 = g.meta("tokenizer.ggml.pre").and_then(kuno_text::MetadataValue::as_str) == Some("qwen35");
                let dv = draft_vocab.unwrap_or_else(|| {
                    if qwen38 {
                        DRAFT_VOCAB.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
                    } else {
                        (0..vocab as u32).collect()
                    }
                });
                if dv.iter().any(|&v| v as usize >= vocab) {
                    return Err("mtp_vocab_invalid");
                }
                Some(Mtp::load(&gpu, m, g, dv, max_positions, dm)?)
            }
            None => None,
        };
        mark("draft block");
        let records: Vec<usize> = names.iter().map(|n| record_bytes(g, n)).collect::<Result<_>>()?;
        // Long batches' host experts: streamed on the copy engine into two device slots of a
        // block's host experts each, else staged by shaders through a ring.
        let prefetch = o.qmec.is_some() && gpu.has_copy_queue() && std::env::var_os("KUNO_LLM_NO_PREFETCH").is_none();
        let subs = if prefetch { std::env::var("KUNO_LLM_SUBS").ok().and_then(|v| v.parse().ok()).unwrap_or(SUBS).clamp(1, SUBS) } else { 1 };
        let carry = (1..subs)
            .map(|_| -> Result<[Buffer; 5]> {
                let t = MAX_BATCH;
                Ok([zeros(&gpu, t * HC * D)?, zeros(&gpu, t * D)?, zeros(&gpu, t * D)?, zeros(&gpu, t.max(4))?, zeros(&gpu, t * LOW)?])
            })
            .collect::<Result<Vec<_>>>()?;
        let stage = match &o.qmec {
            Some(_) if !prefetch && std::env::var_os("KUNO_LLM_NO_STAGE").is_none() => {
                Some(gpu.buffer((STAGE_RING * STAGE_GROUP * records.iter().max().copied().unwrap_or(0)) as u64)?)
            }
            _ => None,
        };
        let free = crate::experts::device_free(&gpu).saturating_sub(RESERVE) as usize;
        let budget = std::env::var("KUNO_LLM_EXPERT_MIB").ok().and_then(|v| v.parse::<usize>().ok()).map(|m| m << 20).unwrap_or(free);
        // The most used (block, expert) pairs first (Strata's public profile), until the
        // device's memory is spent: busier blocks get more slots. With prefetching, the two
        // slots (the most host experts of any block) come out of the same memory.
        // (Without a profile of the model, every block starts with its lowest-numbered experts
        // in equal numbers; trades bring in the ones replies use.)
        // (The profile is Qwen3.8 Flash Next's: no other model's.)
        let qwen38 = g.meta("tokenizer.ggml.pre").and_then(kuno_text::MetadataValue::as_str) == Some("qwen35");
        let ranked = qwen38
            .then(|| crate::experts::read_profile(PROFILE, blocks, EXPERTS).ok())
            .flatten()
            .unwrap_or_else(|| (0..EXPERTS).flat_map(|e| (0..blocks).map(move |l| (l, e))).collect());
        // Parked: the most used lately first (the profile's order among equals).
        let mut order = ranked.clone();
        if let Some(p) = parked.as_ref() {
            if p.banks.len() != blocks {
                return Err("experts_not_resizable");
            }
            let uses = |&(l, e): &(usize, usize)| p.banks[l].uses.get(e).copied().unwrap_or(0.0);
            order.sort_by(|a, b| uses(b).total_cmp(&uses(a)));
        }
        let Placement { resident, base, extra, xoffs, ext_bytes, slot_words } = place(&records, &order, budget, prefetch, blocks, EXPERTS);
        let ext = if ext_bytes > 0 { Some(std::sync::Arc::new(gpu.buffer(ext_bytes as u64)?)) } else { None };
        let pre = match &ext {
            Some(e) => Some(Prefetch::new(&gpu, e.clone(), slot_words, blocks, EXPERTS)?),
            None => None,
        };
        let capacity = resident.iter().map(Vec::len).sum::<usize>() / blocks;
        let loaded = parked.as_ref().map(|p| p.loaded_bytes).filter(|&b| b > 0);
        let banks = if let Some(p) = parked {
            let mut banks = p.banks;
            // (Experts it gave up while parked: back from the file first; this engine computes
            // only from host records.)
            crate::experts::Bank::restore_banks(&mut banks, &gpu, g, &names)?;
            for (l, b) in banks.iter_mut().enumerate() {
                b.reslot(&gpu, &base[l], &extra[l], ext.as_ref().map(|e| (e, xoffs[l])))?;
            }
            banks
        } else {
        // The whole model's host memory first (refused before anything loads).
        let host: u64 = names.iter().map(|n| crate::experts::host_bytes(g, n, 0, false)).sum::<Result<u64>>()?;
        kuno_image::host_memory::take(host)?;
        // Four banks at a time (their reads, page pinning and uploads overlap).
        {
            use rayon::prelude::*;
            let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().map_err(|_| "native_load_failed")?;
            pool.install(|| {
                names
                    .par_iter()
                    .enumerate()
                    .map(|(l, n)| {
                        let mut b = Bank::load_split(&gpu, g, n, &base[l], &extra[l], ext.as_ref().map(|e| (e, xoffs[l])), false)?;
                        // (The experts kernels read the route lists with this stride.)
                        b.used = TOP_K;
                        Ok(b)
                    })
                    .collect::<Result<Vec<_>>>()
            })?
        }
        };
        mark("banks");
        // The expert kernels of the banks' formats, made now (not mid-prompt).
        for b in &banks {
            let _ = o.qmec_kind(b.gkind.gguf_id());
            let _ = o.qmec_kind(b.dkind.gguf_id());
        }
        let hy = Hybrid::for_banks(&gpu, pre.as_ref(), &banks, EXPERTS)?;
        Ok(Self {
            dm,
            rows: g.file.positional_reader().map_err(|_| "model_read_failed")?,
            out_hc,
            output,
            g,
            gpu,
            o,
            layers,
            ple,
            rope,
            rope_theta: g.float(".rope.freq_base")?,
            rot_next: vec![0; max_positions],
            rot_dirty: vec![false; max_positions],
            image_token: g.uint(".ple.image_token_id").ok().map(|v| v as u32),
            pending_images: Vec::new(),
            images: Vec::new(),
            s,
            h,
            vocab,
            max_positions,
            pos: 0,
            banks,
            stage,
            hy,
            device_pass: Default::default(),
            pre,
            carry,
            trade_tmp: None,
            trade_rec_words: records.iter().max().copied().unwrap_or(0) / 4,
            timing: [0.0; 2],
            split: [0.0; 3],
            prep: [0.0; 3],
            host_count: Default::default(),
            timeline,
            released: 0,
            seq: 0,
            trades: std::env::var("KUNO_LLM_TRADES").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_TRADES),
            turn: 0,
            pending: Vec::new(),
            capacity,
            // Each drafted token brings the host experts its verification uses: with large
            // records (BF16: 6 MiB an expert, Qwen4's) one draft pays and more cost more than
            // they save; small ones (Qwen3.8's IQ3_S) take every draft. KUNO_LLM_DRAFTS overrides.
            max_drafts: std::env::var("KUNO_LLM_DRAFTS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(if records.iter().max().copied().unwrap_or(0) > 4 << 20 { 1 } else { DRAFTS })
                .min(DRAFTS),
            force_batch: std::env::var("KUNO_LLM_FORCE_BATCH").is_ok(),
            usage,
            trace: None,
            snaps,
            ple_snap,
            history: Vec::new(),
            written: vec![u32::MAX; max_positions],
            points: (0..POINTS)
                .map(|_| -> Result<Point> {
                    Ok(Point {
                        states: snaps_layout.iter().map(|&n| zeros(&gpu_points, n)).collect::<Result<Vec<_>>>()?,
                        ple: zeros(&gpu_points, HC * D * (CONV - 1) * PLE_DILATION)?,
                        r: zeros(&gpu_points, HC * D)?,
                        len: None,
                    })
                })
                .collect::<Result<Vec<_>>>()?,
            mtp,
            mtp_pos: 0,
            mtp_row: 0,
            spec_stats: [0; 2],
            spec_hist: [0; MAX_VERIFY],
            spec_time: [0.0; 3],
            ranked,
            records,
            prefetch,
            loaded_bytes: 0,
        })
        .map(|mut e: Self| {
            e.loaded_bytes = loaded.unwrap_or_else(|| e.expert_bytes());
            e
        })
    }

    /// The device memory the routed experts take now (the banks' slots and the extras).
    pub fn expert_bytes(&self) -> u64 {
        self.banks.iter().map(Bank::device_bytes).sum::<u64>() + self.pre.as_ref().map_or(0, |p| p.ext.bytes())
    }

    /// Re-places the routed experts on the device in `budget` bytes (at most what is free
    /// once they let go of theirs, less the reserve): the most used lately first (the load's
    /// rank breaks ties), from their copies in host memory (no file reads). Smaller frees the
    /// device for other models; larger brings experts back. Replies run the same, slower or
    /// faster. Between requests only. Returns the bytes the experts take now.
    pub fn resize_experts(&mut self, budget: u64) -> Result<u64> {
        if self.banks.iter().any(|b| b.host_only || b.arena.is_empty()) {
            return Err("experts_not_resizable");
        }
        // A placement that fails part way (device memory taken meanwhile) leaves the fewest
        // experts on the device instead (never a half-placed model).
        match self.place_experts(budget) {
            Ok(bytes) => Ok(bytes),
            Err(_) if budget > 0 => self.place_experts(0),
            Err(e) => Err(e),
        }
    }

    fn place_experts(&mut self, budget: u64) -> Result<u64> {
        let blocks = self.banks.len();
        let experts = self.dm.experts;
        // (Trades waiting for their copy: the new placement replaces them.)
        self.pending.clear();
        let mut ranked = self.ranked.clone();
        let uses = |&(l, e): &(usize, usize)| self.banks[l].uses.get(e).copied().unwrap_or(0.0);
        ranked.sort_by(|a, b| uses(b).total_cmp(&uses(a)));
        // The old device copies go first.
        for b in &mut self.banks {
            b.w = None;
            b.xbuf = None;
        }
        self.hy = None;
        self.pre = None;
        let free = crate::experts::device_free(&self.gpu).saturating_sub(RESERVE);
        let budget = budget.min(free) as usize;
        let Placement { resident, base, extra, xoffs, ext_bytes, slot_words } = place(&self.records, &ranked, budget, self.prefetch, blocks, experts);
        let ext = if ext_bytes > 0 { Some(std::sync::Arc::new(self.gpu.buffer(ext_bytes as u64)?)) } else { None };
        for (l, b) in self.banks.iter_mut().enumerate() {
            b.reslot(&self.gpu, &base[l], &extra[l], ext.as_ref().map(|e| (e, xoffs[l])))?;
        }
        self.pre = match &ext {
            Some(e) => Some(Prefetch::new(&self.gpu, e.clone(), slot_words, blocks, experts)?),
            None => None,
        };
        self.hy = Hybrid::for_banks(&self.gpu, self.pre.as_ref(), &self.banks, experts)?;
        self.capacity = resident.iter().map(Vec::len).sum::<usize>() / blocks.max(1);
        Ok(self.expert_bytes())
    }

    /// The extras whose records lie in the hybrid region, per block (overwritten by hybrid
    /// batches and copied back after them), and how many of their device records differ
    /// from the file now.
    pub fn check_region(&self) -> Result<(usize, usize)> {
        let Some(hy) = self.hy.as_ref() else { return Ok((0, 0)) };
        let (mut n, mut bad) = (0, 0);
        for (l, b) in self.banks.iter().enumerate() {
            let inside: Vec<usize> = (0..b.extra).filter(|i| b.xoff + i * b.rec_words < 2 * hy.half_words).map(|i| b.resident[b.capacity + i]).collect();
            if inside.is_empty() {
                continue;
            }
            n += inside.len();
            let names = Names { gate: format!("blk.{l}.ffn_gate_exps.weight"), up: format!("blk.{l}.ffn_up_exps.weight"), down: format!("blk.{l}.ffn_down_exps.weight") };
            let k = b.check_some(&self.gpu, self.g, &names, &inside, false)?;
            if k > 0 && std::env::var_os("KUNO_LLM_CHECK_VERBOSE").is_some() {
                let trades: Vec<_> = self.pending.iter().filter(|t| t.0 == l).map(|t| (t.1, t.2, t.3)).collect();
                eprintln!("  (block {l}: region extras {inside:?}; trades waiting, slot/in/out: {trades:?})");
            }
            bad += k;
        }
        Ok((n, bad))
    }

    /// After a shrink: the experts take back what the device has free (up to their size at
    /// load), when that is worth a re-placement (1 GiB, or a tenth of that size). Returns
    /// whether they grew.
    pub fn regrow(&mut self) -> Result<bool> {
        let now = self.expert_bytes();
        if now >= self.loaded_bytes {
            return Ok(false);
        }
        let room = now + crate::experts::device_free(&self.gpu).saturating_sub(RESERVE);
        let target = room.min(self.loaded_bytes);
        if target < now + (1u64 << 30).min(self.loaded_bytes / 10) {
            return Ok(false);
        }
        self.resize_experts(target)?;
        Ok(true)
    }

    /// Mismatched records over every bank (device slots and host copies against the file).
    pub fn check_experts(&self) -> Result<usize> {
        let mut bad = 0;
        for (l, b) in self.banks.iter().enumerate() {
            let n = Names { gate: format!("blk.{l}.ffn_gate_exps.weight"), up: format!("blk.{l}.ffn_up_exps.weight"), down: format!("blk.{l}.ffn_down_exps.weight") };
            let k = b.check_records(&self.gpu, self.g, &n)?;
            if k > 0 && std::env::var_os("KUNO_LLM_CHECK_VERBOSE").is_some() {
                let trades: Vec<_> = self.pending.iter().filter(|t| t.0 == l).map(|t| (t.1, t.2)).collect();
                eprintln!("  (block {l}; trades waiting for their copy, slot and expert: {trades:?})");
            }
            bad += k;
        }
        Ok(bad)
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    /// The routes of a pass's `tokens` (as the router wrote them): per token its choices.
    fn routes(&self, tokens: usize) -> Result<Vec<Vec<(usize, f32)>>> {
        let dm = self.dm;
        let (EXPERTS, TOP_K, RS) = (dm.experts, dm.top_k, dm.rs());
        let mut raw = vec![0f32; tokens * RS];
        self.gpu.read_mapped(&self.h.route, 0, &mut raw)?;
        raw.chunks_exact(RS)
            .map(|r| {
                let mut c = vec![(0, 0.0); TOP_K];
                for (k, o) in c.iter_mut().enumerate() {
                    *o = (r[k].to_bits() as usize, r[TOP_K + k]);
                    if o.0 >= EXPERTS {
                        return Err("router_failed");
                    }
                }
                Ok(c)
            })
            .collect()
    }

    /// One token's host experts of block `l` (those not on the device) for the FFN input in
    /// `xh`, into `eh`. Returns the choice.
    fn host_experts(&self, l: usize) -> Result<Vec<usize>> {
        let dm = self.dm;
        let D = dm.d;
        let route = self.routes(1)?.remove(0);
        let bank = &self.banks[l];
        let chosen: Vec<(usize, f32)> = route.iter().copied().filter(|(e, _)| bank.slot[*e] == u32::MAX).collect();
        self.host_count.fetch_add(chosen.len(), std::sync::atomic::Ordering::Relaxed);
        let all = route.iter().map(|c| c.0).collect();
        if chosen.is_empty() {
            self.gpu.write_mapped(&self.h.eh, 0, &vec![0f32; D])?;
            return Ok(all);
        }
        let mut x = vec![0f32; D];
        self.gpu.read_mapped(&self.h.xh, 0, &mut x)?;
        self.gpu.write_mapped(&self.h.eh, 0, &bank.host_sum(&chosen, &x))?;
        Ok(all)
    }

    /// A batch's expert lists for block `l`'s device experts (into `ent`): the choices
    /// grouped by slot, at most 8 per group. Returns every choice, and the host's picks.
    fn batch_lists(&self, l: usize, routes: &[Vec<(usize, f32)>]) -> Result<(Vec<usize>, Vec<(usize, usize, f32)>)> {
        let dm = self.dm;
        let (TOP_K, GROUPS, ENT_OFF, WEIGHT_OFF) = (dm.top_k, dm.groups(), dm.ent_off(), dm.weight_off());
        let bank = &self.banks[l];
        let mut device: Vec<(u32, usize, f32)> = Vec::new();
        let mut host = Vec::new();
        let mut all = Vec::new();
        for (t, r) in routes.iter().enumerate() {
            for (k, &(e, w)) in r.iter().enumerate() {
                all.push(e);
                if bank.slot[e] == u32::MAX {
                    host.push((t, e, w));
                } else {
                    device.push((bank.slot[e], t * TOP_K + k, w));
                }
            }
        }
        device.sort_by_key(|d| (d.0, d.1));
        let mut groups = vec![0u32; ENT_OFF];
        let mut entries = vec![0u32; GROUPS];
        let mut weights = vec![0f32; GROUPS];
        let mut g = 0;
        let mut i = 0;
        while i < device.len() {
            let slot = device[i].0;
            let mut n = 0;
            while i + n < device.len() && device[i + n].0 == slot && n < 8 {
                n += 1;
            }
            groups[1 + 3 * g] = slot;
            groups[2 + 3 * g] = n as u32;
            groups[3 + 3 * g] = i as u32;
            for j in 0..n {
                entries[i + j] = device[i + j].1 as u32;
                weights[i + j] = device[i + j].2;
            }
            g += 1;
            i += n;
        }
        groups[0] = g as u32;
        let as_f = |v: &[u32]| v.iter().map(|w| f32::from_bits(*w)).collect::<Vec<_>>();
        self.gpu.write_mapped(&self.h.ent, 0, &as_f(&groups))?;
        self.gpu.write_mapped(&self.h.ent, (ENT_OFF * 4) as u64, &as_f(&entries))?;
        self.gpu.write_mapped(&self.h.ent, (WEIGHT_OFF * 4) as u64, &weights)?;
        self.host_count.fetch_add(host.len(), std::sync::atomic::Ordering::Relaxed);
        Ok((all, host))
    }

    /// A hybrid batch's lists for block `l`: the device's experts (not in the region) as
    /// batch_lists writes them; of the host's (and the region's extras), the busiest copied
    /// to the block's half of the region and listed in the hybrid groups, the rest returned
    /// for the CPU. The copy signals `value` (the host does without one).
    #[allow(clippy::type_complexity)]
    fn hybrid_lists(&self, l: usize, routes: &[Vec<(usize, f32)>], clob: &[bool], value: u64) -> Result<(Vec<usize>, Vec<(usize, usize, f32)>, Option<kuno_image::engine::gpu::Copying>)> {
        let dm = self.dm;
        let EXPERTS = dm.experts;
        let (Some(hy), Some(pf)) = (self.hy.as_ref(), self.pre.as_ref()) else { return Err("gpu_failed") };
        let bank = &self.banks[l];
        let on_host = |e: usize| bank.slot[e] == u32::MAX || clob[e];
        // Choices per host expert; the busiest streamed while the copies cost less than the
        // CPU's remaining work (costs in choices: COPY per record, FIXED per CPU expert).
        let mut count = vec![0usize; EXPERTS];
        for r in routes {
            for &(e, _) in r {
                if on_host(e) {
                    count[e] += 1;
                }
            }
        }
        let num = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (copy_cost, fixed) = (num("KUNO_LLM_STREAM_COST", 4.0), num("KUNO_LLM_CPU_FIXED", 4.0));
        let mut busy: Vec<usize> = (0..EXPERTS).filter(|&e| count[e] > 0).collect();
        busy.sort_by_key(|&e| std::cmp::Reverse(count[e]));
        let mut cpu: f64 = busy.iter().map(|&e| count[e] as f64 + fixed).sum();
        let mut copies = 0.0;
        let mut stream = vec![u32::MAX; EXPERTS];
        let mut streamed = Vec::new();
        for &e in &busy {
            let c = count[e] as f64 + fixed;
            if streamed.len() >= hy.cap || copies + copy_cost > cpu - c {
                break;
            }
            copies += copy_cost;
            cpu -= c;
            stream[e] = streamed.len() as u32;
            streamed.push(e);
        }
        // The host's choices (the rest the device's); the streamed experts in stream order.
        let mut host = Vec::new();
        let mut all = Vec::new();
        for (t, r) in routes.iter().enumerate() {
            for &(e, w) in r {
                all.push(e);
                if stream[e] == u32::MAX && on_host(e) {
                    host.push((t, e, w));
                }
            }
        }
        let as_f = |v: &[u32]| v.iter().map(|w| f32::from_bits(*w)).collect::<Vec<_>>();
        let mut order: Vec<u32> = streamed.iter().map(|&e| e as u32).collect();
        order.resize(hy.cap, u32::MAX);
        self.gpu.write_mapped(&hy.order, 0, &as_f(&order))?;
        let mask: Vec<u32> = (0..EXPERTS).map(|e| if stream[e] != u32::MAX || !on_host(e) { 0 } else { u32::MAX }).collect();
        self.gpu.write_mapped(&hy.mask, 0, &as_f(&mask))?;
        self.host_count.fetch_add(host.len(), std::sync::atomic::Ordering::Relaxed);
        // The copy (the region's half for this block's parity; its earlier reader, block
        // l - 2, finished before this block's router ran).
        let copy = if streamed.is_empty() {
            // (The previous block's copy signalled before this router ran: values rise.)
            hy.copied.signal(value)?;
            None
        } else {
            let rec = (bank.rec_words * 4) as u64;
            let at = ((l % 2) * hy.half_words * 4) as u64;
            let mut runs: Vec<Vec<(u64, u64, u64)>> = vec![Vec::new(); bank.arena.len()];
            for (k, &e) in streamed.iter().enumerate() {
                let (c, w) = bank.host_at(e).ok_or("gpu_failed")?;
                runs[c].push(((w * 4) as u64, at + k as u64 * rec, rec));
            }
            let list: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> =
                bank.arena.iter().zip(&runs).filter(|(_, r)| !r.is_empty()).map(|(a, r)| (a.buffer(), &*pf.ext, r.as_slice())).collect();
            // SAFETY: the arenas and the extras buffer are the engine's and outlive the copy
            // (waited for at the batch's end); the half's last reader is done (above).
            let c0 = std::time::Instant::now();
            let x = unsafe { self.gpu.copy_regions_begin(&list, &[], &[(&hy.copied, value)]) }?;
            if std::env::var_os("KUNO_LLM_HYBRID_STATS").is_some() {
                // (Diagnosis: the copy waited for here, timed.)
                x.wait()?;
                let picks: usize = streamed.iter().map(|&e| count[e]).sum();
                eprintln!("hybrid {l}: {} streamed ({picks} choices, {} MiB) in {:.1} ms; cpu {} choices of {} experts", streamed.len(), (streamed.len() * bank.rec_words * 4) >> 20, c0.elapsed().as_secs_f64() * 1e3, host.len(), busy.len() - streamed.len());
                None
            } else {
                Some(x)
            }
        };
        Ok((all, host, copy))
    }

    /// The extras in the hybrid region copied back from their host records.
    fn restore_region(&self, clob: &[Vec<bool>]) -> Result<()> {
        let Some(pf) = self.pre.as_ref() else { return Ok(()) };
        let mut lists: std::collections::BTreeMap<(usize, usize), Vec<(u64, u64, u64)>> = Default::default();
        for (l, b) in self.banks.iter().enumerate() {
            let rec = (b.rec_words * 4) as u64;
            for i in 0..b.extra {
                let e = b.resident[b.capacity + i];
                if !clob[l][e] {
                    continue;
                }
                let (c, at) = b.host_at(e).ok_or("gpu_failed")?;
                lists.entry((l, c)).or_default().push(((at * 4) as u64, ((b.xoff + i * b.rec_words) * 4) as u64, rec));
            }
        }
        let copies: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = lists.iter().map(|(&(l, c), r)| (self.banks[l].arena[c].buffer(), &*pf.ext, r.as_slice())).collect();
        if copies.is_empty() {
            return Ok(());
        }
        // On the compute queue, not the copy engine: the next passes read these records, and
        // a fence wait does not make the copy engine's writes visible to them (the compute
        // side kept the streamed records cached: decode then ran the wrong experts).
        self.gpu.copy_regions(&copies)
    }

    /// Records the token's choices and trades up to TRADES experts between host and device.
    fn adapt(&mut self, chosen: Vec<Vec<usize>>) -> Result<()> {
        let t = std::time::Instant::now();
        let r = self.adapt_(chosen);
        self.split[2] += t.elapsed().as_secs_f64();
        r
    }
    fn adapt_(&mut self, chosen: Vec<Vec<usize>>) -> Result<()> {
        for (bank, c) in self.banks.iter_mut().zip(&chosen) {
            bank.note(c);
        }
        self.plan_trades()
    }

    fn adapt_trades(&mut self) -> Result<()> {
        let t = std::time::Instant::now();
        let r = self.plan_trades();
        self.split[2] += t.elapsed().as_secs_f64();
        r
    }

    fn plan_trades(&mut self) -> Result<()> {
        // Plan up to `trades` (the copies, from the arenas, run at the start of the next
        // forward).
        crate::experts::plan_trades(&mut self.banks, &mut self.pending, &mut self.turn, self.trades.min(MAX_TRADES));
        Ok(())
    }

    /// The staged trades' device copies and slot-table updates (recorded first in a forward).
    fn record_trades<'a>(&'a self, p: &mut Pass<'a>) {
        crate::experts::record_trades(p, &self.banks, &self.pending, self.trade_tmp.as_ref(), self.trade_rec_words);
    }

    /// Records hyper-connection `hc`'s read of `t` tokens' streams into `s.x`; its
    /// injection weights (if any) are left in `low` (rows `LOW` apart) at `LR`.
    fn hc_read<'a>(&'a self, p: &mut Pass<'a>, hc: &'a Hc, t: usize, sub: usize) {
        let dm = self.dm;
        let (D, LR, LOW) = (dm.d, dm.lr, dm.low());
        let s = &self.s;
        let c = self.carried(sub);
        let lw = hc.down.rows;
        p.label("hc");
        p.rmsnorm(c.res, 0, D, &s.norm, 0, D, &hc.norm, D, HC * t, 1, EPS, HC);
        if t == 1 {
            p.mv_ex(&hc.down, &s.norm, 0, c.low, 0, LR, 1.0 / HC as f32, false);
            p.hcup(&hc.up, c.low, LOW, &s.norm, &s.x, D, HC, 1);
        } else if t > MAX_VERIFY {
            // Long batches: the down rows and the injection's (padded to LOW) on cooperative
            // matrices, the up-projection, then the mix.
            if Pass::profiling() {
                p.label("hc down");
            }
            p.mvt(&hc.down, &s.norm, 0, HC * D, c.low, 0, LOW, t);
            if Pass::profiling() {
                p.label("hc up");
            }
            p.ew(0, LOW * t, c.low, 0, c.low, 0, &s.low2, 0, 1.0 / HC as f32);
            p.mvt(&hc.up, &s.low2, 0, LOW, &s.up, 0, HC * D, t);
            if Pass::profiling() {
                p.label("hc mix");
            }
            p.hcmix(&s.norm, &s.up, &s.x, D, HC, t);
        } else {
            p.mvt(&hc.down, &s.norm, 0, HC * D, c.low, 0, LOW, t);
            p.ew(0, LOW * t, c.low, 0, c.low, 0, &s.low2, 0, 1.0 / HC as f32);
            p.hcup(&hc.up, &s.low2, LOW, &s.norm, &s.x, D, HC, t);
        }
        let _ = lw;
    }

    /// Records block `l`'s head for `t` tokens at `pos` (`l == blocks`: the output head's),
    /// starting with the previous block's FFN sum and ending with the router's choice (the
    /// word `seq` published after it) and the shared expert. With one token the device's
    /// experts follow (reading the route themselves).
    fn record(&self, l: usize, pos: usize, t: usize, seq: u32, logits_rows: &[usize], snap: bool, sub: usize) -> Result<Pass<'_>> {
        let dm = self.dm;
        let (D, LR, EXPERTS, TOP_K, FF, GV, QH, LOW, RS, LP) = (dm.d, dm.lr, dm.experts, dm.top_k, dm.ff, dm.gv, dm.qh, dm.low(), dm.rs(), dm.lp());
        let s = &self.s;
        let c = self.carried(sub);
        let snaps = if snap { Some(&self.snaps) } else { None };
        let blocks = self.layers.len();
        let mut p = Pass::new(&self.o);
        p.label("misc");
        if l == 0 {
            p.copy(HC * D * t, 1, self.h.emb.buffer(), sub * MAX_BATCH * HC * D, 0, c.res, 0, 0);
        } else {
            // The previous block's FFN: host + device experts, the gated shared expert.
            let eh = if self.device_pass.get() { &s.zero } else { self.h.eh.buffer() };
            p.ffncomb(c.res, eh, c.eg, c.shared, c.scal, c.low, LR, LOW, D, HC, t);
        }
        if l == blocks {
            self.hc_read(&mut p, &self.out_hc, t, sub);
            p.label("output");
            for (i, &row) in logits_rows.iter().enumerate() {
                if i > 0 {
                    p.indep();
                }
                p.mv_large(&self.output, &s.x, row * D, &s.logits, i * self.vocab);
            }
            for i in 0..logits_rows.len() {
                p.topk(&s.logits, i * self.vocab, self.vocab, TOP_CANDIDATES, &s.top_a, &s.top_b, self.h.logits.buffer(), i * 2 * TOP_CANDIDATES);
            }
            return Ok(p);
        }
        let layer = &self.layers[l];
        if l == 1 {
            let pl = &self.ple;
            p.label("ple");
            // The rows into device memory first (the products read their input once per tile
            // of rows: across the bus that was 80 reads of it).
            p.copy(D * t, 1, self.h.ple.buffer(), sub * MAX_BATCH * D, 0, &s.blk, 0, 0);
            p.mvt(&pl.key, &s.blk, 0, D, &s.pk, 0, HC * D, t);
            p.indep();
            if Pass::profiling() {
                p.label("ple value");
            }
            p.mvt(&pl.value, &s.blk, 0, D, &s.pv, 0, D, t);
            if Pass::profiling() {
                p.label("ple op");
            }
            if t > MAX_VERIFY && !snap {
                p.ple_batch(c.res, &s.pk, &s.pv, &pl.prm, &pl.conv, &pl.hist, &s.pg, D, HC, CONV, PLE_DILATION, EPS, t);
            } else {
                p.ple(c.res, &s.pk, &s.pv, &pl.prm, &pl.conv, &pl.hist, D, HC, CONV, PLE_DILATION, EPS, t, if snap { Some(&self.ple_snap) } else { None });
            }
        }
        self.hc_read(&mut p, &layer.attn, t, sub);
        match &layer.mixer {
            Mixer::Gdn { qkv, gate, ab, conv, prm, out, hist, state } => {
                let w = 2 * GK * GD + GV * GD;
                p.label("gdn mv");
                p.mvt(qkv, &s.x, 0, D, &s.a, 0, w, t);
                p.indep();
                p.mvt(gate, &s.x, 0, D, &s.c, 0, GV * GD, t);
                p.indep();
                p.mvt(ab, &s.x, 0, D, &s.ab, 0, 2 * GV, t);
                p.label("gdn conv");
                p.conv(&s.a, &s.b, conv, hist, w, CONV, 1, true, t, w, snaps.map(|v| &v[l].conv));
                p.label("gdn rule");
                if std::env::var("KUNO_LLM_OLD_GDN").is_ok() {
                    p.gdn(&s.b, &s.ab, prm, &s.c, state, &s.d, GV, GK, EPS, t, [w, 2 * GV, GV * GD], snaps.map(|v| &v[l].state));
                } else {
                    p.gdn_fast(&s.b, &s.ab, prm, &s.c, state, &s.graw, &s.d, GV, GK, EPS, t, [w, 2 * GV, GV * GD], snaps.map(|v| &v[l].state));
                }
                p.label("gdn mv");
                p.mvt(out, &s.d, 0, GV * GD, &s.blk, 0, D, t);
            }
            Mixer::Qsa { q, k, v, qn, kn, ik, iq, iqn, ikn, out, kc, vc, ikeys, pooled } => {
                let kv = KVH * HD;
                let sparse = pos + t > BUDGET;
                p.label("qsa");
                p.mvt(q, &s.x, 0, D, &s.a, 0, 2 * QH * HD, t);
                p.indep();
                p.mvt(k, &s.x, 0, D, &s.c, 0, kv, t);
                p.indep();
                p.mvt(v, &s.x, 0, D, vc, pos * kv, kv, t);
                p.indep();
                if sparse {
                    p.mvt(iq, &s.x, 0, D, &s.iq, 0, IH * ID, t);
                    p.indep();
                }
                p.mvt(ik, &s.x, 0, D, ikeys, pos * ID, ID, t);
                p.rmsnorm(&s.a, 0, 2 * HD, &s.b, 0, HD, qn, HD, QH * t, 0, EPS, 1);
                p.indep();
                if sparse {
                    p.rmsnorm(&s.iq, 0, ID, &s.iq, 0, ID, iqn, ID, IH * t, 0, EPS, 1);
                    p.indep();
                }
                p.rmsnorm(&s.c, 0, HD, kc, pos * kv, HD, kn, HD, KVH * t, 0, EPS, 1);
                // The blocks this batch completes get their pooled keys.
                let (b0, b1) = (pos / BS, (pos + t) / BS);
                if b1 > b0 {
                    p.indep();
                    p.pool(ikeys, pooled, ikn, &self.rope, ID, BS, b0, b1 - b0, ROT, EPS);
                }
                p.rope(&s.b, 0, QH * HD, &self.rope, QH, HD, ROT, pos, t);
                p.indep();
                if sparse {
                    p.rope(&s.iq, 0, IH * ID, &self.rope, IH, ID, ROT, pos, t);
                    p.indep();
                }
                p.rope(kc, pos * kv, kv, &self.rope, KVH, HD, ROT, pos, t);
                if sparse {
                    p.label("qsa select");
                    // Batches: the blocks' scores per indexer head on cooperative matrices
                    // (the pooled keys as an f32 matrix), relu'd and summed, then selected.
                    let nbr = ((pos + t) / BS).next_multiple_of(16);
                    if t > MAX_VERIFY && nbr <= (self.max_positions / BS).next_multiple_of(16) && std::env::var_os("KUNO_LLM_QSEL_OLD").is_none() {
                        for h in 0..IH {
                            let y = if h == 0 { &s.qsum } else { &s.qtmp };
                            p.mm_f32(pooled, nbr, ID, &s.iq, h * ID, IH * ID, y, 0, nbr, t);
                            p.ew(if h == 0 { 11 } else { 12 }, t * nbr, y, 0, y, 0, &s.qsum, 0, 0.0);
                        }
                        p.qsel_scored(&s.qsum, nbr, &s.sel, &s.cnt, IH, ID, BS, pos, BUDGET / BS, SEL, t);
                    } else {
                        p.qsel(&s.iq, IH * ID, pooled, &s.sel, &s.cnt, IH, ID, BS, pos, BUDGET / BS, SEL, t);
                    }
                }
                p.label("qsa attend");
                p.flash_sel(&s.b, QH * HD, kc, vc, &s.d, QH * HD, &s.a, [HD, 2 * HD, 2 * QH * HD], QH, KVH, HD, pos, t, if sparse { Some((&s.sel, &s.cnt, SEL)) } else { None });
                p.label("qsa");
                p.mvt(out, &s.d, 0, QH * HD, &s.blk, 0, D, t);
                let _ = (IH, ID);
            }
        }
        p.label("hc");
        if Pass::profiling() {
            p.label("hc comb");
        }
        p.hccomb(c.res, &s.blk, D, c.low, LR, LOW, D, HC, t);
        self.hc_read(&mut p, &layer.ffn, t, sub);
        p.label("router");
        // The FFN's input for the host's experts (none when the device runs them all).
        if !self.device_pass.get() {
            p.copy(D * t, 1, &s.x, 0, 0, self.h.xh.buffer(), 0, 0);
            p.indep();
        }
        p.mvt(&layer.router, &s.x, 0, D, &s.rl, 0, EXPERTS, t);
        p.indep();
        p.label("shared");
        if t == 1 {
            // Gate and up side by side; the down product takes their SwiGLU.
            p.mv(&layer.sh_gate, 0, &s.x, 0, &s.sg, 0, false);
            p.indep();
            p.mv(&layer.sh_up, 0, &s.x, 0, &s.sg, FF, false);
        } else {
            p.mvt(&layer.sh_gate, &s.x, 0, D, &s.sg, 0, FF, t);
            p.indep();
            p.mvt(&layer.sh_up, &s.x, 0, D, &s.su, 0, FF, t);
        }
        p.indep();
        p.mvt(&layer.sh_inp, &s.x, 0, D, c.scal, 0, 1, t);
        p.label("router");
        p.router(&s.rl, self.h.route.buffer(), EXPERTS, TOP_K, true, t, RS, seq);
        if t > 1 {
            p.word(self.h.route.buffer(), t * RS, seq);
        }
        p.indep();
        p.label("shared");
        if t == 1 {
            p.mv_ex(&layer.sh_down, &s.sg, 0, c.shared, 0, 0, 0.0, true);
        } else {
            p.ew(1, FF * t, &s.sg, 0, &s.su, 0, &s.sa, 0, 0.0);
            p.mvt(&layer.sh_down, &s.sa, 0, FF, c.shared, 0, D, t);
        }
        if self.device_pass.get() {
            // A long batch: every expert on the device, the host's read across the bus.
            p.label("experts");
            let b = &self.banks[l];
            p.group(self.h.route.buffer(), &s.lists, self.usage[l].buffer(), t, TOP_K, EXPERTS, RS, LP);
            if let Some(pf) = self.pre.as_ref().filter(|_| !b.arena.is_empty()) {
                // The block's host experts are in slot l % 2 (the copy engine's, waited for).
                let n = pf.host[l].len();
                for mode in 0..2u32 {
                    let (x, xs, y) = if mode == 0 { (&s.x, D, &s.gpos) } else { (&s.gpos, 0, &s.ppos) };
                    if let Some(w) = &b.w {
                        p.label("experts dev");
                        p.qmec(b, mode, w, &b.resident_buf, 0, b.capacity, false, x, xs, y, &s.lists, t, EXPERTS, 0);
                        if n > 0 {
                            p.indep();
                        }
                    }
                    if n > 0 {
                        p.label("experts host");
                        p.qmec(b, mode, &pf.ext, pf.order[l].buffer(), 0, n, false, x, xs, y, &s.lists, t, EXPERTS, (l % 2) * pf.slot_words);
                    }
                }
            } else if let Some(stage) = self.stage.as_ref().filter(|_| !b.arena.is_empty() && b.arena.len() <= 2) {
                // The used host experts copied to a ring of device slots (one sequential read
                // across the bus each), group by group; a group's copy overlaps the compute
                // of the two before it.
                p.hostlist(b, &s.lists, &s.hl, EXPERTS);
                // Work items: the device's experts in DEV_PIECES pieces, then the host's in
                // groups of STAGE_GROUP. Segment j (a barrier after each) runs the down of
                // item j - 1, the gate|up of item j, and the copies due then: host group h
                // goes to ring slot h % STAGE_RING as early as the slot is free (the down of
                // group h - STAGE_RING done) and before its gate|up.
                let hosts = (EXPERTS - b.capacity).div_ceil(STAGE_GROUP);
                let devs = if b.w.is_some() && b.capacity > 0 { DEV_PIECES.min(b.capacity) } else { 0 };
                let items = devs + hosts;
                let slot = |h: usize| (h % STAGE_RING) * STAGE_GROUP * b.rec_words;
                // Segment of host group h's copy (-1: before the first).
                let due = |h: usize| -> isize {
                    if h < STAGE_RING {
                        h as isize - (devs == 0) as isize
                    } else {
                        (devs + h + 2 - STAGE_RING) as isize
                    }
                };
                #[derive(Clone, Copy)]
                enum W {
                    Q(u32, usize),
                    S(usize),
                }
                let mut segs: Vec<Vec<W>> = vec![Vec::new(); items + 2];
                for j in 0..=items {
                    if j >= 1 {
                        segs[j + 1].push(W::Q(1, j - 1));
                    }
                    if j < items {
                        segs[j + 1].push(W::Q(0, j));
                    }
                }
                for h in 0..hosts {
                    let d = due(h).clamp(-1, (devs + h) as isize - 1);
                    segs[(d + 1) as usize].push(W::S(h));
                }
                let (gx, gy) = ((&s.x, D, &s.gpos), (&s.gpos, 0usize, &s.ppos));
                let piece = b.capacity.div_ceil(devs.max(1));
                for seg in &segs {
                    for (k, w) in seg.iter().enumerate() {
                        match *w {
                            W::S(h) => {
                                p.label("experts stage");
                                p.stage(b, &s.hl, h * STAGE_GROUP, STAGE_GROUP, stage, slot(h), EXPERTS);
                            }
                            W::Q(mode, i) => {
                                let (x, xs, y) = if mode == 0 { gx } else { gy };
                                if i < devs {
                                    let off = i * piece;
                                    let n = piece.min(b.capacity - off);
                                    p.label("experts dev");
                                    p.qmec(b, mode, b.w.as_ref().unwrap(), &b.resident_buf, off, n, false, x, xs, y, &s.lists, t, EXPERTS, off * b.rec_words);
                                } else {
                                    let h = i - devs;
                                    p.label("experts host");
                                    p.qmec(b, mode, stage, &s.hl, h * STAGE_GROUP, STAGE_GROUP, false, x, xs, y, &s.lists, t, EXPERTS, slot(h));
                                }
                            }
                        }
                        if k + 1 < seg.len() {
                            p.indep();
                        }
                    }
                }
            } else {
                for mode in 0..2u32 {
                    let (x, xs, y) = if mode == 0 { (&s.x, D, &s.gpos) } else { (&s.gpos, 0, &s.ppos) };
                    p.label("experts dev");
                    if let Some(w) = &b.w {
                        p.qmec(b, mode, w, &b.resident_buf, 0, b.capacity, false, x, xs, y, &s.lists, t, EXPERTS, 0);
                        p.indep();
                    }
                    p.label("experts host");
                    for (c, chunk) in b.arena.iter().enumerate() {
                        let n = b.per_chunk.min(EXPERTS - c * b.per_chunk);
                        p.qmec(b, mode, chunk.buffer(), &b.ids, c * b.per_chunk, n, true, x, xs, y, &s.lists, t, EXPERTS, 0);
                        if c + 1 < b.arena.len() {
                            p.indep();
                        }
                    }
                }
            }
            p.ecomb(&s.ppos, c.eg, self.h.route.buffer(), &s.lists, D, TOP_K, t, RS, EXPERTS, LP);
        } else if t <= MAX_VERIFY && !self.force_batch {
            // The device's experts read the router's choice themselves (a barrier first).
            p.label("experts");
            p.moe_tokens(&self.banks[l], &s.x, 0, D, self.h.route.buffer(), 0, RS, &s.gu, &s.act, c.eg, 0, D, TOP_K, t, if std::env::var("KUNO_LLM_MOE_SERIAL").is_ok() { None } else { Some(&s.part) });
        }
        Ok(p)
    }

    /// A batch's device experts of block `l` (after the host's lists).
    /// A hybrid batch's experts of block `l`: the device's (`streamed` false) or the streamed
    /// ones and the sum (after the copy).
    fn record_hybrid(&self, l: usize, t: usize, streamed: bool) -> Pass<'_> {
        let dm = self.dm;
        let (D, EXPERTS, TOP_K, RS, LP) = (dm.d, dm.experts, dm.top_k, dm.rs(), dm.lp());
        let s = &self.s;
        let mut p = Pass::new(&self.o);
        let (Some(hy), Some(pf)) = (self.hy.as_ref(), self.pre.as_ref()) else { return p };
        let b = &self.banks[l];
        let c = self.carried(0);
        if !streamed {
            // The routes grouped, the device's residents and extras (the region's extras
            // compute stale rows: the sum leaves their choices to the CPU).
            p.label("experts");
            p.group(self.h.route.buffer(), &s.lists, self.usage[l].buffer(), t, TOP_K, EXPERTS, RS, LP);
            for mode in 0..2u32 {
                let (x, xs, y) = if mode == 0 { (&s.x, D, &s.gpos) } else { (&s.gpos, 0, &s.ppos) };
                if let Some(w) = &b.w {
                    p.qmec(b, mode, w, &b.resident_buf, 0, b.capacity, false, x, xs, y, &s.lists, t, EXPERTS, 0);
                    if b.extra > 0 {
                        p.indep();
                    }
                }
                if b.extra > 0 {
                    p.qmec(b, mode, &pf.ext, &b.resident_buf, b.capacity, b.extra, false, x, xs, y, &s.lists, t, EXPERTS, b.xoff);
                }
            }
            return p;
        }
        p.label("experts streamed");
        for mode in 0..2u32 {
            let (x, xs, y) = if mode == 0 { (&s.x, D, &s.gpos) } else { (&s.gpos, 0, &s.ppos) };
            p.qmec(b, mode, &pf.ext, hy.order.buffer(), 0, hy.cap, false, x, xs, y, &s.lists, t, EXPERTS, (l % 2) * hy.half_words);
        }
        p.ecomb_masked(&s.ppos, c.eg, self.h.route.buffer(), &s.lists, hy.mask.buffer(), D, TOP_K, t, RS, EXPERTS, LP);
        p
    }

    fn record_experts(&self, l: usize, t: usize, hybrid: bool) -> Pass<'_> {

        let dm = self.dm;

        let (D, TOP_K, RS, ENT_OFF, WEIGHT_OFF) = (dm.d, dm.top_k, dm.rs(), dm.ent_off(), dm.weight_off());
        let _ = hybrid;
        let s = &self.s;
        let mut p = Pass::new(&self.o);
        p.label("experts");

        p.moe_batch(
            &self.banks[l],
            &s.x,
            D,
            self.h.ent.buffer(),
            t * TOP_K,
            [ENT_OFF, WEIGHT_OFF],
            &s.gu,
            &s.act,
            &s.part,
            self.h.route.buffer(),
            RS,
            &s.eg,
            TOP_K,
            t,
        );
        p
    }

    /// Back to an empty sequence: every recurrent state, convolution history and the PLE
    /// token history cleared (the attention caches are overwritten as positions are run).
    pub fn reset(&mut self) -> Result<()> {
        let mut p = Pass::new(&self.o);
        let mut bufs: Vec<&Buffer> = vec![&self.ple.hist];
        for layer in &self.layers {
            if let Mixer::Gdn { hist, state, .. } = &layer.mixer {
                bufs.push(hist);
                bufs.push(state);
            }
        }
        for b in bufs {
            let n = (b.bytes() / 4) as usize;
            p.ew(9, n, b, 0, b, 0, b, 0, 0.0);
            p.indep();
        }
        p.run(&self.gpu)?;
        drop(p);
        self.ple.history.reset();
        self.pos = 0;
        self.history.clear();
        self.written.iter_mut().for_each(|w| *w = u32::MAX);
        self.mtp_pos = 0;
        self.mtp_row = 0;
        Ok(())
    }

    /// After a `forward_snap` of `t` tokens, keeps only its first `keep` (1..=t): the recurrent
    /// states return to those after token `keep - 1`; the attention caches need nothing (later
    /// positions are overwritten).
    pub fn rollback(&mut self, t: usize, keep: usize) -> Result<()> {
        let dm = self.dm;
        let (D, GV) = (dm.d, dm.gv);
        if keep == 0 || keep > t || t > MAX_VERIFY || t > self.pos {
            return Err("native_rollback_invalid");
        }
        if keep < t {
            let k = keep - 1;
            let mut p = Pass::new(&self.o);
            for (layer, sn) in self.layers.iter().zip(&self.snaps) {
                if let Mixer::Gdn { hist, state, .. } = &layer.mixer {
                    let n = GV * GD * GD;
                    p.copyw(n, &sn.state, k * n, state, 0);
                    p.indep();
                    let h = (2 * GK * GD + GV * GD) * (CONV - 1);
                    p.copyw(h, &sn.conv, k * h, hist, 0);
                    p.indep();
                }
            }
            let h = HC * D * (CONV - 1) * PLE_DILATION;
            p.copyw(h, &self.ple_snap, k * h, &self.ple.hist, 0);
            p.run(&self.gpu)?;
        }
        self.pos -= t - keep;
        self.history.truncate(self.pos);
        // The PLE token history: replayed from the kept tokens.
        self.ple.history.reset();
        let n = self.ple.hash.history_len();
        for &tok in &self.history[self.history.len().saturating_sub(n)..] {
            self.ple.hash.rows_and_advance(tok as i32, &mut self.ple.history).map_err(|_| "ple_failed")?;
        }
        Ok(())
    }

    /// The streams after the last forward's last block (checks).
    pub fn residual(&self, tokens: usize) -> Result<Vec<f32>> {
        let dm = self.dm;
        let D = dm.d;
        let rb = self.gpu.readback((tokens * HC * D * 4) as u64)?;
        let mut out = vec![0f32; tokens * HC * D];
        self.gpu.read_floats(&self.s.res, 0, &rb, &mut out)?;
        Ok(out)
    }

    /// Whether a batch of `t` runs every expert on the device (cooperative matrices).
    fn gpu_experts(&self, t: usize) -> bool {
        t > MAX_VERIFY
            && self.o.qmec.is_some()
            && !self.force_batch
            && std::env::var("KUNO_LLM_CPU_PREFILL").is_err()
            // Copying every host expert costs about the same for any batch: short ones run
            // their host experts on the CPU instead (in place, from the arenas).
            && (self.pre.is_none() || t >= PREFETCH_MIN)
            // Hybrid batches (the busiest host experts streamed, the rest on the CPU) up to
            // hybrid_max tokens.
            && t > self.hybrid_max()
    }

    /// The longest batch run hybrid (0 without).
    fn hybrid_max(&self) -> usize {
        if self.hy.is_none() {
            return 0;
        }
        std::env::var("KUNO_LLM_HYBRID_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_BATCH).min(MAX_BATCH)
    }

    fn next_seq(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1).max(1);
        self.seq
    }

    /// Runs one token at the next position; its candidates are then in `candidates()`.
    pub fn step(&mut self, token: u32) -> Result<()> {
        self.forward(&[token], false)
    }

    /// `forward` keeping, with `snap`, the recurrent states after each token but the last
    /// (`rollback` returns to one of them).
    pub fn forward(&mut self, tokens: &[u32], all: bool) -> Result<()> {
        self.forward_snap(tokens, all, false)
    }

    /// Runs `tokens` (at most MAX_BATCH) at the next positions; then `candidates()` holds the
    /// last token's (`all`: every token's, `candidates_at`).
    pub fn forward_snap(&mut self, tokens: &[u32], all: bool, snap: bool) -> Result<()> {
        let dm = self.dm;
        let (D, EXPERTS, TOP_K, PLE_DIM, RS) = (dm.d, dm.experts, dm.top_k, dm.ple_dim, dm.rs());
        let t0 = std::time::Instant::now();
        if snap && tokens.len() > MAX_VERIFY {
            return Err("native_batch_too_large");
        }
        self.history.extend_from_slice(tokens);
        for (i, &tok) in tokens.iter().enumerate() {
            if let Some(w) = self.written.get_mut(self.pos + i) {
                *w = tok;
            }
        }
        let t = tokens.len();
        self.device_pass.set(self.gpu_experts(t));
        if t == 0 || t > if self.gpu_experts(t) { self.max_pass() } else { CPU_BATCH.max(self.hybrid_max()) } || self.pos + t > self.max_positions || tokens.iter().any(|&x| x as usize >= self.vocab) {
            return Err("native_context_exceeded");
        }
        // Sub-batches of at most MAX_BATCH, as equal as may be: (start, length); sub-batch k's
        // inputs at row k * MAX_BATCH of the host buffers.
        let nsub = t.div_ceil(MAX_BATCH);
        let subs: Vec<(usize, usize)> = (0..nsub)
            .map(|k| {
                let start = k * t / nsub;
                (start, (k + 1) * t / nsub - start)
            })
            .collect();
        // The embeddings, four times each, and the PLE rows: the rows' ids in order (the
        // history advances), then every row read and decoded in parallel.
        let ids: Vec<Vec<u32>> = tokens
            .iter()
            .map(|&token| {
                self.ple.hash.rows_and_advance(token as i32, &mut self.ple.history).map(|r| r.iter().map(|&v| v as u32).collect()).map_err(|_| "ple_failed")
            })
            .collect::<Result<_>>()?;
        let mut emb = vec![0f32; t * HC * D];
        let mut pe = vec![0f32; t * D];
        {
            use rayon::prelude::*;
            let g = self.g;
            // Rows of the embedding and of the PLE table (larger than memory): positional
            // reads in parallel (the file's own read path takes a lock per read).
            let reader = &self.rows;
            let ev = g.file.tensor("token_embd.weight").ok_or("model_tensor_missing")?;
            let pv = g.file.tensor("per_layer_token_embd.weight").ok_or("model_tensor_missing")?;
            let (eb, pb) = (ev.info().row_bytes() as usize, pv.info().row_bytes() as usize);
            let (ek, pk) = (ev.info().dtype(), pv.info().dtype());
            emb.par_chunks_mut(HC * D).zip(pe.par_chunks_mut(D)).zip(tokens.par_iter().zip(&ids)).try_for_each_init(Vec::new, |buf: &mut Vec<u8>, ((e4, p), (&token, rows))| -> Result<()> {
                let fail = |_| "model_read_failed";
                buf.resize(eb, 0);
                reader.read_range(ev, (token as usize * eb) as u64, buf).map_err(fail)?;
                ek.decode(buf, &mut e4[..D]).map_err(|_| "model_decode_failed")?;
                let (first, rest) = e4.split_at_mut(D);
                for c in rest.chunks_exact_mut(D) {
                    c.copy_from_slice(first);
                }
                buf.resize(pb, 0);
                for (r, out) in rows.iter().zip(p.chunks_exact_mut(PLE_DIM)) {
                    reader.read_range(pv, (*r as usize * pb) as u64, buf).map_err(fail)?;
                    pk.decode(buf, out).map_err(|_| "model_decode_failed")?;
                }
                Ok(())
            })?;
        }
        // Image rows in place of their tokens' embeddings (every stream), and the cells'
        // rotary positions (M-RoPE) where an image changes them.
        let pos0 = self.pos;
        for (start, nx, _ny, rows) in &self.images {
            let cells = rows.len() / D;
            for j in 0..cells {
                let c = start + j;
                if c >= pos0 && c < pos0 + t {
                    let e4 = &mut emb[(c - pos0) * HC * D..][..HC * D];
                    for k in 0..HC {
                        e4[k * D..][..D].copy_from_slice(&rows[j * D..][..D]);
                    }
                }
            }
            let _ = nx;
        }
        self.place_rotary(pos0, t)?;
        for &(st, n) in &subs {
            let k = subs.iter().position(|x| x.0 == st).unwrap_or(0);
            self.gpu.write_mapped(&self.h.emb, (k * MAX_BATCH * HC * D * 4) as u64, &emb[st * HC * D..(st + n) * HC * D])?;
            self.gpu.write_mapped(&self.h.ple, (k * MAX_BATCH * D * 4) as u64, &pe[st * D..(st + n) * D])?;
        }
        let pos = self.pos;
        let blocks = self.layers.len();
        let seqs: Vec<u32> = (0..blocks).map(|_| self.next_seq()).collect();
        if all && t > MAX_LOGITS {
            return Err("native_batch_too_large");
        }
        let last = subs[nsub - 1].1;
        let logits_rows: Vec<usize> = if all { (0..t).collect() } else { vec![last - 1] };
        let mut chosen = Vec::with_capacity(blocks);
        if !self.pending.is_empty() && Pass::profiling() {
            let mut p = Pass::new(&self.o);
            self.record_trades(&mut p);
            p.run(&self.gpu)?;
            drop(p);
            self.pending.clear();
        }
        if self.gpu_experts(t) {
            return self.forward_device(pos, t, &subs, &seqs, &logits_rows, snap, t0);
        }
        if Pass::profiling() {
            for l in 0..=blocks {
                let c = std::time::Instant::now();
                self.record(l, pos, t, seqs.get(l).copied().unwrap_or(0), &logits_rows, snap, 0)?.run(&self.gpu)?;
                let c2 = std::time::Instant::now();
                if l < blocks {
                    if t <= MAX_VERIFY && !self.force_batch && t > 1 {
                        let routes = self.routes(t)?;
                        let bank = &self.banks[l];
                        let mut all = Vec::new();
                        let mut host = Vec::new();
                        for (i, r) in routes.iter().enumerate() {
                            for &(e, w) in r {
                                all.push(e);
                                if bank.slot[e] == u32::MAX {
                                    host.push((i, e, w));
                                }
                            }
                        }
                        self.host_batch(l, &host, t)?;
                        chosen.push(all);
                    } else if t == 1 && !self.force_batch {
                        chosen.push(self.host_experts(l)?);
                    } else {
                        let routes = self.routes(t)?;
                        let (all, host) = self.batch_lists(l, &routes)?;
                        self.record_experts(l, t, false).run(&self.gpu)?;
                        self.host_batch(l, &host, t)?;
                        chosen.push(all);
                    }
                }
                self.timing[0] += (c2 - c).as_secs_f64();
                self.timing[1] += c2.elapsed().as_secs_f64();
                if self.trace.is_some() {
                    let r = self.residual(t)?;
                    let x = {
                        let rb = self.gpu.readback((t * D * 4) as u64)?;
                        let mut v = vec![0f32; t * D];
                        self.gpu.read_floats(&self.s.x, 0, &rb, &mut v)?;
                        v
                    };
                    let tr = self.trace.as_mut().unwrap();
                    tr.push(r);
                    tr.push(x);
                }
            }
            self.pos += t;
            return self.adapt(chosen);
        }
        // Every pass is queued at once. With one token, pass l waits for the host's release
        // l (its experts of block l - 1); with more, block l's head waits for release 2l (the
        // host's experts of block l - 1) and its device experts for 2l + 1 (the lists).
        let single = t <= MAX_VERIFY && !self.force_batch;
        let per = if single { 1 } else { 2 };
        if self.gpu_experts(t) {
            return self.forward_device(pos, t, &subs, &seqs, &logits_rows, snap, t0);
        }
        let base = self.released;
        let t1 = std::time::Instant::now();
        let hybrid = !single && self.hy.is_some();
        let hbase = self.hy.as_ref().map_or(0, |h| h.base);
        // Per block the extras in the hybrid region (host experts for this batch).
        let clob: Vec<Vec<bool>> = match self.hy.as_ref().filter(|_| hybrid) {
            Some(hy) => self
                .banks
                .iter()
                .map(|b| {
                    let mut c = vec![false; EXPERTS];
                    for i in 0..b.extra {
                        if b.xoff + i * b.rec_words < 2 * hy.half_words {
                            c[b.resident[b.capacity + i]] = true;
                        }
                    }
                    c
                })
                .collect(),
            None => Vec::new(),
        };
        let mut passes: Vec<(Pass, u64, Option<u64>)> = Vec::with_capacity(per * blocks + 2);
        let first = usize::from(!self.pending.is_empty());
        if first == 1 {
            let mut p = Pass::new(&self.o);
            self.record_trades(&mut p);
            passes.push((p, base, None));
        }
        // (Hybrid: the device's experts, then the streamed ones after their copy.)
        let mut heads = Vec::with_capacity(blocks + 1);
        for l in 0..=blocks {
            heads.push(passes.len());
            passes.push((self.record(l, pos, t, seqs.get(l).copied().unwrap_or(0), &logits_rows, snap, 0)?, base + (per * l) as u64, None));
            if !single && l < blocks {
                if hybrid {
                    // (The device's experts group the routes themselves: no host step first.)
                    passes.push((self.record_hybrid(l, t, false), base, None));
                    passes.push((self.record_hybrid(l, t, true), base, Some(hbase + l as u64 + 1)));
                } else {
                    passes.push((self.record_experts(l, t, false), base + (per * l + 1) as u64, None));
                }
            }
        }
        if std::env::var("KUNO_LLM_ONE_SUBMIT").is_ok() {
            // (Timing experiment: the whole token as one submission, host experts skipped.)
            let mut all = Pass::new(&self.o);
            for (p, _, _) in passes.drain(..) {
                all.ops.extend(p.ops);
            }
            let c = std::time::Instant::now();
            // SAFETY: waited for right away.
            unsafe { all.submit(&self.gpu, &[]) }?.wait()?;
            drop(all);
            self.split[0] += c.elapsed().as_secs_f64();
            self.pos += t;
            return Ok(());
        }
        let t2 = std::time::Instant::now();
        let mut pending = Vec::with_capacity(passes.len());
        let mut result = Ok(());
        let mut next = 0;
        let submit = |next: &mut usize, pending: &mut Vec<_>| -> Result<()> {
            let (p, at, h) = &passes[*next];
            let no_host = std::env::var("KUNO_LLM_NO_HOST").is_ok();
            let at = if no_host { &base } else { at };
            let mut waits = Vec::with_capacity(2);
            if *at != base {
                waits.push((&self.timeline, *at));
            }
            if let (Some(v), Some(hy)) = (h, self.hy.as_ref()) {
                waits.push((&hy.copied, *v));
            }
            // SAFETY: the buffers are the engine's; every pass is waited for below, after
            // the timelines are released to their ends (also on failure).
            let x = unsafe { p.submit(&self.gpu, &waits) }?;
            pending.push(x);
            *next += 1;
            Ok(())
        };
        let t3 = std::time::Instant::now();
        let prep = [(t1 - t0).as_secs_f64(), (t2 - t1).as_secs_f64(), 0.0];
        let mut waits = 0.0;
        let no_host = std::env::var("KUNO_LLM_NO_HOST").is_ok();
        let mut copies: Vec<kuno_image::engine::gpu::Copying> = Vec::new();
        let mut streamed = false;
        for (l, seq) in seqs.iter().enumerate() {
            if no_host {
                break;
            }
            let w = std::time::Instant::now();
            let started = std::time::Instant::now();
            let mut word = [0f32; 1];
            let ready = loop {
                if next <= heads[l] {
                    if let Err(e) = submit(&mut next, &mut pending) {
                        break Err(e);
                    }
                    continue;
                }
                if let Err(e) = self.gpu.read_mapped(&self.h.route, (t * RS * 4) as u64, &mut word) {
                    break Err(e);
                }
                if word[0].to_bits() == *seq {
                    break Ok(());
                }
                if next < passes.len() {
                    if let Err(e) = submit(&mut next, &mut pending) {
                        break Err(e);
                    }
                    continue;
                }
                if started.elapsed().as_secs() >= 30 {
                    break Err("gpu_failed");
                }
                std::hint::spin_loop();
            };
            waits += w.elapsed().as_secs_f64();
            let r = ready.and_then(|()| {
                if single && t == 1 {
                    let c = self.host_experts(l)?;
                    self.timeline.signal(base + (l + 1) as u64)?;
                    Ok(c)
                } else if single {
                    // A few tokens: the host's experts for all of them at once.
                    let routes = self.routes(t)?;
                    let bank = &self.banks[l];
                    let mut all = Vec::with_capacity(t * TOP_K);
                    let mut host = Vec::new();
                    for (i, r) in routes.iter().enumerate() {
                        for &(e, w) in r {
                            all.push(e);
                            if bank.slot[e] == u32::MAX {
                                host.push((i, e, w));
                            }
                        }
                    }
                    self.host_count.fetch_add(host.len(), std::sync::atomic::Ordering::Relaxed);
                    self.host_batch(l, &host, t)?;
                    self.timeline.signal(base + (l + 1) as u64)?;
                    Ok(all)
                } else if hybrid {
                    let routes = self.routes(t)?;
                    let (all, host, copy) = self.hybrid_lists(l, &routes, &clob[l], hbase + l as u64 + 1)?;
                    streamed |= copy.is_some();
                    copies.extend(copy);
                    self.timeline.signal(base + (2 * l + 1) as u64)?;
                    let h0 = std::time::Instant::now();
                    self.host_batch(l, &host, t)?;
                    if std::env::var_os("KUNO_LLM_HYBRID_STATS").is_some() {
                        eprintln!("  host {l}: {} choices in {:.1} ms (waited {:.1} ms for the route)", host.len(), h0.elapsed().as_secs_f64() * 1e3, w.elapsed().as_secs_f64() * 1e3 - h0.elapsed().as_secs_f64() * 1e3);
                    }
                    self.timeline.signal(base + (2 * l + 2) as u64)?;
                    Ok(all)
                } else {
                    let routes = self.routes(t)?;
                    let (all, host) = self.batch_lists(l, &routes)?;
                    self.timeline.signal(base + (2 * l + 1) as u64)?;
                    self.host_batch(l, &host, t)?;
                    self.timeline.signal(base + (2 * l + 2) as u64)?;
                    Ok(all)
                }
            });
            match r {
                Ok(c) => chosen.push(c),
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
        }
        while result.is_ok() && next < passes.len() {
            if let Err(e) = submit(&mut next, &mut pending) {
                result = Err(e);
            }
        }
        if no_host {
            let submitted = t3.elapsed().as_secs_f64();
            for x in pending.drain(..) {
                x.wait()?;
            }
            waits = t3.elapsed().as_secs_f64();
            eprint!("[submit {:.1} ms of {:.1}] ", submitted * 1e3, waits * 1e3);
        }
        let host_time = t3.elapsed().as_secs_f64();
        let end = base + (per * blocks) as u64;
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
        // The region's extras back (the streaming overwrote them).
        if streamed && hrelease.is_ok() && waited.is_ok() {
            waited = self.restore_region(&clob);
        }
        hrelease?;
        self.pending.clear();
        self.released = end;
        self.timing[1] += host_time;
        self.split[0] += waits;
        for (a, b) in self.prep.iter_mut().zip(prep) {
            *a += b;
        }
        self.split[1] += host_time - waits;
        release?;
        waited?;
        result?;
        self.pos += t;
        self.adapt(chosen)
    }

    /// A batch entirely on the device: every pass queued at once, no host step between.
    fn forward_device(&mut self, pos: usize, t: usize, subs: &[(usize, usize)], seqs: &[u32], logits_rows: &[usize], snap: bool, t0: std::time::Instant) -> Result<()> {
        let dm = self.dm;
        let EXPERTS = dm.experts;
        let blocks = self.layers.len();
        // Every block's host experts now (after the trades planned so far).
        if let Some(pf) = self.pre.as_mut() {
            for (l, b) in self.banks.iter().enumerate() {
                // Host experts and extras (overwritten by the streaming).
                pf.host[l] = (0..EXPERTS as u32).filter(|&e| b.slot[e as usize] == u32::MAX || b.slot[e as usize] as usize >= b.capacity).collect();
                let mut words = pf.host[l].clone();
                words.resize(EXPERTS, u32::MAX);
                let f: Vec<f32> = words.iter().map(|w| f32::from_bits(*w)).collect();
                self.gpu.write_mapped(&pf.order[l], 0, &f)?;
            }
        }
        let mut passes = Vec::with_capacity(blocks + 2);
        if !self.pending.is_empty() {
            let mut p = Pass::new(&self.o);
            self.record_trades(&mut p);
            passes.push(p);
        }
        // Block-major: each block over every sub-batch (its experts copied once), then the
        // output of the last. Per pass: (block, first of the block, last of the block).
        let mut tags: Vec<Option<(usize, bool, bool)>> = vec![None; passes.len()];
        let nsub = subs.len();
        for l in 0..blocks {
            for (k, &(st, n)) in subs.iter().enumerate() {
                passes.push(self.record(l, pos + st, n, seqs.get(l).copied().unwrap_or(0), logits_rows, snap, k)?);
                tags.push(Some((l, k == 0, k + 1 == nsub)));
            }
        }
        let (st, n) = subs[nsub - 1];
        passes.push(self.record(blocks, pos + st, n, 0, logits_rows, snap, nsub - 1)?);
        tags.push(None);
        let c = std::time::Instant::now();
        let mut pending = Vec::with_capacity(passes.len());
        let mut copies = Vec::new();
        let mut result = Ok(());
        let pre = self.pre.as_ref().filter(|_| self.gpu_experts(t));
        // Block l's copy: runs of consecutive host experts within an arena chunk.
        let copy = |pf: &Prefetch, l: usize, waits: &[(&Timeline, u64)]| -> Result<kuno_image::engine::gpu::Copying> {
            let b = &self.banks[l];
            let rec = (b.rec_words * 4) as u64;
            let mut runs: Vec<Vec<(u64, u64, u64)>> = vec![Vec::new(); b.arena.len()];
            // Runs of consecutive host slots within an arena chunk.
            let host = &pf.host[l];
            let hs = |k: usize| b.hslot[host[k] as usize] as usize;
            let mut k = 0;
            while k < host.len() {
                let h = hs(k);
                let c = h / b.per_chunk;
                let mut n = 1;
                while k + n < host.len() && hs(k + n) == h + n && (h + n) / b.per_chunk == c {
                    n += 1;
                }
                runs[c].push((((h % b.per_chunk) as u64) * rec, ((l % 2) * pf.slot_words * 4) as u64 + k as u64 * rec, n as u64 * rec));
                k += n;
            }
            let list: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> =
                b.arena.iter().zip(&runs).map(|(a, r)| (a.buffer(), &*pf.ext, r.as_slice())).collect();
            let done = pf.base + l as u64 + 1;
            // SAFETY: the arenas and slots are the engine's and outlive the copy (waited for
            // below); the slot's earlier reader is waited for on the device.
            unsafe { self.gpu.copy_regions_begin(&list, waits, &[(&pf.copied, done)]) }
        };
        for (i, p) in passes.iter().enumerate() {
            let tag = tags[i];
            if Pass::profiling() {
                if let (Some(pf), Some((l, true, _))) = (pre, tag) {
                    if let Err(e) = copy(pf, l, &[]).and_then(|x| x.wait()) {
                        result = Err(e);
                        break;
                    }
                }
                if let Err(e) = p.run(&self.gpu) {
                    result = Err(e);
                    break;
                }
                continue;
            }
            let submitted = match (pre, tag) {
                (Some(pf), Some((l, first, last))) => {
                    // Copies run two blocks ahead of the passes.
                    let mut ok = Ok(());
                    let ahead = if !first { 0..0 } else if l == 0 { 0..2.min(blocks) } else { (l + 1).min(blocks)..(l + 2).min(blocks) };
                    for k in ahead {
                        let waits: Vec<(&Timeline, u64)> = if k >= 2 { vec![(&pf.computed, pf.base + k as u64 - 1)] } else { vec![] };
                        match copy(pf, k, &waits) {
                            Ok(x) => copies.push(x),
                            Err(e) => ok = Err(e),
                        }
                    }
                    ok.and_then(|_| {
                        let n = pf.base + l as u64 + 1;
                        let waits = [(&pf.copied, n)];
                        let signals = [(&pf.computed, n)];
                        // SAFETY: the buffers are the engine's; every pass is waited for below.
                        unsafe { p.submit_signal(&self.gpu, if first { &waits[..] } else { &[] }, if last { &signals[..] } else { &[] }) }
                    })
                }
                // SAFETY: as above.
                _ => unsafe { p.submit(&self.gpu, &[]) },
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
        let prefetched = pre.is_some();
        // The extras back (the streaming overwrote them).
        if let Some(pf) = pre.filter(|_| result.is_ok()) {
            // Per (block, arena chunk): the extras' records back to their places.
            let mut lists: std::collections::BTreeMap<(usize, usize), Vec<(u64, u64, u64)>> = Default::default();
            for (l, b) in self.banks.iter().enumerate() {
                let rec = (b.rec_words * 4) as u64;
                for i in 0..b.extra {
                    let e = b.resident[b.capacity + i];
                    let Some((c, at)) = b.host_at(e) else { continue };
                    let r = ((at * 4) as u64, ((b.xoff + i * b.rec_words) * 4) as u64, rec);
                    lists.entry((l, c)).or_default().push(r);
                }
            }
            let copies: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> =
                lists.iter().map(|(&(l, c), r)| (self.banks[l].arena[c].buffer(), &*pf.ext, r.as_slice())).collect();
            // (On the compute queue: the next passes must see them; `restore_region`.)
            if let Err(e) = self.gpu.copy_regions(&copies) {
                result = Err(e);
            }
        }
        drop(passes);
        if prefetched && let Some(pf) = self.pre.as_mut() {
            pf.base += blocks as u64;
            // Profiled runs signal nothing: the timelines are brought to the new base.
            if Pass::profiling() {
                let _ = pf.copied.signal(pf.base);
                let _ = pf.computed.signal(pf.base);
            }
        }
        self.pending.clear();
        self.split[0] += c.elapsed().as_secs_f64();
        self.prep[0] += (c - t0).as_secs_f64();
        result?;
        self.pos += t;
        // Placement learns from the batch's counts.
        let bus = std::env::var_os("KUNO_LLM_BUS").is_some();
        let (mut hn, mut hb, mut hist) = (0usize, 0usize, [0usize; 8]);
        for (bank, u) in self.banks.iter_mut().zip(&self.usage) {
            let mut counts = vec![0f32; EXPERTS];
            self.gpu.read_mapped(u, 0, &mut counts)?;
            let counts: Vec<u32> = counts.iter().map(|v| v.to_bits()).collect();
            if bus {
                for (e, &c) in counts.iter().enumerate() {
                    if c > 0 && bank.slot[e] == u32::MAX {
                        hn += 1;
                        hb += bank.rec_words * 4;
                        hist[(32 - c.leading_zeros() as usize - 1).min(7)] += 1;
                    }
                }
            }
            bank.note_counts(&counts, subs[nsub - 1].1);
        }
        if bus {
            eprintln!("bus: {t} tokens, {hn} host experts, {:.2} GB; counts by power of two {hist:?}", hb as f64 / 1e9);
        }
        self.adapt_trades()
    }

    /// The host's experts of block `l` for a batch's picks (inputs in `xh`), into `eh`.
    fn host_batch(&self, l: usize, picks: &[(usize, usize, f32)], t: usize) -> Result<()> {
        let dm = self.dm;
        let D = dm.d;
        let t0 = std::time::Instant::now();
        let mut xs = vec![0f32; t * D];
        if !picks.is_empty() {
            self.gpu.read_mapped(&self.h.xh, 0, &mut xs)?;
        }
        let t1 = std::time::Instant::now();
        let out = self.banks[l].host_batch(picks, &xs, t);
        let t2 = std::time::Instant::now();
        let r = self.gpu.write_mapped(&self.h.eh, 0, &out);
        if std::env::var_os("KUNO_LLM_HYBRID_STATS").is_some() {
            eprintln!("    read {:.1} ms, compute {:.1} ms, write {:.1} ms", (t1 - t0).as_secs_f64() * 1e3, (t2 - t1).as_secs_f64() * 1e3, t2.elapsed().as_secs_f64() * 1e3);
        }
        r
    }

    /// The last forward's most probable tokens and their logits, the largest first (its
    /// last token's).
    pub fn candidates(&self) -> Result<Vec<(u32, f32)>> {
        self.candidates_at(0)
    }

    /// `candidates` of row `i` of the last forward's logits rows.
    pub fn candidates_at(&self, i: usize) -> Result<Vec<(u32, f32)>> {
        let mut raw = vec![0f32; 2 * TOP_CANDIDATES];
        self.gpu.read_mapped(&self.h.logits, (i * 2 * TOP_CANDIDATES * 4) as u64, &mut raw)?;
        Ok(raw.chunks_exact(2).map(|p| (p[1].to_bits(), p[0])).collect())
    }
}

/// The draft block (qwen4exp's MTP layer, Strata's Q2_0 sidecar): one attention block and MoE
/// over the main model's streams. Cell c reads the main model's final streams R(c) and token
/// T(c+1) at rotary position c, and proposes T(c+2); a chained draft reads the block's own
/// output streams. Its 1-D norms are stored as Gemma's (1 + w).
struct Mtp {
    fc_e: QMat,
    fc_h: QMat,
    enorm: Buffer,
    hnorm: Buffer,
    attn: Hc,
    ffn: Hc,
    head_hc: Hc,
    q: QMat,
    k: QMat,
    v: QMat,
    qn: Buffer,
    kn: Buffer,
    o: QMat,
    router: QMat,
    sh_gate: QMat,
    sh_up: QMat,
    sh_down: QMat,
    sh_inp: QMat,
    bank: Bank,
    /// The draft vocabulary's rows of the main head (None: every token, the main head
    /// itself), and their token ids.
    head: Option<QMat>,
    vocab: Vec<u32>,
    kc: Buffer,
    vc: Buffer,
    /// Scratch: the conditioning inputs (hidden rows, normed embedding and its projection),
    /// the block's own streams and the head's logits/candidates.
    hid: Buffer,
    hn: Buffer,
    emb: Mapped,
    e: Buffer,
    ev: Buffer,
    res: Buffer,
    route: Buffer,
    zero: Buffer,
    logits: Buffer,
    top: Mapped,
}

/// Drafts per verification.
pub const DRAFTS: usize = MAX_VERIFY - 1;
/// Candidates the draft head hands the host.
const DRAFT_TOP: usize = 8;

fn plus_one(mut v: Vec<f32>) -> Vec<f32> {
    v.iter_mut().for_each(|x| *x += 1.0);
    v
}

impl Mtp {
    fn load(gpu: &Gpu, m: &Gguf, main: &Gguf, vocab: Vec<u32>, max_positions: usize, dm: Dims) -> Result<Self> {
        let (D, RS) = (dm.d, dm.rs());
        if m.arch != "qwen4exp-mtp" {
            return Err("mtp_file_invalid");
        }
        let mat = |name: &str| -> Result<QMat> { QMat::upload(gpu, &m.matrix(name)?, 1) };
        let norm = |name: &str| -> Result<Buffer> { floats(gpu, &plus_one(m.vector(name)?)) };
        let hc = |base: &str, inject: bool| -> Result<Hc> {
            let down = format!("{base}.input_mix_weight_down.weight");
            let inj = format!("{base}.block_inject_weight.weight");
            let names: Vec<&str> = if inject { vec![&down, &inj] } else { vec![&down] };
            Ok(Hc {
                norm: norm(&format!("{base}.hc_norm.weight"))?,
                down: QMat::upload(gpu, &padded(m.concat(&names)?, dm.low()), 1)?,
                up: mat(&format!("{base}.input_mix_weight_up.weight"))?,
            })
        };
        // The draft vocabulary's rows of the main head (Q6_K rows gathered).
        let full = main.file.tensors()["output.weight"].row_count() as usize;
        let head = if vocab.len() == full && vocab.iter().enumerate().all(|(i, &id)| i == id as usize) {
            None
        } else {
            let out = main.matrix("output.weight")?;
            let mut rows = Vec::with_capacity(vocab.len() * out.row_bytes);
            for &id in &vocab {
                rows.extend_from_slice(&out.bytes[id as usize * out.row_bytes..][..out.row_bytes]);
            }
            Some(QMat::upload(gpu, &Matrix { dtype: out.dtype, rows: vocab.len(), cols: out.cols, row_bytes: out.row_bytes, bytes: rows }, 1)?)
        };
        let l = "mtp.layers.0";
        let mut bank = Bank::load_fused(gpu, m, &format!("{l}.mlp.experts.gate_up_proj"), &format!("{l}.mlp.experts.down_proj"))?;
        bank.used = dm.top_k;
        let t = MAX_BATCH;
        Ok(Self {
            fc_e: mat("mtp.fc_embedding.weight")?,
            fc_h: mat("mtp.fc_hidden.weight")?,
            enorm: norm("mtp.pre_fc_norm_embedding.weight")?,
            hnorm: norm("mtp.pre_fc_norm_hidden.weight")?,
            attn: hc(&format!("{l}.attn_hyper_connection"), true)?,
            ffn: hc(&format!("{l}.mlp_hyper_connection"), true)?,
            head_hc: hc("mtp.hyper_connection_mixer", false)?,
            q: mat(&format!("{l}.self_attn.q_proj.weight"))?,
            k: mat(&format!("{l}.self_attn.k_proj.weight"))?,
            v: mat(&format!("{l}.self_attn.v_proj.weight"))?,
            qn: norm(&format!("{l}.self_attn.q_norm.weight"))?,
            kn: norm(&format!("{l}.self_attn.k_norm.weight"))?,
            o: mat(&format!("{l}.self_attn.o_proj.weight"))?,
            router: mat(&format!("{l}.mlp.gate.weight"))?,
            sh_gate: mat(&format!("{l}.mlp.shared_expert.gate_proj.weight"))?,
            sh_up: mat(&format!("{l}.mlp.shared_expert.up_proj.weight"))?,
            sh_down: mat(&format!("{l}.mlp.shared_expert.down_proj.weight"))?,
            sh_inp: mat(&format!("{l}.mlp.shared_expert_gate.weight"))?,
            bank,
            head,
            vocab,
            kc: zeros(gpu, max_positions * KVH * HD)?,
            vc: zeros(gpu, max_positions * KVH * HD)?,
            hid: zeros(gpu, MAX_VERIFY * HC * D)?,
            hn: zeros(gpu, t.min(MAX_BATCH) * HC * D)?,
            emb: gpu.mapped((t * D * 4) as u64)?,
            e: zeros(gpu, t * D)?,
            ev: zeros(gpu, t * D)?,
            res: zeros(gpu, t * HC * D)?,
            route: zeros(gpu, t * RS + 4)?,
            zero: zeros(gpu, t * D)?,
            logits: zeros(gpu, vocab_len_padded(t))?,
            top: gpu.mapped((2 * DRAFT_TOP * 4) as u64)?,
        })
    }
}

fn vocab_len_padded(_t: usize) -> usize {
    // One row of draft logits (the vocabulary subset is at most the full vocabulary).
    248_320
}

impl<'g> Qwen4Exp<'g> {
    /// Records the draft block over `t` cells from `pos`: hidden rows in `mtp.hid` (or the
    /// main streams' rows from `row`, `from_main`), tokens' embeddings in `mtp.emb`. With
    /// `kv_only` only its attention cache is written; else the last cell's candidates go to
    /// `mtp.top` and its output streams to `mtp.hid` row 0.
    fn record_mtp(&self, t: usize, pos: usize, from_main: Option<usize>, kv_only: bool) -> Result<Pass<'_>> {
        let dm = self.dm;
        let (D, LR, EXPERTS, TOP_K, FF, QH, LOW, RS) = (dm.d, dm.lr, dm.experts, dm.top_k, dm.ff, dm.qh, dm.low(), dm.rs());
        let m = self.mtp.as_ref().ok_or("mtp_missing")?;
        let s = &self.s;
        let mut p = Pass::new(&self.o);
        p.label("mtp");
        let (hid, hid_off) = match from_main {
            Some(row) => (&s.res, row * HC * D),
            None => (&m.hid, 0),
        };
        // Conditioning: one RMS over all four streams of the hidden, one over the embedding.
        p.rmsnorm(hid, hid_off, HC * D, &m.hn, 0, HC * D, &m.hnorm, HC * D, t, 0, EPS, 1);
        p.indep();
        p.rmsnorm(m.emb.buffer(), 0, D, &m.e, 0, D, &m.enorm, D, t, 0, EPS, 1);
        p.mvt(&m.fc_h, &m.hn, 0, D, &m.res, 0, D, HC * t);
        p.indep();
        p.mvt(&m.fc_e, &m.e, 0, D, &m.ev, 0, D, t);
        p.ew(10, HC * D * t, &m.ev, 0, &m.ev, 0, &m.res, 0, f32::from_bits(D as u32));
        // Attention (dense over every cell so far).
        self.mtp_hc_read(&mut p, m, &m.attn, t);
        let kv = KVH * HD;
        p.mvt(&m.q, &s.x, 0, D, &s.a, 0, 2 * QH * HD, t);
        p.indep();
        p.mvt(&m.k, &s.x, 0, D, &s.c, 0, kv, t);
        p.indep();
        p.mvt(&m.v, &s.x, 0, D, &m.vc, pos * kv, kv, t);
        p.rmsnorm(&s.a, 0, 2 * HD, &s.b, 0, HD, &m.qn, HD, QH * t, 0, EPS, 1);
        p.indep();
        p.rmsnorm(&s.c, 0, HD, &m.kc, pos * kv, HD, &m.kn, HD, KVH * t, 0, EPS, 1);
        p.rope(&s.b, 0, QH * HD, &self.rope, QH, HD, ROT, pos, t);
        p.indep();
        p.rope(&m.kc, pos * kv, kv, &self.rope, KVH, HD, ROT, pos, t);
        if kv_only {
            return Ok(p);
        }
        p.flash(&s.b, QH * HD, &m.kc, &m.vc, &s.d, QH * HD, &s.a, [HD, 2 * HD, 2 * QH * HD], QH, KVH, HD, pos, t);
        p.mvt(&m.o, &s.d, 0, QH * HD, &s.blk, 0, D, t);
        p.hccomb(&m.res, &s.blk, D, &s.low, LR, LOW, D, HC, t);
        // MoE: every expert is on the device; the shared expert gated.
        self.mtp_hc_read(&mut p, m, &m.ffn, t);
        p.mvt(&m.router, &s.x, 0, D, &s.rl, 0, EXPERTS, t);
        p.indep();
        p.mvt(&m.sh_gate, &s.x, 0, D, &s.sg, 0, FF, t);
        p.indep();
        p.mvt(&m.sh_up, &s.x, 0, D, &s.su, 0, FF, t);
        p.indep();
        p.mvt(&m.sh_inp, &s.x, 0, D, &s.scal, 0, 1, t);
        p.router(&s.rl, &m.route, EXPERTS, TOP_K, true, t, RS, 0);
        p.indep();
        p.ew(1, FF * t, &s.sg, 0, &s.su, 0, &s.sa, 0, 0.0);
        p.mvt(&m.sh_down, &s.sa, 0, FF, &s.shared, 0, D, t);
        p.moe_tokens(&m.bank, &s.x, 0, D, &m.route, 0, RS, &s.gu, &s.act, &s.eg, 0, D, TOP_K, t, Some(&s.part));
        p.ffncomb(&m.res, &m.zero, &s.eg, &s.shared, &s.scal, &s.low, LR, LOW, D, HC, t);
        // The last cell's streams (for a chained draft) and its proposal.
        p.copy(HC * D, 1, &m.res, (t - 1) * HC * D, 0, &m.hid, 0, 0);
        p.indep();
        self.mtp_hc_read_rows(&mut p, m, &m.head_hc, t);
        p.mv_large(m.head.as_ref().unwrap_or(&self.output), &s.x, (t - 1) * D, &m.logits, 0);
        p.topk(&m.logits, 0, m.vocab.len(), DRAFT_TOP, &s.top_a, &s.top_b, m.top.buffer(), 0);
        Ok(p)
    }

    /// The hyper-connection read of the draft block's own streams (`m.res`) into `s.x`.
    fn mtp_hc_read<'a>(&'a self, p: &mut Pass<'a>, m: &'a Mtp, hc: &'a Hc, t: usize) {
        let dm = self.dm;
        let (D, LR, LOW) = (dm.d, dm.lr, dm.low());
        let s = &self.s;
        p.rmsnorm(&m.res, 0, D, &s.norm, 0, D, &hc.norm, D, HC * t, 1, EPS, HC);
        if t == 1 {
            p.mv_ex(&hc.down, &s.norm, 0, &s.low, 0, LR, 1.0 / HC as f32, false);
            p.hcup(&hc.up, &s.low, LOW, &s.norm, &s.x, D, HC, 1);
        } else {
            p.mvt(&hc.down, &s.norm, 0, HC * D, &s.low, 0, LOW, t);
            p.ew(0, LOW * t, &s.low, 0, &s.low, 0, &s.low2, 0, 1.0 / HC as f32);
            p.hcup(&hc.up, &s.low2, LOW, &s.norm, &s.x, D, HC, t);
        }
    }
    fn mtp_hc_read_rows<'a>(&'a self, p: &mut Pass<'a>, m: &'a Mtp, hc: &'a Hc, t: usize) {
        self.mtp_hc_read(p, m, hc, t);
    }

    fn mtp_embed(&self, tokens: &[u32]) -> Result<()> {

        let dm = self.dm;

        let D = dm.d;
        let m = self.mtp.as_ref().ok_or("mtp_missing")?;
        let mut emb = vec![0f32; tokens.len() * D];
        for (i, &tok) in tokens.iter().enumerate() {
            self.g.rows("token_embd.weight", tok as usize, 1)?.decode_row(0, &mut emb[i * D..][..D])?;
        }
        self.gpu.write_mapped(&m.emb, 0, &emb)
    }

    fn mtp_candidates(&self) -> Result<Vec<(u32, f32)>> {
        let m = self.mtp.as_ref().ok_or("mtp_missing")?;
        let mut raw = vec![0f32; 2 * DRAFT_TOP];
        self.gpu.read_mapped(&m.top, 0, &mut raw)?;
        raw.chunks_exact(2)
            .map(|p| m.vocab.get(p[1].to_bits() as usize).map(|&id| (id, p[0])).ok_or("mtp_failed"))
            .collect()
    }

    /// Prompt processing with the draft block: `forward` in batches, the draft block's cache
    /// written for every cell whose next token is known (all but the last position's, which
    /// the first draft runs). Afterwards `candidates()` holds the next token's.
    /// Images for the next prompt, in order: each fills the next run of image tokens.
    pub fn set_images(&mut self, images: Vec<crate::vision::Encoded>) -> Result<()> {
        if self.image_token.is_none() && !images.is_empty() {
            return Err("native_images_unsupported");
        }
        self.pending_images = images;
        Ok(())
    }

    /// The pending images matched to `tokens`' runs of image tokens (from cell `base`).
    fn bind_images(&mut self, base: usize, tokens: &[u32]) -> Result<()> {
        let dm = self.dm;
        let D = dm.d;
        self.images.clear();
        let pending = std::mem::take(&mut self.pending_images);
        let Some(pad) = self.image_token else {
            return if pending.is_empty() { Ok(()) } else { Err("native_images_unsupported") };
        };
        let mut queue = pending.into_iter();
        let mut i = 0;
        while i < tokens.len() {
            if tokens[i] != pad {
                i += 1;
                continue;
            }
            let run = tokens[i..].iter().take_while(|&&x| x == pad).count();
            let img = queue.next().ok_or("native_image_count_mismatch")?;
            if img.nx * img.ny != run || img.rows.len() != run * D {
                return Err("native_image_count_mismatch");
            }
            self.images.push((base + i, img.nx, img.ny, img.rows));
            i += run;
        }
        if queue.next().is_some() || tokens.last() == Some(&pad) {
            return Err("native_image_count_mismatch");
        }
        Ok(())
    }

    /// The rotary positions of cells pos .. pos + t (and a few after, for drafts): text at
    /// the next position, an image's cells at (p, p + y, p + x); table entries rewritten
    /// where they differ from the identity (or did before).
    fn place_rotary(&mut self, pos: usize, t: usize) -> Result<()> {
        let half = ROT / 2;
        let end = (pos + t + MAX_VERIFY + 2).min(self.max_positions);
        let mut cell_pos = Vec::with_capacity(end - pos);
        let mut next = if pos == 0 { 0 } else { self.rot_next[pos - 1] };
        let mut c = pos;
        while c < end {
            let img = self.images.iter().find(|(s, nx, ny, _)| c >= *s && c < s + nx * ny);
            match img {
                Some(&(s, nx, ny, _)) => {
                    let j = c - s;
                    let (y, x) = ((j / nx) as u32, (j % nx) as u32);
                    cell_pos.push([next, next + y, next + x]);
                    self.rot_next[c] = if j + 1 == nx * ny { next + nx.max(ny) as u32 } else { next };
                    if j + 1 == nx * ny {
                        next += nx.max(ny) as u32;
                    }
                }
                None => {
                    cell_pos.push([next; 3]);
                    // (cells past this forward are provisional: rewritten when they run)
                    if c < pos + t {
                        self.rot_next[c] = next + 1;
                    }
                    next += 1;
                }
            }
            c += 1;
        }
        let needs = (pos..end).any(|c| self.rot_dirty[c] || cell_pos[c - pos] != [c as u32; 3]);
        if !needs {
            return Ok(());
        }
        let mut table = Vec::with_capacity((end - pos) * half * 2);
        for (k, tw) in cell_pos.iter().enumerate() {
            for i in 0..half {
                let angle = tw[i % 3] as f32 * self.rope_theta.powf(-(i as f32) / half as f32);
                let (s, c) = angle.sin_cos();
                table.push(c);
                table.push(s);
            }
            self.rot_dirty[pos + k] = *tw != [(pos + k) as u32; 3];
        }
        self.gpu.upload(&self.rope, (pos * half * 2 * 4) as u64, bytes_of(&table))
    }

    pub fn prompt(&mut self, tokens: &[u32]) -> Result<()> {

        let dm = self.dm;

        let D = dm.d;
        if tokens.is_empty() {
            return Err("native_prompt_empty");
        }
        let bound = self.bind_images(self.pos, tokens);
        if let Err(e) = bound {
            self.images.clear();
            return Err(e);
        }
        let base = self.pos;
        let total = base + tokens.len();
        if self.mtp.is_some() && self.mtp_pos < base {
            // Cells left from the last forward (their streams still in its rows).
            let mut next: Vec<u32> = self.history[self.mtp_pos + 1..base].to_vec();
            next.push(tokens[0]);
            let cells = base - self.mtp_pos;
            self.mtp_embed(&next)?;
            self.record_mtp(cells, self.mtp_pos, Some(self.mtp_row), true)?.run(&self.gpu)?;
            self.mtp_pos = base;
        }
        let size = self.max_pass();
        for chunk in tokens.chunks(size) {
            let start = self.pos;
            self.forward(chunk, false)?;

            if self.mtp.is_some() {
                // Per sub-batch (as the forward split it): its final streams into the first
                // rows of `res` (sub-batch 0's are there), then its cells.
                let t = chunk.len();
                let nsub = t.div_ceil(MAX_BATCH);
                for k in 0..nsub {
                    let (a, b) = (start + k * t / nsub, start + (k + 1) * t / nsub);
                    if k > 0 {
                        let mut p = Pass::new(&self.o);
                        p.copyw((b - a) * HC * D, &self.carry[k - 1][0], 0, &self.s.res, 0);
                        p.run(&self.gpu)?;
                    }
                    let end = b.min(total - 1);
                    if end > a {
                        let next = tokens[a + 1 - base..end + 1 - base].to_vec();
                        self.mtp_embed(&next)?;
                        self.record_mtp(end - a, a, Some(0), true)?.run(&self.gpu)?;
                    }
                    self.mtp_pos = end;
                    self.mtp_row = end - a;
                }
            }
        }
        Ok(())
    }

    /// One speculative step after the last forward: `x` is the token sampled for the next
    /// position (not yet run). The draft block proposes up to DRAFTS tokens; one forward
    /// checks them with `x`; `sample` picks each position's token from its candidates.
    /// Returns the tokens decided (the last one, not yet run, is the next `x`).
    pub fn speculate(&mut self, x: u32, drafts: usize, sample: &mut dyn FnMut(&[(u32, f32)]) -> u32) -> Result<Vec<u32>> {
        if self.mtp.is_none() || drafts == 0 {
            self.step(x)?;
            return Ok(vec![sample(&self.candidates()?)]);
        }
        let drafts = drafts.min(DRAFTS).min(self.max_positions.saturating_sub(self.pos + 1));
        let q = self.pos - 1;
        // Cells mtp_pos..=q from the last forward's streams (rows mtp_row..), the last with x.
        let cells = q + 1 - self.mtp_pos;
        if cells == 0 || cells > MAX_VERIFY {
            return Err("mtp_state_invalid");
        }
        let c0 = std::time::Instant::now();
        let mut next: Vec<u32> = self.history[self.mtp_pos + 1..].to_vec();
        next.push(x);
        self.mtp_embed(&next)?;
        self.record_mtp(cells, self.mtp_pos, Some(self.mtp_row), false)?.run(&self.gpu)?;
        let mut d = vec![self.mtp_candidates()?[0].0];
        for i in 1..drafts {
            self.mtp_embed(&d[i - 1..i])?;
            self.record_mtp(1, q + i, None, false)?.run(&self.gpu)?;
            d.push(self.mtp_candidates()?[0].0);
        }
        self.mtp_pos = q + 1;
        // Verify x and the drafts.
        let mut batch = vec![x];
        batch.extend_from_slice(&d);
        let t = batch.len();
        let c1 = std::time::Instant::now();
        self.forward_snap(&batch, true, true)?;
        let c2 = std::time::Instant::now();
        let mut out = Vec::with_capacity(t);
        let mut y = sample(&self.candidates_at(0)?);
        out.push(y);
        let mut k = 0;
        while k < d.len() && y == d[k] {
            k += 1;
            y = sample(&self.candidates_at(k)?);
            out.push(y);
        }
        self.spec_stats[0] += 1;
        self.spec_stats[1] += k;
        self.spec_hist[k] += 1;
        self.rollback(t, k + 1)?;
        self.mtp_row = 0;
        self.spec_time[0] += (c1 - c0).as_secs_f64();
        self.spec_time[1] += (c2 - c1).as_secs_f64();
        self.spec_time[2] += c2.elapsed().as_secs_f64();
        Ok(out)
    }
}

/// Strata's multilingual draft vocabulary (data/NOTICE.md).
const DRAFT_VOCAB: &[u8] = include_bytes!("../../data/qwen4exp-draft-vocab.bin");

impl<'g> Qwen4Exp<'g> {
    fn carried(&self, sub: usize) -> Carried<'_> {
        match sub.checked_sub(1).and_then(|k| self.carry.get(k)) {
            Some([res, eg, shared, scal, low]) => Carried { res, eg, shared, scal, low },
            None => Carried { res: &self.s.res, eg: &self.s.eg, shared: &self.s.shared, scal: &self.s.scal, low: &self.s.low },
        }
    }

    /// Tokens one prompt pass takes at most.
    pub fn max_pass(&self) -> usize {
        if self.o.qmec.is_some() && std::env::var("KUNO_LLM_CPU_PREFILL").is_err() {
            MAX_BATCH * (self.carry.len() + 1)
        } else {
            CPU_BATCH.max(self.hybrid_max())
        }
    }

    /// The tokens the live state holds (its positions so far).
    pub fn sequence(&self) -> &[u32] {
        &self.history
    }

    /// Positions the engine takes at most.
    pub fn max_positions(&self) -> usize {
        self.max_positions
    }

    /// Whether the position-indexed caches still hold `tokens` from position 0.
    pub fn holds(&self, tokens: &[u32]) -> bool {
        tokens.len() <= self.written.len() && self.written[..tokens.len()] == *tokens
    }

    /// The length of the point in slot `k`, if one is saved.
    pub fn point(&self, k: usize) -> Option<usize> {
        self.points.get(k).and_then(|p| p.len)
    }

    pub fn forget_points(&mut self) {
        self.points.iter_mut().for_each(|p| p.len = None);
    }

    /// Saves the live state (right after a prompt) as point `k`.
    pub fn save_point(&mut self, k: usize) -> Result<()> {
        self.copy_point(k, true)?;
        self.points[k].len = Some(self.pos);
        Ok(())
    }

    /// Returns to point `k` (false if it is not saved).
    pub fn rewind(&mut self, k: usize) -> Result<bool> {
        let Some(len) = self.point(k) else { return Ok(false) };
        if len == 0 || len > self.history.len() || !self.holds(&self.history[..len].to_vec()) {
            return Ok(false);
        }
        self.copy_point(k, false)?;
        self.pos = len;
        self.history.truncate(len);
        self.ple.history.reset();
        let n = self.ple.hash.history_len();
        for &tok in &self.history[len.saturating_sub(n)..] {
            self.ple.hash.rows_and_advance(tok as i32, &mut self.ple.history).map_err(|_| "ple_failed")?;
        }
        self.mtp_pos = len - 1;
        self.mtp_row = 0;
        Ok(true)
    }

    /// Every buffer holding the sequence's state, with the byte range of it the first `pos`
    /// positions take (position-indexed caches: that prefix; recurrent states and
    /// convolution histories: all of them), and the main model's streams at the draft block's
    /// next cell (row `res_row`).
    fn state_parts(&self, pos: usize, res_row: usize) -> Vec<(&Buffer, u64, u64)> {
        let (pos, max) = (pos as u64, self.max_positions as u64);
        let mut parts = Vec::new();
        for layer in &self.layers {
            match &layer.mixer {
                Mixer::Gdn { hist, state, .. } => {
                    parts.push((hist, 0, hist.bytes()));
                    parts.push((state, 0, state.bytes()));
                }
                Mixer::Qsa { kc, vc, ikeys, pooled, .. } => {
                    for b in [kc, vc, ikeys] {
                        parts.push((b, 0, b.bytes() / max * pos));
                    }
                    let rows = max / BS as u64 + 16;
                    parts.push((pooled, 0, pooled.bytes() / rows * (pos / BS as u64 + 1).min(rows)));
                }
            }
        }
        parts.push((&self.ple.hist, 0, self.ple.hist.bytes()));
        if let Some(m) = &self.mtp {
            parts.push((&m.kc, 0, m.kc.bytes() / max * pos));
            parts.push((&m.vc, 0, m.vc.bytes() / max * pos));
            let row = (HC * self.dm.d * 4) as u64;
            parts.push((&self.s.res, res_row as u64 * row, row));
        }
        parts
    }

    /// The sequence's state, copied to host memory (with `sequence()`, what `import_state`
    /// takes back): the device's parts, then per position its rotary position after it, then
    /// the draft block's next cell.
    pub fn export_state(&self) -> Result<crate::model::State> {
        let parts = self.state_parts(self.pos, self.mtp_row);
        let device: u64 = parts.iter().map(|p| p.2).sum();
        let total = device + 4 * self.pos as u64 + 4;
        let m = self.gpu.mapped(total)?;
        let mut at = 0;
        let regions: Vec<Vec<(u64, u64, u64)>> = parts.iter().map(|&(_, off, n)| { let r = vec![(off, at, n)]; at += n; r }).collect();
        let copies: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = parts.iter().zip(&regions).filter(|(p, _)| p.2 > 0).map(|(p, r)| (p.0, m.buffer(), r.as_slice())).collect();
        self.gpu.copy_regions(&copies)?;
        let mut state = crate::model::State::new(m, total);
        let tail = &mut state.bytes_mut()[device as usize..];
        for (c, &r) in self.rot_next[..self.pos].iter().enumerate() {
            tail[c * 4..c * 4 + 4].copy_from_slice(&r.to_le_bytes());
        }
        tail[self.pos * 4..].copy_from_slice(&(self.mtp_pos as u32).to_le_bytes());
        Ok(state)
    }

    /// Back to the state `export_state` gave for `history` (the tokens it had run).
    pub fn import_state(&mut self, state: &crate::model::State, history: &[u32]) -> Result<()> {
        let len = history.len();
        if len == 0 || len > self.max_positions {
            return Err("native_state_invalid");
        }
        let device: u64 = self.state_parts(len, 0).iter().map(|p| p.2).sum();
        if device + 4 * len as u64 + 4 != state.len() {
            return Err("native_state_invalid");
        }
        let tail = &state.bytes()[device as usize..];
        let word = |c: usize| u32::from_le_bytes(tail[c * 4..c * 4 + 4].try_into().unwrap());
        let mtp_pos = word(len) as usize;
        if mtp_pos >= len {
            return Err("native_state_invalid");
        }
        self.reset()?;
        let parts = self.state_parts(len, 0);
        let mut at = 0;
        let regions: Vec<Vec<(u64, u64, u64)>> = parts.iter().map(|&(_, off, n)| { let r = vec![(at, off, n)]; at += n; r }).collect();
        let copies: Vec<(&Buffer, &Buffer, &[(u64, u64, u64)])> = parts.iter().zip(&regions).filter(|(p, _)| p.2 > 0).map(|(p, r)| (state.buffer(), p.0, r.as_slice())).collect();
        self.gpu.copy_regions(&copies)?;
        for c in 0..len {
            self.rot_next[c] = word(c);
        }
        self.pos = len;
        self.history = history.to_vec();
        self.written[..len].copy_from_slice(history);
        let n = self.ple.hash.history_len();
        for &tok in &self.history[len.saturating_sub(n)..] {
            self.ple.hash.rows_and_advance(tok as i32, &mut self.ple.history).map_err(|_| "ple_failed")?;
        }
        self.mtp_pos = mtp_pos;
        self.mtp_row = 0;
        Ok(())
    }

    /// Back to an empty sequence with every cache, state, point, snapshot, picture and the
    /// last forward's streams zeroed, and the token history too (`Model::scrub`).
    pub fn scrub(&mut self) -> Result<()> {
        let mut bufs: Vec<&Buffer> = self.state_parts(self.max_positions, 0).into_iter().map(|p| p.0).collect();
        for pt in &self.points {
            bufs.extend(pt.states.iter());
            bufs.extend([&pt.ple, &pt.r]);
        }
        for sn in &self.snaps {
            bufs.extend([&sn.state, &sn.conv]);
        }
        bufs.extend([&self.ple_snap, &self.s.res, &self.s.x, &self.s.blk, &self.s.norm]);
        bufs.extend(self.carry.iter().flatten());
        self.gpu.zero(&bufs)?;
        self.forget_points();
        for rows in self.images.iter_mut().map(|i| &mut i.3).chain(self.pending_images.iter_mut().map(|e| &mut e.rows)) {
            rows.iter_mut().for_each(|v| *v = 0.0);
        }
        self.images.clear();
        self.pending_images.clear();
        self.history.iter_mut().for_each(|t| *t = 0);
        self.reset()
    }

    fn copy_point(&mut self, k: usize, save: bool) -> Result<()> {

        let dm = self.dm;

        let D = dm.d;
        let pt = self.points.get(k).ok_or("native_point_invalid")?;
        let mut p = Pass::new(&self.o);
        let mut i = 0;
        fn pair<'a>(p: &mut Pass<'a>, a: &'a Buffer, b: &'a Buffer, save: bool) {
            let n = (a.bytes().min(b.bytes()) / 4) as usize;
            if save { p.copyw(n, a, 0, b, 0) } else { p.copyw(n, b, 0, a, 0) }
            p.indep();
        }
        for layer in &self.layers {
            if let Mixer::Gdn { hist, state, .. } = &layer.mixer {
                pair(&mut p, state, &pt.states[i], save);
                pair(&mut p, hist, &pt.states[i + 1], save);
                i += 2;
            }
        }
        pair(&mut p, &self.ple.hist, &pt.ple, save);
        // The streams of the last position: the last forward's row (saved), row 0 (restored).
        if save {
            p.copyw(HC * D, &self.s.res, self.mtp_row * HC * D, &pt.r, 0);
        } else {
            p.copyw(HC * D, &pt.r, 0, &self.s.res, 0);
        }
        p.run(&self.gpu)
    }

    /// The last forward's first logits row in full (for constrained first tokens).
    pub fn full_logits(&self) -> Result<Vec<f32>> {
        let rb = self.gpu.readback((self.vocab * 4) as u64)?;
        let mut out = vec![0f32; self.vocab];
        self.gpu.read_floats(&self.s.logits, 0, &rb, &mut out)?;
        Ok(out)
    }

}

impl crate::model::Model for Qwen4Exp<'_> {
    fn prompt(&mut self, tokens: &[u32]) -> Result<()> {
        Qwen4Exp::prompt(self, tokens)
    }
    fn free_device(&mut self, bytes: u64) -> Result<u64> {
        let now = self.expert_bytes();
        Ok(now.saturating_sub(self.resize_experts(now.saturating_sub(bytes))?))
    }
    fn regrow(&mut self) -> Result<()> {
        Qwen4Exp::regrow(self).map(|_| ())
    }
    fn parkable(&self) -> bool {
        self.banks.iter().all(|b| !b.host_only && !b.arena.is_empty())
    }
    fn park(self: Box<Self>) -> Result<crate::model::Parked> {
        let mut m = *self;
        if !crate::model::Model::parkable(&m) {
            return Err("experts_not_resizable");
        }
        // (Trades waiting for their copy are dropped: every record is in host memory.)
        m.pending.clear();
        m.hy = None;
        m.pre = None;
        // (Pointed at the file, so they can give host memory up while parked.)
        // SAFETY: a model's files are not changed while it is loaded (Kuno's store writes new
        // files, never in place; reads check the files' identity).
        let mapped = unsafe { m.g.file.enable_mapped_weights() }.is_ok();
        for (l, b) in m.banks.iter_mut().enumerate() {
            b.drop_extras()?;
            b.capacity = 0;
            b.resident.clear();
            b.release_device(&m.gpu)?;
            if mapped {
                let n = Names { gate: format!("blk.{l}.ffn_gate_exps.weight"), up: format!("blk.{l}.ffn_up_exps.weight"), down: format!("blk.{l}.ffn_down_exps.weight") };
                let _ = b.map_file(m.g, &n);
            }
        }
        Ok(crate::model::Parked { arch: "qwen4exp".into(), banks: std::mem::take(&mut m.banks), draft: None, loaded_bytes: m.loaded_bytes, host_bytes: 0, computes_from_file: false })
    }
    fn candidates(&self) -> Result<Vec<(u32, f32)>> {
        Qwen4Exp::candidates(self)
    }
    fn full_logits(&self) -> Result<Vec<f32>> {
        Qwen4Exp::full_logits(self)
    }
    fn speculate(&mut self, x: u32, drafts: usize, sample: &mut crate::model::Choose) -> Result<Vec<u32>> {
        Qwen4Exp::speculate(self, x, drafts, sample)
    }
    fn draft_limit(&self) -> usize {
        if self.mtp.is_some() { self.max_drafts } else { 0 }
    }
    fn set_images(&mut self, images: Vec<crate::vision::Encoded>) -> Result<()> {
        Qwen4Exp::set_images(self, images)
    }
    fn sequence(&self) -> &[u32] {
        Qwen4Exp::sequence(self)
    }
    fn position(&self) -> usize {
        Qwen4Exp::position(self)
    }
    fn max_positions(&self) -> usize {
        Qwen4Exp::max_positions(self)
    }
    fn holds(&self, tokens: &[u32]) -> bool {
        Qwen4Exp::holds(self, tokens)
    }
    fn point(&self, k: usize) -> Option<usize> {
        Qwen4Exp::point(self, k)
    }
    fn save_point(&mut self, k: usize) -> Result<()> {
        Qwen4Exp::save_point(self, k)
    }
    fn rewind(&mut self, k: usize) -> Result<bool> {
        Qwen4Exp::rewind(self, k)
    }
    fn reset(&mut self) -> Result<()> {
        Qwen4Exp::reset(self)
    }
    fn scrub(&mut self) -> Result<()> {
        Qwen4Exp::scrub(self)
    }
    fn export_state(&self) -> Result<crate::model::State> {
        Qwen4Exp::export_state(self)
    }
    fn import_state(&mut self, state: &crate::model::State, history: &[u32]) -> Result<()> {
        Qwen4Exp::import_state(self, state, history)
    }
    fn forget_points(&mut self) {
        Qwen4Exp::forget_points(self)
    }
}
