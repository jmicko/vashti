//! `qwen4exp` (Qwen3.8 Flash Next): four residual streams joined by low-rank gated
//! hyper-connections; three of every four blocks a gated delta rule (GDN), the fourth sparse
//! attention (QSA: blocks of keys chosen by an indexer, all of them up to its budget); every
//! block a mixture of 512 experts (10 chosen) plus a gated shared expert; block 1 adds a
//! hashed n-gram embedding (PLE). The reference is kuno-text's `model::Qwen4Exp`.
use kuno_image::engine::gpu::{Buffer, Gpu, Mapped, bytes_of};
use kuno_text::ops::{PleHashConfig, PleTokenHistory};

use crate::ops::{Ops, Pass};
use crate::quant::{QMat, upload};
use crate::experts::{Bank, Names, record_bytes};
use crate::{Gguf, Result};

const HC: usize = 4;
const D: usize = 2560;
const LR: usize = 320;
const EXPERTS: usize = 512;
const TOP_K: usize = 10;
const FF: usize = 640;
const EPS: f32 = 1e-6;
// GDN
const GK: usize = 16;
const GV: usize = 48;
const GD: usize = 128;
const CONV: usize = 4;
// QSA
const QH: usize = 24;
const KVH: usize = 2;
const HD: usize = 256;
const ROT: usize = 64;
const IH: usize = 4;
const ID: usize = 128;
const BUDGET: usize = 2048;
// PLE
const PLE_DIM: usize = 160;
const PLE_DILATION: usize = 3;
/// Device memory kept free after the expert banks.
const RESERVE: u64 = 1536 << 20;
/// Strata's public routing-frequency profile of this model's experts (data/NOTICE.md).
const PROFILE: &[u8] = include_bytes!("../../data/qwen4exp-expert-profile.bin");
/// Trades staged per token at most.
const MAX_TRADES: usize = 8;
/// Logits the host receives (the most probable; the sampler's top_k is at most this).
pub const TOP_CANDIDATES: usize = 64;
/// Tokens a pass takes at most.
pub const MAX_BATCH: usize = 512;
/// Logits rows a pass produces at most (a verification's).
pub const MAX_LOGITS: usize = 16;
/// Floats per token of the hyper-connections' low-rank values (and the injection's).
const LOW: usize = LR + HC;
/// Words per token of the router's output (ids, weights).
const RS: usize = 2 * TOP_K;
/// Words of the batch expert lists: groups (3 words each), entries, weights.
const GROUPS: usize = MAX_BATCH * TOP_K;
const ENT_OFF: usize = 1 + 3 * GROUPS;
const WEIGHT_OFF: usize = ENT_OFF + GROUPS;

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
        out: QMat,
        kc: Buffer,
        vc: Buffer,
        ikeys: Buffer,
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
    res: Buffer,
    norm: Buffer,
    low: Buffer,
    low2: Buffer,
    up: Buffer,
    x: Buffer,
    inj: Buffer,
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
    ffn: Buffer,
    gu: Buffer,
    act: Buffer,
    eg: Buffer,
    pk: Buffer,
    logits: Buffer,
    top_a: Buffer,
    top_b: Buffer,
    pv: Buffer,
    part: Buffer,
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
    gpu: Gpu,
    o: Ops,
    layers: Vec<Layer>,
    out_hc: Hc,
    output: QMat,
    ple: Ple,
    rope: Buffer,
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
    stage: Mapped,
    pub capacity: usize,
    /// Run single tokens through the batch path (checks).
    pub force_batch: bool,
    /// When set (profiling only), the streams after each pass of the last forward.
    pub trace: Option<Vec<Vec<f32>>>,
}

fn floats(gpu: &Gpu, v: &[f32]) -> Result<Buffer> {
    upload(gpu, bytes_of(v))
}

fn zeros(gpu: &Gpu, n: usize) -> Result<Buffer> {
    floats(gpu, &vec![0f32; n])
}

impl<'g> Qwen4Exp<'g> {
    pub fn new(g: &'g Gguf, gpu: Gpu, max_positions: usize) -> Result<Self> {
        if g.arch != "qwen4exp" {
            return Err("model_architecture_unsupported");
        }
        let o = Ops::new(&gpu)?;
        let mat = |name: &str| -> Result<QMat> { QMat::upload(&gpu, &g.matrix(name)?, 1) };
        let vecb = |name: &str| -> Result<Buffer> { floats(&gpu, &g.vector(name)?) };
        let hc = |base: &str, inject: bool| -> Result<Hc> {
            let down = format!("{base}_down.weight");
            let inj = format!("{base}_inject.weight");
            let names: Vec<&str> = if inject { vec![&down, &inj] } else { vec![&down] };
            Ok(Hc {
                norm: vecb(&format!("{base}_norm.weight"))?,
                down: QMat::upload(&gpu, &g.concat(&names)?, 1)?,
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
                    out: mat(&format!("{b}attn_output.weight"))?,
                    kc: zeros(&gpu, max_positions * KVH * HD)?,
                    vc: zeros(&gpu, max_positions * KVH * HD)?,
                    ikeys: zeros(&gpu, max_positions * ID)?,
                }
            } else {
                let mut prm = g.vector(&format!("{b}ssm_a"))?;
                prm.extend(g.vector(&format!("{b}ssm_dt.bias"))?);
                prm.extend(g.vector(&format!("{b}ssm_norm.weight"))?);
                Mixer::Gdn {
                    qkv: mat(&format!("{b}attn_qkv.weight"))?,
                    gate: mat(&format!("{b}attn_gate.weight"))?,
                    ab: QMat::upload(&gpu, &g.concat(&[&format!("{b}ssm_alpha.weight"), &format!("{b}ssm_beta.weight")])?, 1)?,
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
            low: zeros(&gpu, t * (LR + HC))?,
            low2: zeros(&gpu, t * (LR + HC))?,
            up: zeros(&gpu, t * HC * D)?,
            x: zeros(&gpu, t * D)?,
            inj: zeros(&gpu, t * 2 * HC)?,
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
            ffn: zeros(&gpu, t * D)?,
            gu: zeros(&gpu, t * TOP_K * 2 * FF)?,
            act: zeros(&gpu, t * TOP_K * FF)?,
            eg: zeros(&gpu, t * D)?,
            pk: zeros(&gpu, t * HC * D)?,
            logits: zeros(&gpu, MAX_LOGITS * vocab)?,
            top_a: zeros(&gpu, 2 * (vocab / 1024 + 1) * TOP_CANDIDATES)?,
            top_b: zeros(&gpu, 2 * (vocab / 1024 + 1) * TOP_CANDIDATES)?,
            pv: zeros(&gpu, t * D)?,
            part: zeros(&gpu, t * TOP_K * D)?,
        };
        let h = Host {
            emb: gpu.mapped((t * HC * D * 4) as u64)?,
            ple: gpu.mapped((t * D * 4) as u64)?,
            xh: gpu.mapped((t * D * 4) as u64)?,
            route: gpu.mapped(((t * RS + 1) * 4) as u64)?,
            eh: gpu.mapped((t * D * 4) as u64)?,
            logits: gpu.mapped((MAX_LOGITS * 2 * TOP_CANDIDATES * 4) as u64)?,
            ent: gpu.mapped(((WEIGHT_OFF + GROUPS) * 4) as u64)?,
        };
        let timeline = gpu.timeline()?;
        let out_hc = hc("output_hc", false)?;
        let output = mat("output.weight")?;
        // The device's memory left (less a reserve) holds the same number of experts per block.
        let names: Vec<Names> = (0..blocks)
            .map(|l| Names {
                gate: format!("blk.{l}.ffn_gate_exps.weight"),
                up: format!("blk.{l}.ffn_up_exps.weight"),
                down: format!("blk.{l}.ffn_down_exps.weight"),
            })
            .collect();
        let records: Vec<usize> = names.iter().map(|n| record_bytes(g, n)).collect::<Result<_>>()?;
        let free = gpu.free_memory().unwrap_or(0).saturating_sub(RESERVE) as usize;
        let budget = std::env::var("KUNO_LLM_EXPERT_MIB").ok().and_then(|v| v.parse::<usize>().ok()).map(|m| m << 20).unwrap_or(free);
        // The most used (block, expert) pairs first (Strata's public profile), until the
        // device's memory is spent: busier blocks get more slots.
        let ranked = crate::experts::read_profile(PROFILE, blocks, EXPERTS)?;
        let mut resident: Vec<Vec<usize>> = vec![Vec::new(); blocks];
        let mut used = 0;
        for (l, e) in ranked {
            if used + records[l] > budget {
                break;
            }
            used += records[l];
            resident[l].push(e);
        }
        let capacity = resident.iter().map(Vec::len).sum::<usize>() / blocks;
        let stage = gpu.mapped((MAX_TRADES * records.iter().max().copied().unwrap_or(0)) as u64)?;
        let banks = names
            .iter()
            .zip(&resident)
            .map(|(n, r)| Bank::load_with(&gpu, g, n, r))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            out_hc,
            output,
            g,
            gpu,
            o,
            layers,
            ple,
            rope,
            s,
            h,
            vocab,
            max_positions,
            pos: 0,
            banks,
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
            stage,
            capacity,
            force_batch: std::env::var("KUNO_LLM_FORCE_BATCH").is_ok(),
            trace: None,
        })
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    /// The routes of a pass's `tokens` (as the router wrote them): per token its choices.
    fn routes(&self, tokens: usize) -> Result<Vec<[(usize, f32); TOP_K]>> {
        let mut raw = vec![0f32; tokens * RS];
        self.gpu.read_mapped(&self.h.route, 0, &mut raw)?;
        raw.chunks_exact(RS)
            .map(|r| {
                let mut c = [(0, 0.0); TOP_K];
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
        let route = self.routes(1)?.remove(0);
        let bank = &self.banks[l];
        let chosen: Vec<(usize, f32)> = route.iter().copied().filter(|(e, _)| bank.slot[*e] == u32::MAX).collect();
        self.host_count.fetch_add(chosen.len(), std::sync::atomic::Ordering::Relaxed);
        let all = route.iter().map(|c| c.0).collect();
        if chosen.is_empty() {
            self.gpu.write_mapped(&self.h.eh, 0, &[0f32; D])?;
            return Ok(all);
        }
        let mut x = vec![0f32; D];
        self.gpu.read_mapped(&self.h.xh, 0, &mut x)?;
        self.gpu.write_mapped(&self.h.eh, 0, &bank.host_sum(&chosen, &x))?;
        Ok(all)
    }

    /// A batch's expert lists for block `l`'s device experts (into `ent`): the choices
    /// grouped by slot, at most 8 per group. Returns every choice, and the host's picks.
    fn batch_lists(&self, l: usize, routes: &[[(usize, f32); TOP_K]]) -> Result<(Vec<usize>, Vec<(usize, usize, f32)>)> {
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
        // Stage up to `trades` (the copies run at the start of the next forward).
        let blocks = self.banks.len();
        let n = self.trades.min(MAX_TRADES);
        let mut at = 0;
        // SAFETY: no pass is running (the forward waited for all of them).
        let stage = unsafe { self.stage.bytes_mut() };
        for i in 0..blocks {
            if self.pending.len() >= n {
                break;
            }
            let l = (self.turn + i) % blocks;
            let rec = self.banks[l].record_bytes();
            if at + rec > stage.len() {
                break;
            }
            if let Some((slot, e, out)) = self.banks[l].plan_trade(&mut stage[at..at + rec]) {
                self.pending.push((l, slot, e, out, at));
                at += rec;
            }
        }
        self.turn = (self.turn + 1) % blocks;
        Ok(())
    }

    /// The staged trades' device copies and slot-table updates (recorded first in a forward).
    fn record_trades<'a>(&'a self, p: &mut Pass<'a>) {
        p.label("trades");
        for &(l, slot, e, out, at) in &self.pending {
            let bank = &self.banks[l];
            let Some(w) = &bank.w else { continue };
            let words = bank.record_bytes() / 4;
            p.copyw(words, self.stage.buffer(), at / 4, w, slot * words);
            p.indep();
            p.word(&bank.slots, e, slot as u32);
            p.indep();
            p.word(&bank.slots, out, u32::MAX);
            p.indep();
        }
    }

    /// Records hyper-connection `hc`'s read of `t` tokens' streams into `s.x`; its
    /// injection weights (if any) are left in `low` (rows `LOW` apart) at `LR`.
    fn hc_read<'a>(&'a self, p: &mut Pass<'a>, hc: &'a Hc, t: usize) {
        let s = &self.s;
        let lw = hc.down.rows;
        p.label("hc");
        p.rmsnorm(&s.res, 0, D, &s.norm, 0, D, &hc.norm, D, HC * t, 1, EPS, HC);
        if t == 1 {
            p.mv_ex(&hc.down, &s.norm, 0, &s.low, 0, LR, 1.0 / HC as f32, false);
            p.hcup(&hc.up, &s.low, LOW, &s.norm, &s.x, D, HC, 1);
        } else {
            p.mvt(&hc.down, &s.norm, 0, HC * D, &s.low, 0, LOW, t);
            p.ew(0, LOW * t, &s.low, 0, &s.low, 0, &s.low2, 0, 1.0 / HC as f32);
            p.hcup(&hc.up, &s.low2, LOW, &s.norm, &s.x, D, HC, t);
        }
        let _ = lw;
    }

    /// Records block `l`'s head for `t` tokens at `pos` (`l == blocks`: the output head's),
    /// starting with the previous block's FFN sum and ending with the router's choice (the
    /// word `seq` published after it) and the shared expert. With one token the device's
    /// experts follow (reading the route themselves).
    fn record(&self, l: usize, pos: usize, t: usize, seq: u32, logits_rows: &[usize]) -> Result<Pass<'_>> {
        let s = &self.s;
        let blocks = self.layers.len();
        let mut p = Pass::new(&self.o);
        p.label("misc");
        if l == 0 {
            p.copy(HC * D * t, 1, self.h.emb.buffer(), 0, 0, &s.res, 0, 0);
        } else {
            // The previous block's FFN: host + device experts, the gated shared expert.
            p.ffncomb(&s.res, self.h.eh.buffer(), &s.eg, &s.shared, &s.scal, &s.low, LR, LOW, D, HC, t);
        }
        if l == blocks {
            self.hc_read(&mut p, &self.out_hc, t);
            p.label("output");
            for (i, &row) in logits_rows.iter().enumerate() {
                if i > 0 {
                    p.indep();
                }
                p.mv(&self.output, 0, &s.x, row * D, &s.logits, i * self.vocab, false);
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
            p.mvt(&pl.key, self.h.ple.buffer(), 0, D, &s.pk, 0, HC * D, t);
            p.indep();
            p.mvt(&pl.value, self.h.ple.buffer(), 0, D, &s.pv, 0, D, t);
            p.ple(&s.res, &s.pk, &s.pv, &pl.prm, &pl.conv, &pl.hist, D, HC, CONV, PLE_DILATION, EPS, t);
        }
        self.hc_read(&mut p, &layer.attn, t);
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
                p.conv(&s.a, &s.b, conv, hist, w, CONV, 1, true, t, w);
                p.label("gdn rule");
                p.gdn(&s.b, &s.ab, prm, &s.c, state, &s.d, GV, GK, EPS, t, [w, 2 * GV, GV * GD]);
                p.label("gdn mv");
                p.mvt(out, &s.d, 0, GV * GD, &s.blk, 0, D, t);
            }
            Mixer::Qsa { q, k, v, qn, kn, ik, out, kc, vc, ikeys } => {
                if pos + t > BUDGET {
                    return Err("native_context_exceeded");
                }
                let kv = KVH * HD;
                p.label("qsa");
                p.mvt(q, &s.x, 0, D, &s.a, 0, 2 * QH * HD, t);
                p.indep();
                p.mvt(k, &s.x, 0, D, &s.c, 0, kv, t);
                p.indep();
                p.mvt(v, &s.x, 0, D, vc, pos * kv, kv, t);
                p.indep();
                p.mvt(ik, &s.x, 0, D, ikeys, pos * ID, ID, t);
                p.rmsnorm(&s.a, 0, 2 * HD, &s.b, 0, HD, qn, HD, QH * t, 0, EPS, 1);
                p.indep();
                p.rmsnorm(&s.c, 0, HD, kc, pos * kv, HD, kn, HD, KVH * t, 0, EPS, 1);
                p.rope(&s.b, 0, QH * HD, &self.rope, QH, HD, ROT, pos, t);
                p.indep();
                p.rope(kc, pos * kv, kv, &self.rope, KVH, HD, ROT, pos, t);
                p.flash(&s.b, QH * HD, kc, vc, &s.d, QH * HD, &s.a, [HD, 2 * HD, 2 * QH * HD], QH, KVH, HD, pos, t);
                p.mvt(out, &s.d, 0, QH * HD, &s.blk, 0, D, t);
                let _ = (IH, ID);
            }
        }
        p.label("hc");
        p.hccomb(&s.res, &s.blk, D, &s.low, LR, LOW, D, HC, t);
        self.hc_read(&mut p, &layer.ffn, t);
        p.label("router");
        p.copy(D * t, 1, &s.x, 0, 0, self.h.xh.buffer(), 0, 0);
        p.indep();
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
        p.mvt(&layer.sh_inp, &s.x, 0, D, &s.scal, 0, 1, t);
        p.label("router");
        p.router(&s.rl, self.h.route.buffer(), EXPERTS, TOP_K, true, t, RS, seq);
        if t > 1 {
            p.word(self.h.route.buffer(), t * RS, seq);
        }
        p.indep();
        p.label("shared");
        if t == 1 {
            p.mv_ex(&layer.sh_down, &s.sg, 0, &s.shared, 0, 0, 0.0, true);
        } else {
            p.ew(1, FF * t, &s.sg, 0, &s.su, 0, &s.sa, 0, 0.0);
            p.mvt(&layer.sh_down, &s.sa, 0, FF, &s.shared, 0, D, t);
        }
        if t == 1 && !self.force_batch {
            // (A barrier first: the experts read the router's choice.)
            p.label("experts");
            p.moe(&self.banks[l], &s.x, self.h.route.buffer(), &s.gu, &s.act, &s.eg, TOP_K);
        }
        Ok(p)
    }

    /// A batch's device experts of block `l` (after the host's lists).
    fn record_experts(&self, l: usize, t: usize) -> Pass<'_> {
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
        Ok(())
    }

    /// The streams after the last forward's last block (checks).
    pub fn residual(&self, tokens: usize) -> Result<Vec<f32>> {
        let rb = self.gpu.readback((tokens * HC * D * 4) as u64)?;
        let mut out = vec![0f32; tokens * HC * D];
        self.gpu.read_floats(&self.s.res, 0, &rb, &mut out)?;
        Ok(out)
    }

    fn next_seq(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1).max(1);
        self.seq
    }

    /// Runs one token at the next position; its candidates are then in `candidates()`.
    pub fn step(&mut self, token: u32) -> Result<()> {
        self.forward(&[token], false)
    }

    /// Runs `tokens` (at most MAX_BATCH) at the next positions; then `candidates()` holds the
    /// last token's (`all`: every token's, `candidates_at`).
    pub fn forward(&mut self, tokens: &[u32], all: bool) -> Result<()> {
        let t0 = std::time::Instant::now();
        let t = tokens.len();
        if t == 0 || t > MAX_BATCH || self.pos + t > self.max_positions || tokens.iter().any(|&x| x as usize >= self.vocab) {
            return Err("native_context_exceeded");
        }
        // The embeddings, four times each, and the PLE rows (the history advances).
        let mut emb = Vec::with_capacity(t * HC * D);
        let mut pe = vec![0f32; t * D];
        for (i, &token) in tokens.iter().enumerate() {
            let e = self.g.rows("token_embd.weight", token as usize, 1)?;
            let mut row = vec![0f32; D];
            e.decode_row(0, &mut row)?;
            for _ in 0..HC {
                emb.extend_from_slice(&row);
            }
            let rows = self
                .ple
                .hash
                .rows_and_advance(token as i32, &mut self.ple.history)
                .map_err(|_| "ple_failed")?;
            for (r, out) in rows.iter().zip(pe[i * D..][..D].chunks_exact_mut(PLE_DIM)) {
                let m = self.g.rows("per_layer_token_embd.weight", *r as usize, 1)?;
                m.decode_row(0, out)?;
            }
        }
        self.gpu.write_mapped(&self.h.emb, 0, &emb)?;
        self.gpu.write_mapped(&self.h.ple, 0, &pe)?;
        let pos = self.pos;
        let blocks = self.layers.len();
        let seqs: Vec<u32> = (0..blocks).map(|_| self.next_seq()).collect();
        if all && t > MAX_LOGITS {
            return Err("native_batch_too_large");
        }
        let logits_rows: Vec<usize> = if all { (0..t).collect() } else { vec![t - 1] };
        let mut chosen = Vec::with_capacity(blocks);
        if !self.pending.is_empty() && Pass::profiling() {
            let mut p = Pass::new(&self.o);
            self.record_trades(&mut p);
            p.run(&self.gpu)?;
            drop(p);
            self.pending.clear();
        }
        if Pass::profiling() {
            for l in 0..=blocks {
                let c = std::time::Instant::now();
                self.record(l, pos, t, seqs.get(l).copied().unwrap_or(0), &logits_rows)?.run(&self.gpu)?;
                let c2 = std::time::Instant::now();
                if l < blocks {
                    if t == 1 && !self.force_batch {
                        chosen.push(self.host_experts(l)?);
                    } else {
                        let routes = self.routes(t)?;
                        let (all, host) = self.batch_lists(l, &routes)?;
                        self.record_experts(l, t).run(&self.gpu)?;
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
        let single = t == 1 && !self.force_batch;
        let per = if single { 1 } else { 2 };
        let base = self.released;
        let t1 = std::time::Instant::now();
        let mut passes: Vec<(Pass, u64)> = Vec::with_capacity(per * blocks + 2);
        let first = usize::from(!self.pending.is_empty());
        if first == 1 {
            let mut p = Pass::new(&self.o);
            self.record_trades(&mut p);
            passes.push((p, base));
        }
        for l in 0..=blocks {
            passes.push((self.record(l, pos, t, seqs.get(l).copied().unwrap_or(0), &logits_rows)?, base + (per * l) as u64));
            if !single && l < blocks {
                passes.push((self.record_experts(l, t), base + (per * l + 1) as u64));
            }
        }
        let t2 = std::time::Instant::now();
        let mut pending = Vec::with_capacity(passes.len());
        let mut result = Ok(());
        let mut next = 0;
        let submit = |next: &mut usize, pending: &mut Vec<_>| -> Result<()> {
            let (p, at) = &passes[*next];
            let waits = [(&self.timeline, *at)];
            let no_host = std::env::var("KUNO_LLM_NO_HOST").is_ok();
            let at = if no_host { &base } else { at };
            // SAFETY: the buffers are the engine's; every pass is waited for below, after
            // the timeline is released to its end (also on failure).
            let x = unsafe { p.submit(&self.gpu, if *at == base { &[] } else { &waits }) }?;
            pending.push(x);
            *next += 1;
            Ok(())
        };
        let t3 = std::time::Instant::now();
        let prep = [(t1 - t0).as_secs_f64(), (t2 - t1).as_secs_f64(), 0.0];
        let mut waits = 0.0;
        let no_host = std::env::var("KUNO_LLM_NO_HOST").is_ok();
        for (l, seq) in seqs.iter().enumerate() {
            if no_host {
                break;
            }
            let w = std::time::Instant::now();
            let started = std::time::Instant::now();
            let mut word = [0f32; 1];
            // The head of block l is pass (first + per * l).
            let ready = loop {
                if next <= first + per * l {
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
                if single {
                    let c = self.host_experts(l)?;
                    self.timeline.signal(base + (l + 1) as u64)?;
                    Ok(c)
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
            for x in pending.drain(..) {
                x.wait()?;
            }
            waits = t3.elapsed().as_secs_f64();
        }
        let host_time = t3.elapsed().as_secs_f64();
        let end = base + (per * blocks) as u64;
        let release = self.timeline.signal(end);
        let mut waited = Ok(());
        for x in pending {
            if let Err(e) = x.wait() {
                waited = Err(e);
            }
        }
        drop(passes);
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

    /// The host's experts of block `l` for a batch's picks (inputs in `xh`), into `eh`.
    fn host_batch(&self, l: usize, picks: &[(usize, usize, f32)], t: usize) -> Result<()> {
        let mut xs = vec![0f32; t * D];
        if !picks.is_empty() {
            self.gpu.read_mapped(&self.h.xh, 0, &mut xs)?;
        }
        let out = self.banks[l].host_batch(picks, &xs, t);
        self.gpu.write_mapped(&self.h.eh, 0, &out)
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
