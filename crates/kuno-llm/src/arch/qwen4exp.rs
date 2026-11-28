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
/// Logits the host receives (the most probable; the sampler's top_k is at most this).
pub const TOP_CANDIDATES: usize = 64;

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
    logits_attn: Buffer,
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
    pub capacity: usize,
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
        let s = Scratch {
            res: zeros(&gpu, HC * D)?,
            norm: zeros(&gpu, HC * D)?,
            low: zeros(&gpu, LR + HC)?,
            low2: zeros(&gpu, LR)?,
            up: zeros(&gpu, HC * D)?,
            x: zeros(&gpu, D)?,
            inj: zeros(&gpu, 2 * HC)?,
            a: zeros(&gpu, QH * 2 * HD)?,
            b: zeros(&gpu, 2 * GK * GD + GV * GD)?,
            c: zeros(&gpu, GV * GD)?,
            d: zeros(&gpu, GV * GD)?,
            ab: zeros(&gpu, 2 * GV)?,
            blk: zeros(&gpu, D)?,
            rl: zeros(&gpu, EXPERTS)?,
            sg: zeros(&gpu, FF)?,
            su: zeros(&gpu, FF)?,
            sa: zeros(&gpu, FF)?,
            shared: zeros(&gpu, D)?,
            scal: zeros(&gpu, 4)?,
            ffn: zeros(&gpu, D)?,
            gu: zeros(&gpu, TOP_K * 2 * FF)?,
            act: zeros(&gpu, TOP_K * FF)?,
            eg: zeros(&gpu, D)?,
            pk: zeros(&gpu, HC * D)?,
            logits: zeros(&gpu, vocab)?,
            top_a: zeros(&gpu, 2 * (vocab / 1024 + 1) * TOP_CANDIDATES)?,
            top_b: zeros(&gpu, 2 * (vocab / 1024 + 1) * TOP_CANDIDATES)?,
            pv: zeros(&gpu, D)?,
            logits_attn: zeros(&gpu, QH * max_positions)?,
        };
        let h = Host {
            emb: gpu.mapped((HC * D * 4) as u64)?,
            ple: gpu.mapped((D * 4) as u64)?,
            xh: gpu.mapped((D * 4) as u64)?,
            route: gpu.mapped(((2 * TOP_K + 1) * 4) as u64)?,
            eh: gpu.mapped((D * 4) as u64)?,
            logits: gpu.mapped((2 * TOP_CANDIDATES * 4) as u64)?,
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
        let per_set: usize = names.iter().map(|n| record_bytes(g, n)).sum::<Result<usize>>()?;
        let free = gpu.free_memory().unwrap_or(0).saturating_sub(RESERVE) as usize;
        let capacity = std::env::var("KUNO_LLM_SLOTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(free / per_set)
            .min(EXPERTS);
        let banks = names
            .iter()
            .map(|n| Bank::load(&gpu, g, n, capacity))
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
            trades: std::env::var("KUNO_LLM_TRADES").ok().and_then(|v| v.parse().ok()).unwrap_or(4),
            turn: 0,
            capacity,
        })
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    /// The host's routed experts of block `l` (those not on the device) for the FFN input
    /// in `xh`, into `eh`.
    fn host_experts(&self, l: usize) -> Result<Vec<usize>> {
        let mut route = vec![0f32; 2 * TOP_K];
        self.gpu.read_mapped(&self.h.route, 0, &mut route)?;
        let bank = &self.banks[l];
        let chosen: Vec<(usize, f32)> = (0..TOP_K)
            .map(|k| (route[k].to_bits() as usize, route[TOP_K + k]))
            .filter(|(e, _)| *e < EXPERTS && bank.slot[*e] == u32::MAX)
            .collect();
        if route[..TOP_K].iter().any(|e| e.to_bits() as usize >= EXPERTS) {
            return Err("router_failed");
        }
        let all = route[..TOP_K].iter().map(|e| e.to_bits() as usize).collect();
        self.host_count.fetch_add(chosen.len(), std::sync::atomic::Ordering::Relaxed);
        if chosen.is_empty() {
            self.gpu.write_mapped(&self.h.eh, 0, &[0f32; D])?;
            return Ok(all);
        }
        let mut x = vec![0f32; D];
        self.gpu.read_mapped(&self.h.xh, 0, &mut x)?;
        self.gpu.write_mapped(&self.h.eh, 0, &bank.host_sum(&chosen, &x))?;
        Ok(all)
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
        let blocks = self.banks.len();
        let mut done = 0;
        for i in 0..blocks {
            if done >= self.trades {
                break;
            }
            let l = (self.turn + i) % blocks;
            if self.banks[l].trade(&self.gpu)? {
                done += 1;
            }
        }
        self.turn = (self.turn + 1) % blocks;
        Ok(())
    }

    /// Records hyper-connection `hc`'s read of the streams into `s.x`; its injection
    /// weights (if any) are left in `inj` at `i_off`.
    fn hc_read<'a>(&'a self, p: &mut Pass<'a>, hc: &'a Hc, i_off: usize) {
        let s = &self.s;
        p.label("hc");
        p.rmsnorm(&s.res, 0, D, &s.norm, 0, D, &hc.norm, D, HC, 1, EPS, 1.0);
        p.mv(&hc.down, 0, &s.norm, 0, &s.low, 0, false);
        p.ew(0, LR, &s.low, 0, &s.low, 0, &s.low2, 0, 1.0 / HC as f32);
        if hc.down.rows > LR {
            p.indep();
            p.copy(HC, &s.low, LR, &s.inj, i_off);
        }
        p.mv(&hc.up, 0, &s.low2, 0, &s.up, 0, false);
        p.hcmix(&s.norm, &s.up, &s.x, D, HC);
    }

    /// Records block `l`'s pass (`l == blocks`: the output head's), starting with the
    /// previous block's FFN sum. The router's choice is published with word `seq`.
    fn record(&self, l: usize, pos: usize, seq: u32) -> Result<Pass<'_>> {
        let s = &self.s;
        let blocks = self.layers.len();
        let mut p = Pass::new(&self.o);
        p.label("misc");
        if l == 0 {
            p.copy(HC * D, self.h.emb.buffer(), 0, &s.res, 0);
        } else {
            // The previous block's FFN: host + device experts, the gated shared expert.
            p.ew(4, D, self.h.eh.buffer(), 0, &s.eg, 0, &s.ffn, 0, 0.0);
            p.ew(3, D, &s.shared, 0, &s.scal, 0, &s.ffn, 0, 0.0);
            p.hccomb(&s.res, &s.ffn, &s.inj, HC, D, HC);
        }
        if l == blocks {
            self.hc_read(&mut p, &self.out_hc, 0);
            p.label("output");
            p.mv(&self.output, 0, &s.x, 0, &s.logits, 0, false);
            p.topk(&s.logits, self.vocab, TOP_CANDIDATES, &s.top_a, &s.top_b, self.h.logits.buffer());
            return Ok(p);
        }
        let layer = &self.layers[l];
        if l == 1 {
            let pl = &self.ple;
            p.label("ple");
            p.mv(&pl.key, 0, self.h.ple.buffer(), 0, &s.pk, 0, false);
            p.indep();
            p.mv(&pl.value, 0, self.h.ple.buffer(), 0, &s.pv, 0, false);
            p.ple(&s.res, &s.pk, &s.pv, &pl.prm, &pl.conv, &pl.hist, D, HC, CONV, PLE_DILATION, EPS);
        }
        self.hc_read(&mut p, &layer.attn, 0);
        match &layer.mixer {
            Mixer::Gdn { qkv, gate, ab, conv, prm, out, hist, state } => {
                p.label("gdn mv");
                p.mv(qkv, 0, &s.x, 0, &s.a, 0, false);
                p.indep();
                p.mv(gate, 0, &s.x, 0, &s.c, 0, false);
                p.indep();
                p.mv(ab, 0, &s.x, 0, &s.ab, 0, false);
                p.label("gdn conv");
                p.conv(&s.a, &s.b, conv, hist, 2 * GK * GD + GV * GD, CONV, 1, true);
                p.label("gdn rule");
                p.gdn(&s.b, &s.ab, prm, &s.c, state, &s.d, GV, GK, EPS);
                p.label("gdn mv");
                p.mv(out, 0, &s.d, 0, &s.blk, 0, false);
            }
            Mixer::Qsa { q, k, v, qn, kn, ik, out, kc, vc, ikeys } => {
                let n = pos + 1;
                if n > BUDGET {
                    return Err("native_context_exceeded");
                }
                p.label("qsa");
                p.mv(q, 0, &s.x, 0, &s.a, 0, false);
                p.indep();
                p.mv(k, 0, &s.x, 0, &s.c, 0, false);
                p.indep();
                p.mv(v, 0, &s.x, 0, vc, pos * KVH * HD, false);
                p.indep();
                p.mv(ik, 0, &s.x, 0, ikeys, pos * ID, false);
                p.rmsnorm(&s.a, 0, 2 * HD, &s.b, 0, HD, qn, HD, QH, 0, EPS, 1.0);
                p.indep();
                p.rmsnorm(&s.c, 0, HD, kc, pos * KVH * HD, HD, kn, HD, KVH, 0, EPS, 1.0);
                p.rope(&s.b, 0, &self.rope, QH, HD, ROT, pos);
                p.indep();
                p.rope(kc, pos * KVH * HD, &self.rope, KVH, HD, ROT, pos);
                p.attention(&s.b, kc, vc, &s.logits_attn, self.max_positions, &s.d, &s.a, HD, 2 * HD, None, QH, KVH, HD, n);
                p.mv(out, 0, &s.d, 0, &s.blk, 0, false);
                let _ = (IH, ID);
            }
        }
        p.label("hc");
        p.hccomb(&s.res, &s.blk, &s.inj, 0, D, HC);
        self.hc_read(&mut p, &layer.ffn, HC);
        p.label("router");
        p.copy(D, &s.x, 0, self.h.xh.buffer(), 0);
        p.indep();
        p.mv(&layer.router, 0, &s.x, 0, &s.rl, 0, false);
        p.indep();
        p.label("shared");
        p.mv(&layer.sh_gate, 0, &s.x, 0, &s.sg, 0, false);
        p.indep();
        p.mv(&layer.sh_up, 0, &s.x, 0, &s.su, 0, false);
        p.indep();
        p.mv(&layer.sh_inp, 0, &s.x, 0, &s.scal, 0, false);
        p.label("router");
        p.router(&s.rl, self.h.route.buffer(), EXPERTS, TOP_K, true, seq);
        p.indep();
        p.label("shared");
        p.ew(1, FF, &s.sg, 0, &s.su, 0, &s.sa, 0, 0.0);
        p.mv(&layer.sh_down, 0, &s.sa, 0, &s.shared, 0, false);
        p.indep();
        p.label("experts");
        p.moe(&self.banks[l], &s.x, self.h.route.buffer(), &s.gu, &s.act, &s.eg, TOP_K);
        Ok(p)
    }

    fn next_seq(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1).max(1);
        self.seq
    }

    /// Runs `token` at the next position; the logits are then in `logits()`.
    pub fn step(&mut self, token: u32) -> Result<()> {
        let t0 = std::time::Instant::now();
        if self.pos >= self.max_positions || token as usize >= self.vocab {
            return Err("native_context_exceeded");
        }
        // The embedding, four times.
        let e = self.g.rows("token_embd.weight", token as usize, 1)?;
        let mut emb = vec![0f32; D];
        e.decode_row(0, &mut emb)?;
        self.gpu.write_mapped(&self.h.emb, 0, &emb.repeat(HC))?;
        // The PLE rows for this token (its history advances).
        let rows = self
            .ple
            .hash
            .rows_and_advance(token as i32, &mut self.ple.history)
            .map_err(|_| "ple_failed")?;
        let mut pe = vec![0f32; D];
        for (row, out) in rows.iter().zip(pe.chunks_exact_mut(PLE_DIM)) {
            let m = self.g.rows("per_layer_token_embd.weight", *row as usize, 1)?;
            m.decode_row(0, out)?;
        }
        self.gpu.write_mapped(&self.h.ple, 0, &pe)?;
        let pos = self.pos;
        let blocks = self.layers.len();
        let seqs: Vec<u32> = (0..blocks).map(|_| self.next_seq()).collect();
        let mut chosen = Vec::with_capacity(blocks);
        if Pass::profiling() {
            for l in 0..=blocks {
                let t = std::time::Instant::now();
                self.record(l, pos, seqs.get(l).copied().unwrap_or(0))?.run(&self.gpu)?;
                let t2 = std::time::Instant::now();
                if l < blocks {
                    chosen.push(self.host_experts(l)?);
                }
                self.timing[0] += (t2 - t).as_secs_f64();
                self.timing[1] += t2.elapsed().as_secs_f64();
            }
            self.pos += 1;
            return self.adapt(chosen);
        }
        // Every pass is queued at once, pass l waiting for the host's release of l; the host
        // takes each router's choice as it is published, runs its experts and releases the
        // next pass.
        let base = self.released;
        let t1 = std::time::Instant::now();
        let passes = (0..=blocks)
            .map(|l| self.record(l, pos, seqs.get(l).copied().unwrap_or(0)))
            .collect::<Result<Vec<_>>>()?;
        let t2 = std::time::Instant::now();
        let mut pending = Vec::with_capacity(passes.len());
        let mut result = Ok(());
        // Pass l waits for the host's release of l. Passes are submitted while the host
        // waits for routers (submitting costs about as much as a block's head on the device).
        let mut next = 0;
        let submit = |next: &mut usize, pending: &mut Vec<_>| -> Result<()> {
            let l = *next;
            let waits = [(&self.timeline, base + l as u64)];
            // SAFETY: the buffers are the engine's; every pass is waited for below, after
            // the timeline is released to its end (also on failure).
            let x = unsafe { passes[l].submit(&self.gpu, if l == 0 { &[] } else { &waits }) }?;
            pending.push(x);
            *next += 1;
            Ok(())
        };
        let t = std::time::Instant::now();
        let prep = [(t1 - t0).as_secs_f64(), (t2 - t1).as_secs_f64(), 0.0];
        let mut waits = 0.0;
        for (l, seq) in seqs.iter().enumerate() {
            let w = std::time::Instant::now();
            let started = std::time::Instant::now();
            let mut word = [0f32; 1];
            let ready = loop {
                if next <= l {
                    if let Err(e) = submit(&mut next, &mut pending) {
                        break Err(e);
                    }
                    continue;
                }
                if let Err(e) = self.gpu.read_mapped(&self.h.route, (2 * TOP_K * 4) as u64, &mut word) {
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
                if started.elapsed().as_secs() >= 10 {
                    break Err("gpu_failed");
                }
                std::hint::spin_loop();
            };
            waits += w.elapsed().as_secs_f64();
            match ready.and_then(|()| self.host_experts(l)) {
                Ok(c) => chosen.push(c),
                Err(e) => {
                    result = Err(e);
                    break;
                }
            }
            if let Err(e) = self.timeline.signal(base + l as u64 + 1) {
                result = Err(e);
                break;
            }
        }
        while result.is_ok() && next < passes.len() {
            if let Err(e) = submit(&mut next, &mut pending) {
                result = Err(e);
            }
        }
        let host_time = t.elapsed().as_secs_f64();
        let release = self.timeline.signal(base + blocks as u64);
        let mut waited = Ok(());
        for x in pending {
            if let Err(e) = x.wait() {
                waited = Err(e);
            }
        }
        drop(passes);
        self.released = base + blocks as u64;
        self.timing[1] += host_time;
        self.split[0] += waits;
        for (a, b) in self.prep.iter_mut().zip(prep) {
            *a += b;
        }
        self.split[1] += host_time - waits;
        release?;
        waited?;
        result?;
        self.pos += 1;
        self.adapt(chosen)
    }

    /// The last step's most probable tokens and their logits, the largest first.
    pub fn candidates(&self) -> Result<Vec<(u32, f32)>> {
        let mut raw = vec![0f32; 2 * TOP_CANDIDATES];
        self.gpu.read_mapped(&self.h.logits, 0, &mut raw)?;
        Ok(raw.chunks_exact(2).map(|p| (p[1].to_bits(), p[0])).collect())
    }
}
