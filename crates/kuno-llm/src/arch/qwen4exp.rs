//! `qwen4exp` (Qwen3.8 Flash Next): four residual streams joined by low-rank gated
//! hyper-connections; three of every four blocks a gated delta rule (GDN), the fourth sparse
//! attention (QSA: blocks of keys chosen by an indexer, all of them up to its budget); every
//! block a mixture of 512 experts (10 chosen) plus a gated shared expert; block 1 adds a
//! hashed n-gram embedding (PLE). The reference is kuno-text's `model::Qwen4Exp`.
use kuno_image::engine::gpu::{Buffer, Gpu, Mapped, bytes_of};
use kuno_text::ops::{PleHashConfig, PleTokenHistory};

use crate::ops::{Ops, Pass};
use crate::quant::{QMat, upload};
use crate::{Gguf, Matrix, Result};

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

struct Hc {
    norm: Buffer,
    down: QMat,
    up: QMat,
    inject: Option<QMat>,
}

enum Mixer {
    Gdn {
        qkv: QMat,
        gate: QMat,
        alpha: QMat,
        beta: QMat,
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

/// A routed expert's three weights in host memory: gate and up [ff][d], down [d][ff].
struct HostExpert {
    gate: Matrix,
    up: Matrix,
    down: Matrix,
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
    pk: Buffer,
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
    /// Per block the routed experts, read on first use (host memory).
    experts: Vec<Vec<std::sync::OnceLock<HostExpert>>>,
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
            Ok(Hc {
                norm: vecb(&format!("{base}_norm.weight"))?,
                down: mat(&format!("{base}_down.weight"))?,
                up: mat(&format!("{base}_up.weight"))?,
                inject: if inject { Some(mat(&format!("{base}_inject.weight"))?) } else { None },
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
                    alpha: mat(&format!("{b}ssm_alpha.weight"))?,
                    beta: mat(&format!("{b}ssm_beta.weight"))?,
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
            low: zeros(&gpu, LR)?,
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
            pk: zeros(&gpu, HC * D)?,
            pv: zeros(&gpu, D)?,
            logits_attn: zeros(&gpu, QH * max_positions)?,
        };
        let h = Host {
            emb: gpu.mapped((HC * D * 4) as u64)?,
            ple: gpu.mapped((D * 4) as u64)?,
            xh: gpu.mapped((D * 4) as u64)?,
            route: gpu.mapped((2 * TOP_K * 4) as u64)?,
            eh: gpu.mapped((D * 4) as u64)?,
            logits: gpu.mapped((vocab * 4) as u64)?,
        };
        let experts = (0..blocks)
            .map(|_| (0..EXPERTS).map(|_| std::sync::OnceLock::new()).collect())
            .collect();
        Ok(Self {
            out_hc: hc("output_hc", false)?,
            output: mat("output.weight")?,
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
            experts,
        })
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    fn expert(&self, l: usize, e: usize) -> Result<&HostExpert> {
        let cell = &self.experts[l][e];
        if let Some(x) = cell.get() {
            return Ok(x);
        }
        let b = format!("blk.{l}.");
        let ex = HostExpert {
            gate: self.g.rows(&format!("{b}ffn_gate_exps.weight"), e * FF, FF)?,
            up: self.g.rows(&format!("{b}ffn_up_exps.weight"), e * FF, FF)?,
            down: self.g.rows(&format!("{b}ffn_down_exps.weight"), e * D, D)?,
        };
        Ok(cell.get_or_init(|| ex))
    }

    /// The host's routed experts of block `l` for the FFN input in `xh`, into `eh`.
    fn host_experts(&self, l: usize) -> Result<()> {
        use rayon::prelude::*;
        let mut x = vec![0f32; D];
        self.gpu.read_mapped(&self.h.xh, 0, &mut x)?;
        let mut route = vec![0f32; 2 * TOP_K];
        self.gpu.read_mapped(&self.h.route, 0, &mut route)?;
        let chosen: Vec<(usize, f32)> = (0..TOP_K)
            .map(|k| (route[k].to_bits() as usize, route[TOP_K + k]))
            .collect();
        if chosen.iter().any(|(e, _)| *e >= EXPERTS) {
            return Err("router_failed");
        }
        let ex: Vec<&HostExpert> = chosen
            .iter()
            .map(|(e, _)| self.expert(l, *e))
            .collect::<Result<_>>()?;
        let outs: Vec<Vec<f32>> = ex
            .par_iter()
            .map(|ex| {
                let g = ex.gate.matvec(&x);
                let u = ex.up.matvec(&x);
                let act: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                    .collect();
                ex.down.matvec(&act)
            })
            .collect();
        let mut sum = vec![0f32; D];
        for ((_, w), o) in chosen.iter().zip(&outs) {
            for (s, v) in sum.iter_mut().zip(o) {
                *s += w * v;
            }
        }
        self.gpu.write_mapped(&self.h.eh, 0, &sum)
    }

    /// Records hyper-connection `hc`'s read of the streams into `s.x` (and its injection
    /// weights at `inj[i_off..]`).
    fn hc_read<'a>(&'a self, p: &mut Pass<'a>, hc: &'a Hc, i_off: usize) {
        let s = &self.s;
        p.rmsnorm(&s.res, 0, D, &s.norm, 0, D, &hc.norm, D, HC, 1, EPS, 1.0);
        p.mv(&hc.down, 0, &s.norm, 0, &s.low, 0, false);
        p.ew(0, LR, &s.low, 0, &s.low, 0, &s.low2, 0, 1.0 / HC as f32);
        p.mv(&hc.up, 0, &s.low2, 0, &s.up, 0, false);
        p.hcmix(&s.norm, &s.up, &s.x, D, HC);
        if let Some(inj) = &hc.inject {
            p.mv(inj, 0, &s.norm, 0, &s.inj, i_off, false);
        }
    }

    /// Runs `token` at the next position; the logits are then in `logits()`.
    pub fn step(&mut self, token: u32) -> Result<()> {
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
        let s = &self.s;
        let blocks = self.layers.len();
        for l in 0..=blocks {
            let mut p = Pass::new(&self.o);
            if l == 0 {
                p.copy(HC * D, self.h.emb.buffer(), 0, &s.res, 0);
            } else {
                // The previous block's FFN: host experts + gated shared expert.
                p.copy(D, self.h.eh.buffer(), 0, &s.ffn, 0);
                p.ew(3, D, &s.shared, 0, &s.scal, 0, &s.ffn, 0, 0.0);
                p.hccomb(&s.res, &s.ffn, &s.inj, HC, D, HC);
            }
            if l == blocks {
                self.hc_read(&mut p, &self.out_hc, 0);
                p.mv(&self.output, 0, &s.x, 0, self.h.logits.buffer(), 0, false);
                p.run(&self.gpu)?;
                break;
            }
            let layer = &self.layers[l];
            if l == 1 {
                let pl = &self.ple;
                p.mv(&pl.key, 0, self.h.ple.buffer(), 0, &s.pk, 0, false);
                p.mv(&pl.value, 0, self.h.ple.buffer(), 0, &s.pv, 0, false);
                p.ple(&s.res, &s.pk, &s.pv, &pl.prm, &pl.conv, &pl.hist, D, HC, CONV, PLE_DILATION, EPS);
            }
            self.hc_read(&mut p, &layer.attn, 0);
            match &layer.mixer {
                Mixer::Gdn { qkv, gate, alpha, beta, conv, prm, out, hist, state } => {
                    p.mv(qkv, 0, &s.x, 0, &s.a, 0, false);
                    p.mv(gate, 0, &s.x, 0, &s.c, 0, false);
                    p.mv(alpha, 0, &s.x, 0, &s.ab, 0, false);
                    p.mv(beta, 0, &s.x, 0, &s.ab, GV, false);
                    p.conv(&s.a, &s.b, conv, hist, 2 * GK * GD + GV * GD, CONV, 1, true);
                    p.gdn(&s.b, &s.ab, prm, &s.c, state, &s.d, GV, GK, EPS);
                    p.mv(out, 0, &s.d, 0, &s.blk, 0, false);
                }
                Mixer::Qsa { q, k, v, qn, kn, ik, out, kc, vc, ikeys } => {
                    let n = pos + 1;
                    if n > BUDGET {
                        return Err("native_context_exceeded");
                    }
                    p.mv(q, 0, &s.x, 0, &s.a, 0, false);
                    p.rmsnorm(&s.a, 0, 2 * HD, &s.b, 0, HD, qn, HD, QH, 0, EPS, 1.0);
                    p.mv(k, 0, &s.x, 0, &s.c, 0, false);
                    p.rmsnorm(&s.c, 0, HD, kc, pos * KVH * HD, HD, kn, HD, KVH, 0, EPS, 1.0);
                    p.mv(v, 0, &s.x, 0, vc, pos * KVH * HD, false);
                    p.mv(ik, 0, &s.x, 0, ikeys, pos * ID, false);
                    p.rope(&s.b, 0, &self.rope, QH, HD, ROT, pos);
                    p.rope(kc, pos * KVH * HD, &self.rope, KVH, HD, ROT, pos);
                    p.attention(&s.b, kc, vc, &s.logits_attn, self.max_positions, &s.d, &s.a, HD, 2 * HD, None, QH, KVH, HD, n);
                    p.mv(out, 0, &s.d, 0, &s.blk, 0, false);
                    let _ = (IH, ID);
                }
            }
            p.hccomb(&s.res, &s.blk, &s.inj, 0, D, HC);
            self.hc_read(&mut p, &layer.ffn, HC);
            p.mv(&layer.router, 0, &s.x, 0, &s.rl, 0, false);
            p.router(&s.rl, self.h.route.buffer(), EXPERTS, TOP_K, true);
            p.mv(&layer.sh_gate, 0, &s.x, 0, &s.sg, 0, false);
            p.mv(&layer.sh_up, 0, &s.x, 0, &s.su, 0, false);
            p.ew(1, FF, &s.sg, 0, &s.su, 0, &s.sa, 0, 0.0);
            p.mv(&layer.sh_down, 0, &s.sa, 0, &s.shared, 0, false);
            p.mv(&layer.sh_inp, 0, &s.x, 0, &s.scal, 0, false);
            p.copy(D, &s.x, 0, self.h.xh.buffer(), 0);
            p.run(&self.gpu)?;
            self.host_experts(l)?;
        }
        self.pos += 1;
        Ok(())
    }

    /// The last step's logits.
    pub fn logits(&self) -> Result<Vec<f32>> {
        let mut out = vec![0f32; self.vocab];
        self.gpu.read_mapped(&self.h.logits, 0, &mut out)?;
        Ok(out)
    }
}
