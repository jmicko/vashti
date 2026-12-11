//! DeepSeek-OCR's language model (GGUF `deepseek-ocr`, from `kuno svg-import`: Baidu's
//! Unlimited-SVG): DeepSeek-V2 blocks with plain multi-head attention (llama's, NeoX rotary
//! halves, no biases), the first `leading_dense_block_count` blocks a SwiGLU feed-forward and
//! the rest a mixture of experts: a softmax router over all experts, the top k weighted by
//! their probabilities (not renormalized), plus the shared experts on every token. Image
//! features replace the embeddings of the image tokens, in order. Wholly on the device.
use kuno_image::engine::gpu::{Buffer, Gpu, Mapped, bytes_of};

use crate::experts::{Bank, Names};
use crate::model::TOP_CANDIDATES;
use crate::ops::{Ops, Pass};
use crate::quant::{QMat, upload};
use crate::{Gguf, Result};

/// Tokens a forward runs at most.
pub const MAX_BATCH: usize = 512;
/// Token rows the products may write past a batch.
const PAD: usize = 64;
/// Saved points kept.
pub const POINTS: usize = 2;

fn zeros(gpu: &Gpu, n: usize) -> Result<Buffer> {
    upload(gpu, bytes_of(&vec![0f32; n.max(4)]))
}

#[derive(Clone, Debug)]
pub struct Dims {
    pub n: usize,
    pub layers: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// The dense blocks' feed-forward width.
    pub ff: usize,
    /// One expert's width.
    pub eff: usize,
    /// The shared experts' width (all of them stacked).
    pub sff: usize,
    pub experts: usize,
    pub used: usize,
    pub dense: usize,
    pub vocab: usize,
    pub eps: f32,
    pub image_token: u32,
}

impl Dims {
    pub fn read(g: &Gguf) -> Result<Self> {
        let n = g.uint(".embedding_length")?;
        let heads = g.uint(".attention.head_count")?;
        if g.uint(".attention.head_count_kv").unwrap_or(heads) != heads {
            return Err("model_architecture_unsupported");
        }
        let eff = g.uint(".expert_feed_forward_length")?;
        Ok(Self {
            n,
            layers: g.uint(".block_count")?,
            heads,
            head_dim: n / heads,
            ff: g.uint(".feed_forward_length")?,
            eff,
            sff: eff * g.uint(".expert_shared_count")?,
            experts: g.uint(".expert_count")?,
            used: g.uint(".expert_used_count")?,
            dense: g.uint(".leading_dense_block_count")?,
            vocab: g.file.tensor("token_embd.weight").ok_or("model_tensor_missing")?.info().row_count() as usize,
            eps: g.float(".attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            image_token: g.uint(".image_token_id")? as u32,
        })
    }
}

enum Ffn {
    /// gate|up stacked, down.
    Dense { gu: QMat, down: QMat },
    /// Router, the shared experts' gate|up and down, the routed experts.
    Moe { router: QMat, gu: QMat, down: QMat, bank: Bank },
}

struct Block {
    attn_norm: Buffer,
    qkv: QMat,
    o: QMat,
    ffn_norm: Buffer,
    ffn: Ffn,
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
    rl: Buffer,
    route: Buffer,
    egu: Buffer,
    eact: Buffer,
    logits: Buffer,
    part: Buffer,
    top_a: Buffer,
    top_b: Buffer,
}

pub struct DeepseekOcr<'g> {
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
    pos: usize,
    history: Vec<u32>,
    /// The token each cache position holds (u32::MAX: none).
    written: Vec<u32>,
    points: [Option<usize>; POINTS],
    /// The image rows (n each) the prompt's image tokens take, in order, and how many are used.
    image: Vec<f32>,
    image_used: usize,
}

impl<'g> DeepseekOcr<'g> {
    pub fn new(g: &'g Gguf, gpu: Gpu, max_positions: usize) -> Result<Self> {
        let dm = Dims::read(g)?;
        if dm.head_dim * dm.heads != dm.n || dm.head_dim > 256 {
            return Err("model_architecture_unsupported");
        }
        let o = Ops::new(&gpu)?;
        let reader = g.file.positional_reader().map_err(|_| "model_read_failed")?;
        let mat = |names: &[&str]| -> Result<QMat> { QMat::load(&gpu, g, &reader, names) };
        let vec = |name: &str| -> Result<Buffer> { upload(&gpu, bytes_of(&g.vector(name)?)) };
        let cache = (max_positions + PAD) * dm.n / 2;
        let mut blocks = Vec::with_capacity(dm.layers);
        for l in 0..dm.layers {
            let b = |s: &str| format!("blk.{l}.{s}.weight");
            let ffn = if l < dm.dense {
                Ffn::Dense { gu: mat(&[&b("ffn.gate_proj"), &b("ffn.up_proj")])?, down: mat(&[&b("ffn.down_proj")])? }
            } else {
                let names = Names { gate: b("ffn_gate_exps"), up: b("ffn_up_exps"), down: b("ffn_down_exps") };
                Ffn::Moe {
                    router: mat(&[&b("ffn.gate")])?,
                    gu: mat(&[&b("shexp.gate_proj"), &b("shexp.up_proj")])?,
                    down: mat(&[&b("shexp.down_proj")])?,
                    bank: Bank::load(&gpu, g, &names, dm.experts)?,
                }
            };
            blocks.push(Block {
                attn_norm: vec(&b("attn_norm"))?,
                qkv: mat(&[&b("attn.q_proj"), &b("attn.k_proj"), &b("attn.v_proj")])?,
                o: mat(&[&b("attn.o_proj")])?,
                ffn_norm: vec(&b("ffn_norm"))?,
                ffn,
                kc: zeros(&gpu, cache)?,
                vc: zeros(&gpu, cache)?,
            });
        }
        let output = mat(&["output.weight"])?;
        let theta = g.float(".rope.freq_base").unwrap_or(10000.0);
        let half = dm.head_dim / 2;
        let mut table = Vec::with_capacity(max_positions * half * 2);
        for p in 0..max_positions {
            for i in 0..half {
                let freq = theta.powf(-((2 * i) as f32) / dm.head_dim as f32);
                let (s, c) = (p as f32 * freq).sin_cos();
                table.push(c);
                table.push(s);
            }
        }
        let rope = upload(&gpu, bytes_of(&table))?;
        let t = MAX_BATCH + PAD;
        let wide = dm.ff.max(dm.sff);
        let s = Scratch {
            x: zeros(&gpu, t * dm.n)?,
            xn: zeros(&gpu, t * dm.n)?,
            q: zeros(&gpu, t * 3 * dm.n)?,
            att: zeros(&gpu, t * dm.n)?,
            tmp: zeros(&gpu, t * dm.n)?,
            gu: zeros(&gpu, t * 2 * wide)?,
            g: zeros(&gpu, t * wide)?,
            rl: zeros(&gpu, t * dm.experts)?,
            route: zeros(&gpu, t * 2 * dm.used + 8)?,
            egu: zeros(&gpu, t * dm.used * 2 * dm.eff)?,
            eact: zeros(&gpu, t * dm.used * dm.eff)?,
            logits: zeros(&gpu, dm.vocab)?,
            part: zeros(&gpu, dm.heads * max_positions.div_ceil(16) * (dm.head_dim + 2))?,
            top_a: zeros(&gpu, 2 * (dm.vocab / 1024 + 1) * TOP_CANDIDATES)?,
            top_b: zeros(&gpu, 2 * (dm.vocab / 1024 + 1) * TOP_CANDIDATES)?,
        };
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
            pos: 0,
            history: Vec::new(),
            written: vec![u32::MAX; max_positions],
            points: [None; POINTS],
            image: Vec::new(),
            image_used: 0,
            dims: dm,
        })
    }

    /// The rows (n values each) the next prompt's image tokens take, in order.
    pub fn set_image(&mut self, rows: Vec<f32>) -> Result<()> {
        if rows.len() % self.dims.n != 0 {
            return Err("native_image_invalid");
        }
        self.image = rows;
        self.image_used = 0;
        Ok(())
    }

    /// The tokens' embeddings into `emb`: an image token's row the image's next.
    fn embed(&mut self, tokens: &[u32]) -> Result<()> {
        use rayon::prelude::*;
        let n = self.dims.n;
        let it = self.dims.image_token;
        let images = tokens.iter().filter(|&&x| x == it).count();
        if (self.image_used + images) * n > self.image.len() {
            return Err("native_image_tokens_mismatch");
        }
        let view = self.g.file.tensor("token_embd.weight").ok_or("model_tensor_missing")?;
        let info = view.info();
        let rb = info.row_bytes() as usize;
        let dtype = info.dtype();
        let reader = &self.rows;
        let mut rows: Vec<Vec<f32>> = tokens
            .par_iter()
            .map(|&tok| {
                if tok == it {
                    return Ok(Vec::new());
                }
                let mut bytes = vec![0u8; rb];
                reader.read_range_direct(view, tok as u64 * rb as u64, &mut bytes).map_err(|_| "model_read_failed")?;
                let m = crate::Matrix { dtype, rows: 1, cols: n, row_bytes: rb, bytes };
                let mut row = vec![0f32; n];
                m.decode_row(0, &mut row)?;
                Ok(row)
            })
            .collect::<Result<_>>()?;
        for (row, &tok) in rows.iter_mut().zip(tokens) {
            if tok == it {
                *row = self.image[self.image_used * n..][..n].to_vec();
                self.image_used += 1;
            }
        }
        // (A picture's rows are kept only until its tokens are read.)
        if self.image_used * n == self.image.len() {
            self.image = Vec::new();
            self.image_used = 0;
        }
        self.gpu.write_mapped(&self.emb, 0, &rows.concat())
    }

    /// Runs `tokens` (at most MAX_BATCH) at the next positions; `candidates()` then holds the
    /// last token's most probable next tokens.
    pub fn forward(&mut self, tokens: &[u32]) -> Result<()> {
        let t = tokens.len();
        let dm = self.dims.clone();
        if t == 0 || t > MAX_BATCH || self.pos + t > self.max_positions || tokens.iter().any(|&x| x as usize >= dm.vocab) {
            return Err("native_context_exceeded");
        }
        self.embed(tokens)?;
        let (n, hd, pos) = (dm.n, dm.head_dim, self.pos);
        let qr = 3 * n;
        let s = &self.s;
        let mmc = t >= 128 && std::env::var_os("KUNO_LLM_NO_MMC").is_none();
        let mut p = Pass::new(&self.o);
        p.copy(n * t, 1, self.emb.buffer(), 0, 0, &s.x, 0, 0);
        for b in &self.blocks {
            p.label("norm");
            p.rmsnorm(&s.x, 0, n, &s.xn, 0, n, &b.attn_norm, n, t, 0, dm.eps, 1);
            p.label("qkv");
            if !(mmc && p.mm_cm(&b.qkv, &s.xn, &s.q, qr, t)) {
                p.mvt(&b.qkv, &s.xn, 0, n, &s.q, 0, qr, t);
            }
            p.label("rope");
            p.rope_mode(&s.q, 0, qr, &self.rope, dm.heads, hd, hd, pos, t, 0);
            p.indep();
            p.rope_mode(&s.q, n, qr, &self.rope, dm.heads, hd, hd, pos, t, 0);
            p.copy_half(n, t, &s.q, n, qr, &b.kc, pos * n, n);
            p.indep();
            p.copy_half(n, t, &s.q, 2 * n, qr, &b.vc, pos * n, n);
            p.label("attend");
            if t == 1 {
                p.flash_decode_q8(&s.q, &b.kc, &b.vc, &s.part, &s.att, None, None, true, dm.heads, dm.heads, hd, pos + 1, self.max_positions.div_ceil(16));
            } else {
                p.flash_blocked(&s.q, qr, &b.kc, &b.vc, &s.att, n, dm.heads, dm.heads, hd, pos, t, true);
            }
            p.label("o");
            if !(mmc && p.mm_cm(&b.o, &s.att, &s.tmp, n, t)) {
                p.mvt(&b.o, &s.att, 0, n, &s.tmp, 0, n, t);
            }
            p.ew(6, n * t, &s.tmp, 0, &s.tmp, 0, &s.x, 0, 1.0);
            p.label("ffn norm");
            p.rmsnorm(&s.x, 0, n, &s.xn, 0, n, &b.ffn_norm, n, t, 0, dm.eps, 1);
            let (gu, down, ff) = match &b.ffn {
                Ffn::Dense { gu, down } => (gu, down, dm.ff),
                Ffn::Moe { gu, down, .. } => (gu, down, dm.sff),
            };
            if let Ffn::Moe { router, bank, .. } = &b.ffn {
                p.label("router");
                p.mvt(router, &s.xn, 0, n, &s.rl, 0, dm.experts, t);
                p.router(&s.rl, &s.route, dm.experts, dm.used, false, t, 2 * dm.used, 0);
                p.label("experts");
                p.moe_tokens(bank, &s.xn, 0, n, &s.route, 0, 2 * dm.used, &s.egu, &s.eact, &s.tmp, 0, n, dm.used, t, None);
                p.ew(6, n * t, &s.tmp, 0, &s.tmp, 0, &s.x, 0, 1.0);
            }
            p.label("ffn");
            if !(mmc && p.mm_cm(gu, &s.xn, &s.gu, 2 * ff, t)) {
                p.mvt(gu, &s.xn, 0, n, &s.gu, 0, 2 * ff, t);
            }
            p.glu(&s.gu, &s.g, ff, t, 0.0);
            if !(mmc && p.mm_cm(down, &s.g, &s.tmp, n, t)) {
                p.mvt(down, &s.g, 0, ff, &s.tmp, 0, n, t);
            }
            p.ew(6, n * t, &s.tmp, 0, &s.tmp, 0, &s.x, 0, 1.0);
        }
        p.label("output");
        p.rmsnorm(&s.x, (t - 1) * n, n, &s.xn, 0, n, &self.out_norm, n, 1, 0, dm.eps, 1);
        p.mvt(&self.output, &s.xn, 0, n, &s.logits, 0, dm.vocab, 1);
        p.topk(&s.logits, 0, dm.vocab, TOP_CANDIDATES, &s.top_a, &s.top_b, self.cand.buffer(), 0);
        p.run(&self.gpu)?;
        for (i, &x) in tokens.iter().enumerate() {
            self.written[pos + i] = x;
        }
        self.history.extend_from_slice(tokens);
        self.pos += t;
        Ok(())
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

impl crate::model::Model for DeepseekOcr<'_> {
    fn prompt(&mut self, tokens: &[u32]) -> Result<()> {
        DeepseekOcr::prompt(self, tokens)
    }
    fn candidates(&self) -> Result<Vec<(u32, f32)>> {
        DeepseekOcr::candidates(self)
    }
    fn full_logits(&self) -> Result<Vec<f32>> {
        DeepseekOcr::full_logits(self)
    }
    fn speculate(&mut self, x: u32, _drafts: usize, sample: &mut crate::model::Choose) -> Result<Vec<u32>> {
        self.forward(&[x])?;
        Ok(vec![sample(&self.candidates()?)])
    }
    fn draft_limit(&self) -> usize {
        0
    }
    /// The pictures' rows (`svg_vision::SvgVision::encoded`), in order.
    fn set_images(&mut self, images: Vec<crate::vision::Encoded>) -> Result<()> {
        let rows: Vec<f32> = images.into_iter().flat_map(|e| e.rows).collect();
        self.set_image(rows)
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
    fn holds(&self, tokens: &[u32]) -> bool {
        tokens.len() <= self.written.len() && self.written[..tokens.len()] == *tokens
    }
    fn point(&self, k: usize) -> Option<usize> {
        self.points.get(k).copied().flatten()
    }
    /// A point is only a length: the caches are position-indexed.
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
    fn reset(&mut self) -> Result<()> {
        self.pos = 0;
        self.history.clear();
        self.image = Vec::new();
        self.image_used = 0;
        Ok(())
    }
    fn forget_points(&mut self) {
        self.points = [None; POINTS];
    }
    fn scrub(&mut self) -> Result<()> {
        let mut bufs: Vec<&Buffer> = self.blocks.iter().flat_map(|b| [&b.kc, &b.vc]).collect();
        bufs.extend([&self.s.x, &self.s.xn, &self.s.q, &self.s.att]);
        self.gpu.zero(&bufs)?;
        self.image.iter_mut().for_each(|v| *v = 0.0);
        self.written.iter_mut().for_each(|w| *w = u32::MAX);
        self.history.iter_mut().for_each(|t| *t = 0);
        self.forget_points();
        crate::model::Model::reset(self)
    }
}
