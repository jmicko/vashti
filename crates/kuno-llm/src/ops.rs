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
    pub router: Kernel,
    pub word: Kernel,
    pub ple: Kernel,
    pub qmoe: Kernel,
    pub qmoeb: Kernel,
    pub ksum: Kernel,
    pub glu: Kernel,
    pub topk: Kernel,
    pub hcup: Kernel,
    pub ffncomb: Kernel,
    pub copyw: Kernel,
}

impl Ops {
    pub fn new(gpu: &Gpu) -> Result<Self> {
        let k = |spv: &[u8], b, c| gpu.kernel(spv, b, c, None);
        let lanes = Some(gpu.subgroup().unwrap_or(32).clamp(8, 128));
        Ok(Self {
            q: quant::Kernels::new(gpu)?,
            rmsnorm: k(include_bytes!("../shaders/rmsnorm.spv"), 3, 10)?,
            ew: k(include_bytes!("../shaders/ew.spv"), 3, 6)?,
            hcmix: k(include_bytes!("../shaders/hcmix.spv"), 3, 4)?,
            hccomb: k(include_bytes!("../shaders/hccomb.spv"), 3, 7)?,
            conv: k(include_bytes!("../shaders/conv.spv"), 4, 8)?,
            gdn: k(include_bytes!("../shaders/gdn.spv"), 6, 8)?,
            rope: k(include_bytes!("../shaders/rope.spv"), 2, 7)?,
            copy: k(include_bytes!("../shaders/copy.spv"), 2, 6)?,
            flash: k(include_bytes!("../shaders/flash.spv"), 5, 10)?,
            router: k(include_bytes!("../shaders/router.spv"), 2, 7)?,
            word: k(include_bytes!("../shaders/word.spv"), 1, 2)?,
            ple: k(include_bytes!("../shaders/ple.spv"), 6, 6)?,
            qmoe: gpu.kernel(include_bytes!("../shaders/qmoe.spv"), 6, 9, lanes)?,
            qmoeb: gpu.kernel(include_bytes!("../shaders/qmoeb.spv"), 5, 12, lanes)?,
            ksum: k(include_bytes!("../shaders/ksum.spv"), 4, 4)?,
            glu: k(include_bytes!("../shaders/glu.spv"), 2, 2)?,
            topk: k(include_bytes!("../shaders/topk.spv"), 2, 5)?,
            hcup: gpu.kernel(include_bytes!("../shaders/hcup.spv"), 5, 6, lanes)?,
            ffncomb: k(include_bytes!("../shaders/ffncomb.spv"), 6, 5)?,
            copyw: k(include_bytes!("../shaders/copyw.spv"), 2, 3)?,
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
        let (steps, independent) = self.steps();
        // SAFETY: as the caller guarantees.
        unsafe { gpu.pass_sync(false, &steps, &independent, waits, &[]) }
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
    fn push(&mut self, kernel: &'a Kernel, buffers: Vec<&'a Buffer>, constants: Vec<u32>, groups: [u32; 3]) {
        let label = self.label;
        self.ops.push(Op { label, independent: false, kernel, buffers, constants, groups });
    }
    /// y[y_off..] (+)= m (expert `e`) . x[x_off..], one token.
    pub fn mv(&mut self, m: &'a QMat, e: usize, x: &'a Buffer, x_off: usize, y: &'a Buffer, y_off: usize, add: bool) {
        let c = m.constants(e, x_off, y_off, add);
        let per = self.o.q.rows_per_group(&c);
        self.push(&self.o.q.qmv, vec![&m.buffer, x, y, &self.o.q.tables], c.to_vec(), groups(m.rows, per));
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
    /// `mv` for `tokens` inputs (rows `xs` floats apart) into rows `ys` apart.
    #[allow(clippy::too_many_arguments)]
    pub fn mvt(&mut self, m: &'a QMat, x: &'a Buffer, x_off: usize, xs: usize, y: &'a Buffer, y_off: usize, ys: usize, tokens: usize) {
        if tokens == 1 {
            return self.mv(m, 0, x, x_off, y, y_off, false);
        }
        // Cooperative matrices for whole 128-row tiles and batches worth it, when the padded
        // token rows fit the output.
        let padded = (y_off + tokens.next_multiple_of(8) * ys) * 4;
        if let Some(k) = &self.o.q.qmmc
            && tokens >= 16
            && m.rows.is_multiple_of(128)
            && padded as u64 <= y.bytes()
        {
            let c = [m.rows as u32, m.cols as u32, m.kind, x_off as u32, y_off as u32, 0, tokens as u32, xs as u32, ys as u32];
            self.push(k, vec![&m.buffer, x, y, &self.o.q.tables], c.to_vec(), [(m.rows / 128) as u32, tokens.div_ceil(64) as u32, 1]);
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
    pub fn conv(&mut self, x: &'a Buffer, y: &'a Buffer, w: &'a Buffer, hist: &'a Buffer, channels: usize, kernel: usize, dilation: usize, silu: bool, tokens: usize, stride: usize) {
        self.push(
            &self.o.conv,
            vec![x, y, w, hist],
            vec![channels as u32, kernel as u32, dilation as u32, silu as u32, 0, 0, tokens as u32, stride as u32],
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
    ) {
        self.push(
            &self.o.gdn,
            vec![u, ab, prm, z, state, o],
            vec![heads as u32, key_heads as u32, f(eps), 0, tokens as u32, strides[0] as u32, strides[1] as u32, strides[2] as u32],
            [heads as u32, 1, 1],
        );
    }
    /// Rotary embedding of `tokens` rows (xs apart) at positions pos, pos + 1, ...
    #[allow(clippy::too_many_arguments)]
    pub fn rope(&mut self, x: &'a Buffer, x_off: usize, xs: usize, table: &'a Buffer, heads: usize, head_dim: usize, rot: usize, pos: usize, tokens: usize) {
        self.push(
            &self.o.rope,
            vec![x, table],
            vec![heads as u32, head_dim as u32, rot as u32, x_off as u32, pos as u32, tokens as u32, xs as u32],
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
        self.push(
            &self.o.flash,
            vec![q, k, v, out, gate],
            vec![
                heads as u32,
                kv_heads as u32,
                dim as u32,
                base as u32,
                f(1.0 / (dim as f32).sqrt()),
                q_stride as u32,
                o_stride as u32,
                gate_at[1] as u32,
                gate_at[0] as u32,
                gate_at[2] as u32,
            ],
            [heads as u32, tokens as u32, 1],
        );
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
    /// dst[dst_off..][..n] = src[src_off..][..n] in words.
    pub fn copyw(&mut self, n: usize, src: &'a Buffer, src_off: usize, dst: &'a Buffer, dst_off: usize) {
        self.push(&self.o.copyw, vec![src, dst], vec![n as u32, src_off as u32, dst_off as u32], groups(n, 256));
    }
    /// Writes `value` at word `at` of `out` after the steps before (the host polls it).
    pub fn word(&mut self, out: &'a Buffer, at: usize, value: u32) {
        self.push(&self.o.word, vec![out], vec![at as u32, value], [1, 1, 1]);
    }
    #[allow(clippy::too_many_arguments)]
    pub fn ple(&mut self, res: &'a Buffer, key: &'a Buffer, value: &'a Buffer, prm: &'a Buffer, cw: &'a Buffer, hist: &'a Buffer, width: usize, streams: usize, kernel: usize, dilation: usize, eps: f32, tokens: usize) {
        self.push(
            &self.o.ple,
            vec![res, key, value, prm, cw, hist],
            vec![width as u32, streams as u32, kernel as u32, dilation as u32, f(eps), tokens as u32],
            [streams as u32, 1, 1],
        );
    }
    /// The device's experts of a bank for one token (qmoe.comp, the route read on the
    /// device): gate|up into `gu`, SwiGLU into `act`, the weighted down sum into `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn moe(&mut self, bank: &'a crate::experts::Bank, x: &'a Buffer, route: &'a Buffer, gu: &'a Buffer, act: &'a Buffer, y: &'a Buffer, used: usize) {
        let Some(w) = &bank.w else {
            return self.ew(9, bank.d, act, 0, act, 0, y, 0, 0.0);
        };
        let per = 128 / self.o.q.lanes as usize;
        let b = vec![w, x, gu, &self.o.q.tables, route, &bank.slots];
        self.push(&self.o.qmoe, b, bank.constants(0, used).to_vec(), [(2 * bank.ff).div_ceil(per) as u32, used as u32, 1]);
        self.push(&self.o.glu, vec![gu, act], vec![bank.ff as u32, used as u32], groups(bank.ff * used, 256));
        let b = vec![w, act, y, &self.o.q.tables, route, &bank.slots];
        self.push(&self.o.qmoe, b, bank.constants(1, used).to_vec(), [bank.d.div_ceil(per) as u32, 1, 1]);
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
            v
        };
        let g = groups_max.min(256) as u32;
        self.push(&self.o.qmoeb, vec![w, x, gu, &self.o.q.tables, ent], c(0), [(2 * bank.ff).div_ceil(per) as u32, g, 1]);
        self.push(&self.o.glu, vec![gu, act], vec![bank.ff as u32, (used * tokens) as u32], groups(bank.ff * used * tokens, 256));
        self.push(&self.o.qmoeb, vec![w, act, part, &self.o.q.tables, ent], c(1), [bank.d.div_ceil(per) as u32, g, 1]);
        self.push(
            &self.o.ksum,
            vec![part, eg, route, &bank.slots],
            vec![bank.d as u32, used as u32, tokens as u32, rs as u32],
            groups(bank.d * tokens, 256),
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
