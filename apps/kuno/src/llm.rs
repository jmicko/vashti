//! The worker of Kuno's own language-model engine (`kuno-llm`), for every architecture it
//! runs (the model file says which): the native text model (qwen4exp, Qwen3.8 Flash Next:
//! the enrolled settings file, its shards and MTP sidecar) and GLM 5.3 Flash (glm5-next: a
//! directory of shards). The native text pipe (KNT2/KNT3 requests, KNR2 frames). Resumes
//! token-exactly: the live state when the request extends it, else the longest saved point
//! it extends, else the start. Speculates with the model's draft block where it pays.
use crate::native_protocol as wire;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use zeroize::Zeroizing;

use kuno_llm::arch::glm5next::Glm;
use kuno_llm::arch::qwen4exp::{POINTS, Qwen4Exp};
use kuno_llm::sample::{First, Sampler};

/// An architecture's engine (the serving calls they share).
enum Engine<'g> {
    Qwen(Qwen4Exp<'g>),
    Glm(Glm<'g>),
}

macro_rules! each {
    ($e:expr, $m:ident ( $($a:expr),* )) => {
        match $e {
            Engine::Qwen(x) => x.$m($($a),*),
            Engine::Glm(x) => x.$m($($a),*),
        }
    };
}

impl Engine<'_> {
    fn sequence(&self) -> &[u32] {
        each!(self, sequence())
    }
    fn position(&self) -> usize {
        each!(self, position())
    }
    fn holds(&self, t: &[u32]) -> bool {
        each!(self, holds(t))
    }
    fn point(&self, k: usize) -> Option<usize> {
        each!(self, point(k))
    }
    fn rewind(&mut self, k: usize) -> Result<bool, &'static str> {
        each!(self, rewind(k))
    }
    fn reset(&mut self) -> Result<(), &'static str> {
        each!(self, reset())
    }
    fn forget_points(&mut self) {
        each!(self, forget_points())
    }
    /// Drafts a step takes: Qwen's MTP block pays; GLM's verifications read too many more of
    /// its host-memory experts to (KUNO_LLM_SPEC turns its draft block on).
    fn drafts(&self) -> usize {
        match self {
            Engine::Qwen(_) => kuno_llm::arch::qwen4exp::DRAFTS,
            Engine::Glm(_) => kuno_llm::arch::glm5next::DRAFTS,
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn decode(&mut self, feed: &[u32], count: usize, drafts: usize, sampler: &mut Sampler, save: Option<usize>, first: First, emit: &mut dyn FnMut(u32) -> bool) -> Result<(), &'static str> {
        each!(self, decode(feed, count, drafts, sampler, save, first, emit))
    }
}

/// The model's files: a settings file (the native text model's: shards, MTP sidecar), or a
/// directory of shards.
fn sources(path: &str) -> Result<(Vec<PathBuf>, Option<PathBuf>), &'static str> {
    let p = std::path::Path::new(path);
    if p.is_dir() {
        let mut shards: Vec<PathBuf> = std::fs::read_dir(p)
            .map_err(|_| "native_load_failed")?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "gguf"))
            .collect();
        shards.sort();
        return Ok((shards, None));
    }
    settings(path)
}

/// Opens the engine the model's architecture takes.
fn open_engine<'g>(model: &'g kuno_llm::Gguf, gpu: kuno_image::engine::gpu::Gpu, positions: usize, mtp: Option<&kuno_llm::Gguf>) -> Result<Engine<'g>, &'static str> {
    match model.arch.as_str() {
        "qwen4exp" => Qwen4Exp::with_mtp(model, gpu, positions, mtp, None).map(Engine::Qwen),
        "glm5-next" => Glm::new(model, gpu, positions).map(Engine::Glm),
        _ => Err("model_architecture_unsupported"),
    }
}

/// Positions beyond the request's context the engine keeps (a verification's drafts).
const SLACK: usize = 8;
/// The context the worker is made for when the launch names none.
pub const CONTEXT: usize = 32768;

fn respond(output: &mut impl Write, kind: u8, bytes: &[u8]) -> Result<(), &'static str> {
    wire::write_response(output, kind, bytes).map_err(|_| "llm_worker_output_failed")
}

fn engine_error(code: &'static str, otherwise: &'static str) -> &'static str {
    if code == "host_memory_low" { "native_memory_busy" } else { otherwise }
}

/// The settings' model files: shards and the MTP sidecar (paths; their identities were
/// verified at enrollment).
fn settings(path: &str) -> Result<(Vec<PathBuf>, Option<PathBuf>), &'static str> {
    let text = std::fs::read_to_string(path).map_err(|_| "native_load_failed")?;
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|_| "native_load_failed")?;
    let shards = v["shards"]
        .as_array()
        .ok_or("native_load_failed")?
        .iter()
        .map(|s| s["path"].as_str().map(PathBuf::from).ok_or("native_load_failed"))
        .collect::<Result<Vec<_>, _>>()?;
    let mtp = v["mtp"]["path"].as_str().map(PathBuf::from);
    Ok((shards, mtp))
}

/// The compiled-kernel cache beside the executable (code only; filled at installation by
/// `kuno llm-cache-fill`, read-only to workers).
fn code_cache() -> Option<PathBuf> {
    Some(std::env::current_exe().ok()?.parent()?.join("code-cache").join("kuno-llm.vkcache"))
}

/// Largest cache read.
const CACHE_MAX: u64 = 512 << 20;

/// `kuno llm-cache-fill <source> <pci> <output>`: makes every kernel of the engine for the
/// model and device and writes the pipeline cache to `output`, adding to what it holds (one
/// fill per model; code only; the only writable place is the output's directory).
pub fn fill_cache() -> Result<(), &'static str> {
    crate::image_privacy::protect_process()?;
    let mut args = std::env::args().skip(2);
    let settings_path = args.next().ok_or("missing_llm_settings")?;
    let pci = args.next().ok_or("missing_llm_device")?;
    let out = PathBuf::from(args.next().ok_or("missing_cache_output")?);
    if args.next().is_some() || !out.is_absolute() {
        return Err("unknown_argument");
    }
    let dir = out.parent().ok_or("missing_cache_output")?.to_path_buf();
    crate::image_privacy::restrict_filesystem_with_writable(Some(&dir))?;
    let (shards, mtp) = sources(&settings_path)?;
    let model = kuno_llm::Gguf::open(&shards).map_err(|_| "native_load_failed")?;
    let mtp = match mtp {
        Some(p) => Some(kuno_llm::Gguf::open(&[p]).map_err(|_| "native_load_failed")?),
        None => None,
    };
    let gpu = kuno_image::engine::gpu::Gpu::open_copy(kuno_image::engine::gpu::Select::Pci(pci)).map_err(|_| "native_gpu_memory_busy")?;
    // Seeded with the cache already there: a fill per model adds to it (one file for all).
    let old = std::fs::read(&out).unwrap_or_default();
    gpu.seed_pipeline_cache(&old)?;
    let engine = open_engine(&model, gpu.clone(), 64, mtp.as_ref())?;
    drop(engine);
    let data = gpu.pipeline_cache_data()?;
    let tmp = dir.join(".kuno-llm.vkcache.tmp");
    std::fs::write(&tmp, &data).map_err(|_| "cache_write_failed")?;
    std::fs::rename(&tmp, &out).map_err(|_| "cache_write_failed")?;
    Ok(())
}

/// `kuno llm-worker <source> <pci> <context>`: serves requests until stdin closes.
pub fn run_worker() -> Result<(), &'static str> {
    crate::image_privacy::protect_process()?;
    crate::image_privacy::require_no_swap()?;
    crate::image_privacy::restrict_filesystem()?;
    let mut args = std::env::args().skip(2);
    let settings_path = args.next().ok_or("missing_llm_settings")?;
    let pci = args.next().ok_or("missing_llm_device")?;
    let context: usize = args.next().and_then(|c| c.parse().ok()).unwrap_or(CONTEXT);
    if args.next().is_some() {
        return Err("unknown_argument");
    }
    kuno_audio::use_physical_cores();
    let mut input = std::io::stdin().lock();
    let mut output = std::io::stdout().lock();
    let opened = (|| {
        let (shards, mtp) = sources(&settings_path)?;
        let model = kuno_llm::Gguf::open(&shards).map_err(|_| "native_load_failed")?;
        let mtp = match mtp {
            Some(p) => Some(kuno_llm::Gguf::open(&[p]).map_err(|_| "native_load_failed")?),
            None => None,
        };
        let tokenizer = kuno_text::Qwen35Tokenizer::from_gguf(&model.file, kuno_text::TokenizerLimits::default())
            .map_err(|_| "native_load_failed")?;
        Ok::<_, &'static str>((model, mtp, tokenizer))
    })();
    let (model, mtp, tokenizer) = match opened {
        Ok(v) => v,
        Err(code) => {
            respond(&mut output, wire::ERROR, code.as_bytes())?;
            return Err(code);
        }
    };
    let gpu = kuno_image::engine::gpu::Gpu::open_copy(kuno_image::engine::gpu::Select::Pci(pci.clone()));
    let engine = gpu
        .map_err(|_| "native_gpu_memory_busy")
        .and_then(|gpu| {
            // Compiled kernels from the installed cache, when there is one.
            if let Some(data) = code_cache()
                .and_then(|p| std::fs::File::open(p).ok())
                .and_then(|f| {
                    use std::io::Read;
                    let mut d = Vec::new();
                    f.take(CACHE_MAX).read_to_end(&mut d).ok().map(|_| d)
                })
            {
                let _ = gpu.seed_pipeline_cache(&data);
            }
            Ok(gpu)
        })
        .and_then(|gpu| open_engine(&model, gpu, context + SLACK, mtp.as_ref()).map_err(|e| engine_error(e, "native_load_failed")));
    let mut engine = match engine {
        Ok(e) => e,
        Err(code) => {
            respond(&mut output, wire::ERROR, code.as_bytes())?;
            return Err(code);
        }
    };
    // The tokens that end a reply (those the vocabulary has): end of text, the end of a
    // turn or the next one, a tool result.
    let mut stops = vec![tokenizer.eos_token_id()];
    for marker in ["<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|user|>", "<|observation|>"] {
        if let Ok(ids) = tokenizer.encode(marker, true)
            && ids.len() == 1
            && !stops.contains(&ids[0])
        {
            stops.push(ids[0]);
        }
    }
    respond(&mut output, wire::READY, &[])?;
    let mut saved = Saved::default();
    loop {
        let request = match wire::read_request(&mut input) {
            Ok(Some(r)) => r,
            Ok(None) => return Ok(()),
            Err(_) => return Err("native_request_invalid"),
        };
        serve(&mut engine, &tokenizer, &stops, context, request, &mut saved, &mut output)?;
    }
}

/// One request: text frames as tokens are decided, then DONE (or REJECTED before running).
/// An engine failure ends the worker (its state is then unknown).
fn serve(
    engine: &mut Engine,
    tokenizer: &kuno_text::Qwen35Tokenizer,
    stops: &[u32],
    context: usize,
    request: wire::Generate,
    saved: &mut Saved,
    output: &mut impl Write,
) -> Result<(), &'static str> {
    let started = Instant::now();
    let done = |output: &mut dyn Write, m: [u64; 6]| {
        let mut b = Vec::with_capacity(33);
        b.extend_from_slice(&(m[0] as u32).to_le_bytes());
        b.extend_from_slice(&(m[1] as u32).to_le_bytes());
        for v in &m[2..5] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.push(m[5] as u8);
        let mut output = output;
        wire::write_response(&mut output, wire::DONE, &b).map_err(|_| "llm_worker_output_failed")
    };
    let failed = |output: &mut dyn Write, code: &'static str| -> Result<(), &'static str> {
        let mut output = output;
        let _ = wire::write_response(&mut output, wire::ERROR, code.as_bytes());
        Err(code)
    };
    if request.prompt.is_empty() {
        // A preload: the engine is loaded already.
        let ns = started.elapsed().as_nanos() as u64;
        return done(output, [0, 0, ns, 0, 0, 0]);
    }
    let Ok(text) = std::str::from_utf8(&request.prompt) else {
        return respond(output, wire::REJECTED, b"native_request_invalid");
    };
    let mut tokens = match tokenizer.encode(text, true) {
        Ok(t) => Zeroizing::new(t),
        Err(_) => return respond(output, wire::REJECTED, b"native_request_invalid"),
    };
    // A continuation heals its last token (cut mid-word): dropped, and the first token decided
    // among those whose text starts with it; that much of its text is the client's already.
    let mut heal: Option<Vec<u8>> = None;
    let mut healing: Vec<u32> = Vec::new();
    if request.continuation
        && tokens.len() > 1
        && let Some(&last) = tokens.last()
        && !tokenizer.is_special(last)
        && let Ok(bytes) = tokenizer.token_bytes(last)
    {
        let bytes = bytes.to_vec();
        healing = (0..tokenizer.vocabulary_len() as u32)
            .filter(|&v| tokenizer.token_bytes(v).is_ok_and(|b| b.starts_with(&bytes)) && !tokenizer.is_special(v))
            .collect();
        tokens.pop();
        heal = Some(bytes);
    }
    let limit = (request.context as usize).min(context);
    if tokens.is_empty() || tokens.len() + request.outputs as usize > limit {
        return respond(output, wire::REJECTED, b"native_context_exceeded");
    }
    // Where the request starts, checked token for token (state holding more than the request,
    // a reply edited shorter, is never continued): the live state when the request extends it
    // exactly, else the longest saved point it extends that the caches still hold, else 0.
    let live = engine.sequence().to_vec();
    let mut used = None;
    let from = if !live.is_empty() && tokens.len() > live.len() && tokens.starts_with(&live) {
        live.len()
    } else if let Some(slot) = saved.best(engine, &tokens) {
        match engine.rewind(slot) {
            Ok(true) => {
                used = Some(slot);
                saved.touch(slot);
                engine.position()
            }
            Ok(false) => 0,
            Err(_) => return failed(output, "native_worker_failed"),
        }
    } else {
        0
    };
    if from == 0 {
        saved.clear();
        engine.forget_points();
        if engine.reset().is_err() {
            return failed(output, "native_worker_failed");
        }
    }
    let slot = saved.slot_for(&tokens, used);
    let feed = tokens[from..].to_vec();
    let read = feed.len() as u64;
    let load_ns = started.elapsed().as_nanos() as u64;
    let mut sampler = Sampler::new(request.seed, request.temperature, request.top_k.max(0) as usize, request.top_p, request.min_p);
    let mut decoder = tokenizer.stream_decoder();
    if let Some(h) = &heal {
        let _ = decoder.push_bytes(h).map(Zeroizing::new);
    }
    let mut first: Option<Instant> = None;
    let mut outputs = 0u64;
    let mut eos = false;
    let mut broken: Option<&'static str> = None;
    let prefill = Instant::now();
    let constraint = if heal.is_some() {
        First::Only(&healing)
    } else if request.continuation {
        First::Not(stops)
    } else {
        First::Any
    };
    let drafts = engine.drafts();
    let result = engine.decode(&feed, request.outputs as usize, drafts, &mut sampler, Some(slot), constraint, &mut |token| {
        first.get_or_insert_with(Instant::now);
        if stops.contains(&token) {
            eos = true;
            return false;
        }
        outputs += 1;
        let healed = std::mem::take(&mut heal);
        let piece = match tokenizer
            .token_bytes(token)
            .map(|b| match &healed {
                Some(h) if b.starts_with(h) => &b[h.len()..],
                _ => b,
            })
            .and_then(|b| decoder.push_bytes(b))
        {
            Ok(p) => Zeroizing::new(p),
            Err(_) => {
                broken = Some("native_worker_failed");
                return false;
            }
        };
        for part in piece.as_bytes().chunks(wire::MAX_FRAME_BYTES) {
            if wire::write_response(output, wire::TEXT, part).is_err() {
                broken = Some("llm_worker_output_failed");
                return false;
            }
        }
        true
    });
    if let Some(code) = broken {
        return failed(output, code);
    }
    if let Err(e) = result {
        return failed(output, engine_error(e, "native_worker_failed"));
    }
    saved.set(slot, tokens);
    let rest = Zeroizing::new(decoder.finish());
    if !rest.is_empty() {
        respond(output, wire::TEXT, rest.as_bytes())?;
    }
    let first = first.unwrap_or_else(Instant::now);
    let prompt_ns = first.duration_since(prefill).as_nanos() as u64;
    let eval_ns = first.elapsed().as_nanos() as u64;
    done(output, [read, outputs, load_ns, prompt_ns, eval_ns, eos as u64])
}

/// The prompts of the engine's saved points, per slot, with their last use.
#[derive(Default)]
struct Saved {
    slots: [Option<Zeroizing<Vec<u32>>>; POINTS],
    used: [u64; POINTS],
    clock: u64,
}

impl Saved {
    fn best(&self, engine: &Engine, tokens: &[u32]) -> Option<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(k, p)| p.as_ref().map(|p| (k, p)))
            .filter(|(k, p)| p.len() < tokens.len() && tokens.starts_with(p) && engine.point(*k) == Some(p.len()) && engine.holds(p))
            .max_by_key(|(_, p)| p.len())
            .map(|(k, _)| k)
    }

    fn slot_for(&self, tokens: &[u32], keep: Option<usize>) -> usize {
        if let Some(k) = self.slots.iter().position(|p| p.as_ref().is_some_and(|p| **p == *tokens)) {
            return k;
        }
        (0..self.slots.len())
            .filter(|k| Some(*k) != keep || self.slots.len() == 1)
            .min_by_key(|k| (self.slots[*k].is_some(), self.used[*k]))
            .unwrap_or(0)
    }

    fn touch(&mut self, slot: usize) {
        self.clock += 1;
        self.used[slot] = self.clock;
    }

    fn set(&mut self, slot: usize, tokens: Zeroizing<Vec<u32>>) {
        self.clock += 1;
        self.used[slot] = self.clock;
        self.slots[slot] = Some(tokens);
    }

    fn clear(&mut self) {
        self.slots = Default::default();
    }
}
