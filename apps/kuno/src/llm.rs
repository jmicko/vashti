//! The worker of Kuno's own language-model engine (`kuno-llm`), for every architecture it
//! runs (the model file says which): the native text model (qwen4exp, Qwen3.8 Flash Next:
//! the enrolled settings file, its shards and MTP sidecar) and GLM 5.3 Flash (glm5-next: a
//! directory of shards). The native text pipe (KNT2/KNT3 requests, KNR2 frames). Resumes
//! token-exactly: the live state when the request extends it, else the longest saved point
//! or stashed state (a chat the engine left, in host memory) it extends, else the start.
//! Speculates with the model's draft block where it pays.
use crate::native_protocol as wire;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use zeroize::Zeroizing;

use kuno_llm::arch::glm5next::Glm;
use kuno_llm::arch::qwen4exp::{POINTS, Qwen4Exp};
use kuno_llm::model::Model;
use kuno_llm::sample::{First, Sampler};

/// An architecture's engine (the serving calls they share).
type Engine<'g> = Box<dyn Model + 'g>;

/// A model's picture encoder: Qwen's (a sidecar file, any size), or DeepSeek-OCR's in the
/// model's own file (Unlimited-SVG: one 2048x2048 canvas, a fixed number of tokens).
enum Vision {
    Qwen(kuno_llm::vision::Encoder),
    Svg(kuno_llm::svg_vision::SvgVision),
}

impl Vision {
    fn image_token_text(&self) -> &'static str {
        match self {
            Vision::Qwen(e) => e.image_token_text(),
            Vision::Svg(_) => "<image>",
        }
    }
}

/// The model's files: a settings file (the native text model's: shards, MTP sidecar), or a
/// directory of shards.
pub(crate) fn sources(path: &str) -> Result<(Vec<PathBuf>, Option<PathBuf>), &'static str> {
    let p = std::path::Path::new(path);
    // One GGUF file (an Ollama blob, for one).
    let mut magic = [0u8; 4];
    if p.is_file() && std::fs::File::open(p).and_then(|mut f| std::io::Read::read_exact(&mut f, &mut magic)).is_ok() && &magic == b"GGUF" {
        return Ok((vec![p.to_path_buf()], None));
    }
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
        "qwen4exp" => Qwen4Exp::with_mtp(model, gpu, positions, mtp, None).map(|e| Box::new(e) as Engine),
        "glm5-next" => Glm::new(model, gpu, positions).map(|e| Box::new(e) as Engine),
        "llama" => kuno_llm::arch::llama::Llama::new(model, gpu, positions).map(|e| Box::new(e) as Engine),
        "deepseek-ocr" => kuno_llm::arch::deepseek_ocr::DeepseekOcr::new(model, gpu, positions).map(|e| Box::new(e) as Engine),
        _ => Err("model_architecture_unsupported"),
    }
}

/// The engine again for a parked model (its experts from the banks it kept).
fn unpark_engine<'g>(model: &'g kuno_llm::Gguf, gpu: kuno_image::engine::gpu::Gpu, positions: usize, mtp: Option<&kuno_llm::Gguf>, parked: kuno_llm::model::Parked) -> Result<Engine<'g>, &'static str> {
    match model.arch.as_str() {
        "qwen4exp" => Qwen4Exp::unpark(model, gpu, positions, mtp, parked).map(|e| Box::new(e) as Engine),
        "glm5-next" => Glm::unpark(model, gpu, positions, parked).map(|e| Box::new(e) as Engine),
        _ => Err("experts_not_resizable"),
    }
}

/// The worker's setting to load parked (the host bytes it may hold, as a load holds them).
pub const PRELOAD: &str = "KUNO_LLM_PRELOAD";

/// The worker's setting to load in at most this many host bytes (the gateway's, as a load
/// alone holds them, when it loads beside another model in less device memory).
pub const HOST_BUDGET: &str = "KUNO_LLM_HOST_BUDGET";

/// A model loaded parked (`PRELOAD`), for engines that park.
fn load_parked(model: &kuno_llm::Gguf, gpu: &kuno_image::engine::gpu::Gpu, host_bytes: u64) -> Result<kuno_llm::model::Parked, &'static str> {
    match model.arch.as_str() {
        "glm5-next" => Glm::load_parked(model, gpu, host_bytes),
        "qwen4exp" => Qwen4Exp::load_parked(model, gpu),
        _ => Err("native_preload_unsupported"),
    }
}

/// Positions beyond the request's context the engine keeps (a verification's drafts).
const SLACK: usize = 8;
/// The context the worker is made for when the launch names none.
pub const CONTEXT: usize = 32768;

/// Set by SIGUSR1: the reply being written stops after its current token and ends as done
/// (the gateway pauses it for a higher-priority request, and resumes it later).
static PAUSE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

extern "C" fn on_pause(_: libc::c_int) {
    PAUSE.store(true, std::sync::atomic::Ordering::Release);
}

fn respond(output: &mut impl Write, kind: u8, bytes: &[u8]) -> Result<(), &'static str> {
    wire::write_response(output, kind, bytes).map_err(|_| "llm_worker_output_failed")
}

fn engine_error(code: &'static str, otherwise: &'static str) -> &'static str {
    match code {
        "host_memory_low" => "native_memory_busy",
        // (More than this host could hold with nothing else loaded.)
        "host_memory_too_small" => "native_model_too_large_for_host",
        _ => otherwise,
    }
}

/// A failed load's code, and the reply telling it: a generic failure has the engine's own
/// code after it, for the gateway's log (an identifier).
fn load_failed(code: &'static str) -> (&'static str, String) {
    if code == "native_preload_unsupported" {
        return (code, code.to_owned());
    }
    let mapped = engine_error(code, "native_load_failed");
    let reply = if mapped == "native_load_failed" && mapped != code { format!("{mapped}:{code}") } else { mapped.to_owned() };
    (mapped, reply)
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

/// The settings' vision encoder (mmproj), if it names one.
pub(crate) fn vision_source(path: &str) -> Option<PathBuf> {
    // A settings file is small JSON; a model file (GGUF, gigabytes) is never read for it.
    if std::fs::metadata(path).ok()?.len() > 1 << 20 {
        return None;
    }
    let text = std::fs::read_to_string(path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    v["mmproj"]["path"].as_str().map(PathBuf::from)
}

/// Image tokens a picture becomes at most (and at least).
const IMAGE_MAX_TOKENS: usize = 1024;
const IMAGE_MIN_TOKENS: usize = 8;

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
    let mmproj = args.next().map(PathBuf::from);
    if args.next().is_some() || !out.is_absolute() || mmproj.as_ref().is_some_and(|p| !p.is_absolute()) {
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
    // The vision encoder's kernels too (a small picture compiles the lazily made ones).
    if let Some(path) = std::path::Path::new(&settings_path).is_file().then(|| vision_source(&settings_path)).flatten().or(mmproj) {
        let g = kuno_llm::Gguf::open(&[path]).map_err(|_| "native_load_failed")?;
        let encoder = kuno_llm::vision::Encoder::new(&g, gpu.clone())?;
        encoder.encode_picture(&vec![128u8; 64 * 64 * 3], 64, 64, IMAGE_MIN_TOKENS, IMAGE_MAX_TOKENS)?;
    }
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
    // (Writes only to the chat cache's directory, if the gateway gave one.)
    let cache_dir = std::env::var_os(crate::chat_cache::ENV).map(PathBuf::from).filter(|d| d.is_absolute() && d.is_dir());
    crate::image_privacy::restrict_filesystem_with_writable(cache_dir.as_deref())?;
    let mut args = std::env::args().skip(2);
    let settings_path = args.next().ok_or("missing_llm_settings")?;
    let pci = args.next().ok_or("missing_llm_device")?;
    let context: usize = args.next().and_then(|c| c.parse().ok()).unwrap_or(CONTEXT);
    // (A models directory's vision encoder comes as a fourth argument: settings files name theirs.)
    let mmproj = args.next().map(PathBuf::from);
    if args.next().is_some() || mmproj.as_ref().is_some_and(|p| !p.is_absolute()) {
        return Err("unknown_argument");
    }
    kuno_audio::use_physical_cores();
    // (Unbuffered: the standard streams' buffers would keep the last request's and reply's
    // bytes in memory after they are served.)
    let mut output = Frames::default();
    let opened = (|| {
        let (shards, mtp) = sources(&settings_path)?;
        let model = kuno_llm::Gguf::open(&shards).map_err(|_| "native_load_failed")?;
        let mtp = match mtp {
            Some(p) => Some(kuno_llm::Gguf::open(&[p]).map_err(|_| "native_load_failed")?),
            None => None,
        };
        // (Mistral Nemo's tekken has ~1000 control tokens, Unlimited-SVG ~4300 added tokens.)
        let limits = kuno_text::TokenizerLimits { max_special_tokens: 8192, ..Default::default() };
        let tokenizer = kuno_text::Qwen35Tokenizer::from_gguf(&model.file, limits)
            .map_err(|_| "native_load_failed")?;
        Ok::<_, &'static str>((model, mtp, tokenizer, fingerprint(&shards)))
    })();
    let (model, mtp, tokenizer, files) = match opened {
        Ok(v) => v,
        Err(code) => {
            respond(&mut output, wire::ERROR, code.as_bytes())?;
            return Err(code);
        }
    };
    let gpu = kuno_image::engine::gpu::Gpu::open_copy(kuno_image::engine::gpu::Select::Pci(pci.clone()));
    let gpu = gpu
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
            // The driver computes correctly (a known answer) before any request is served.
            let ops = kuno_llm::ops::Ops::new(&gpu).map_err(|_| "native_load_failed")?;
            kuno_llm::self_check::self_check(&gpu, &ops)?;
            Ok(gpu)
        });
    // The vision encoder first (its memory before the language model's placement), on the
    // same device handle (its kernels from the same cache).
    let vision = match (&gpu, std::path::Path::new(&settings_path).is_file().then(|| vision_source(&settings_path)).flatten().or(mmproj)) {
        (Ok(gpu), _) if model.arch == "deepseek-ocr" => match kuno_llm::svg_vision::SvgVision::new(&model, gpu.clone()) {
            Ok(v) => Some(Vision::Svg(v)),
            Err(code) => {
                respond(&mut output, wire::ERROR, code.as_bytes())?;
                return Err(code);
            }
        },
        (Ok(gpu), Some(path)) => match kuno_llm::Gguf::open(&[path]).map_err(|_| "native_load_failed").and_then(|g| kuno_llm::vision::Encoder::new(&g, gpu.clone())) {
            Ok(e) => Some(Vision::Qwen(e)),
            Err(code) => {
                respond(&mut output, wire::ERROR, code.as_bytes())?;
                return Err(code);
            }
        },
        _ => None,
    };
    // (A handle kept for unparking: the engine takes its own.)
    let device = gpu.as_ref().ok().cloned();
    // Loaded parked (the gateway's preload, while another model's request holds the device):
    // the experts into host memory only; the first request unparks it.
    let preload = std::env::var(PRELOAD).ok().and_then(|v| v.parse::<u64>().ok());
    let mut parked: Option<kuno_llm::model::Parked> = None;
    let engine = match preload {
        Some(bytes) => gpu.map(|gpu| {
            load_parked(&model, &gpu, bytes).map(|p| {
                parked = Some(p);
                None
            })
        }),
        None => gpu.map(|gpu| {
            let budget = std::env::var(HOST_BUDGET).ok().and_then(|v| v.parse::<u64>().ok());
            match (budget, model.arch.as_str()) {
                // (Within the budget: loaded parked so, then placed as an unpark places it.)
                (Some(bytes), "glm5-next") => Glm::load_parked(&model, &gpu, bytes).and_then(|p| Glm::unpark(&model, gpu, context + SLACK, p)).map(|e| Some(Box::new(e) as Engine)),
                _ => open_engine(&model, gpu, context + SLACK, mtp.as_ref()).map(Some),
            }
        }),
    };
    // (The device's own failure as it is; the engine's mapped.)
    let failed = match engine {
        Ok(Ok(e)) => Ok(e),
        Ok(Err(code)) => Err(load_failed(code)),
        Err(code) => Err((code, code.to_owned())),
    };
    let mut engine = match failed {
        Ok(e) => e,
        Err((mapped, reply)) => {
            respond(&mut output, wire::ERROR, reply.as_bytes())?;
            return Err(mapped);
        }
    };
    // The tokens that end a reply (those the vocabulary has): end of text, the end of a
    // turn or the next one, a tool result.
    let mut stops = vec![tokenizer.eos_token_id()];
    for marker in ["<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|user|>", "<|observation|>", "<|eot_id|>", "<|eom_id|>"] {
        if let Ok(ids) = tokenizer.encode(marker, true)
            && ids.len() == 1
            && !stops.contains(&ids[0])
        {
            stops.push(ids[0]);
        }
    }
    // SAFETY: the handler only stores to an atomic.
    unsafe {
        libc::signal(libc::SIGUSR1, on_pause as extern "C" fn(libc::c_int) as libc::sighandler_t);
    }
    crate::chat_cache::watch_sleep();
    respond(&mut output, wire::READY, &[])?;
    let mut saved = Saved::default();
    let mut stash = Stash::new(device.clone(), crate::chat_cache::Disk::open(files));
    // Requests read beside the loop, which meanwhile watches for the system's sleep notice:
    // then every chat held is cleared at once (between requests; after one under way).
    let (sender, requests) = std::sync::mpsc::sync_channel(0);
    std::thread::Builder::new()
        .name("requests".into())
        .spawn(move || {
            // SAFETY: standard input, read only here (never through `std::io::stdin`).
            let mut input = std::mem::ManuallyDrop::new(unsafe { <std::fs::File as std::os::fd::FromRawFd>::from_raw_fd(0) });
            loop {
                let r = wire::read_request(&mut *input);
                let more = matches!(r, Ok(Some(_)));
                if sender.send(r).is_err() || !more {
                    return;
                }
            }
        })
        .map_err(|_| "native_worker_failed")?;
    let mut sleeps = crate::chat_cache::sleeps();
    loop {
        let next = loop {
            if crate::chat_cache::sleeps() != sleeps {
                sleeps = crate::chat_cache::sleeps();
                clear_for_sleep(engine.as_mut(), &mut saved, &mut stash)?;
            }
            match requests.recv_timeout(std::time::Duration::from_millis(50)) {
                Ok(r) => break r,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return Err("native_request_invalid"),
            }
        };
        let request = match next {
            // (A pause asked for before this request is not for it.)
            Ok(Some(r)) => {
                PAUSE.store(false, std::sync::atomic::Ordering::Release);
                r
            }
            Ok(None) => {
                // (Unloaded: the chat it is in kept on disk too, before it exits.)
                if let Some(e) = engine.as_ref() {
                    stash.keep(e, &saved.live, saved.skip);
                }
                stash.finish();
                return Ok(());
            }
            Err(_) => return Err("native_request_invalid"),
        };
        // Memory asked back for another model (the gateway's scheduler): the least used
        // experts leave the device; saved prompts and the rest stay. More than they give, or
        // any host memory: the model parks (the whole device given up, its experts kept in
        // host memory), then drops its least used experts to the file for the host memory.
        if let Some(bytes) = request.free {
            let ram = request.free_ram.unwrap_or(0);
            let mut vram = 0u64;
            // (What its experts alone gave, before any park: the least it runs with.)
            let mut experts = 0u64;
            if let Some(live) = engine.as_mut() {
                let before = device.as_ref().and_then(|d| d.free_memory());
                let freed = match live.free_device(bytes) {
                    Ok(freed) => Some(freed),
                    Err("experts_not_resizable") => None,
                    Err(code) => {
                        let _ = respond(&mut output, wire::ERROR, code.as_bytes());
                        return Err(code);
                    }
                };
                vram = freed.unwrap_or(0);
                experts = vram;
                if (freed.is_none_or(|f| f < bytes) || ram > 0) && live.parkable() {
                    let Some(e) = engine.take() else { continue };
                    // (The chat it was in kept: its next request starts there, not over.)
                    stash.keep(&e, &saved.live, saved.skip);
                    match e.park() {
                        Ok(p) => {
                            parked = Some(p);
                            // (Its saved prompts went with the engine.)
                            saved = Saved::default();
                            let after = device.as_ref().and_then(|d| d.free_memory());
                            if let (Some(b), Some(a)) = (before, after) {
                                vram = a.saturating_sub(b).max(vram);
                            }
                        }
                        Err(code) => {
                            let _ = respond(&mut output, wire::ERROR, code.as_bytes());
                            return Err(code);
                        }
                    }
                } else if freed.is_none() {
                    respond(&mut output, wire::REJECTED, b"experts_not_resizable")?;
                    continue;
                }
            }
            let mut given = 0u64;
            let mut left = 0u64;
            let mut needed = 0u64;
            if let Some(p) = parked.as_mut() {
                if ram > 0 {
                    let Some(gpu) = device.as_ref() else {
                        let _ = respond(&mut output, wire::ERROR, b"native_worker_failed");
                        return Err("native_worker_failed");
                    };
                    match p.give_ram(gpu, ram) {
                        Ok(g) => given = g,
                        Err(code) => {
                            let _ = respond(&mut output, wire::ERROR, code.as_bytes());
                            return Err(code);
                        }
                    }
                }
                left = p.ram_giveable();
                needed = p.ram_needed();
            }
            // Stashed chats go last (a chat read again costs far more than experts read back).
            if ram > given {
                given += stash.give(ram - given);
            }
            left += stash.bytes();
            let kind = if parked.is_some() { wire::PARKED } else { wire::FREED };
            let mut reply = [0u8; 40];
            for (k, v) in [vram, given, left, experts, needed].into_iter().enumerate() {
                reply[k * 8..k * 8 + 8].copy_from_slice(&v.to_le_bytes());
            }
            respond(&mut output, kind, &reply)?;
            continue;
        }
        if let Some(key) = &request.cache_key {
            stash.set_key(key);
        }
        // A parked model's engine again (this request holds the GPU).
        if engine.is_none() {
            let (Some(p), Some(gpu)) = (parked.take(), device.clone()) else {
                let _ = respond(&mut output, wire::ERROR, b"native_worker_failed");
                return Err("native_worker_failed");
            };
            match unpark_engine(&model, gpu, context + SLACK, mtp.as_ref(), p) {
                Ok(e) => engine = Some(e),
                Err(code) => {
                    let (mapped, reply) = load_failed(code);
                    let _ = respond(&mut output, wire::ERROR, reply.as_bytes());
                    return Err(mapped);
                }
            }
        }
        let Some(live) = engine.as_mut() else { return Err("native_worker_failed") };
        // What was given up comes back when the device has room again (this request holds
        // the GPU: nothing else loads there meanwhile).
        if let Err(code) = live.regrow() {
            let _ = respond(&mut output, wire::ERROR, code.as_bytes());
            return Err(code);
        }
        serve(live, &tokenizer, &stops, context, request, &mut saved, &mut stash, vision.as_ref(), &mut output)?;
    }
}

/// Before the system sleeps: every chat the worker holds cleared (stashed states, the
/// disk's index and files, the live chat's device state and saved points, token histories),
/// freed memory given back, and the gateway told. A failure ends the worker (its memory
/// then goes with it).
fn clear_for_sleep(engine: Option<&mut Engine>, saved: &mut Saved, stash: &mut Stash) -> Result<(), &'static str> {
    stash.forget_all();
    saved.live.iter_mut().for_each(|k| *k = 0);
    *saved = Saved::default();
    if let Some(e) = engine {
        e.scrub().map_err(|_| "native_worker_failed")?;
    }
    crate::chat_cache::trim();
    crate::chat_cache::cleared();
    Ok(())
}

/// Standard output, unbuffered: each frame gathered (zeroed after) and written whole.
#[derive(Default)]
struct Frames {
    frame: Zeroizing<Vec<u8>>,
}

impl Write for Frames {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.frame.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        // SAFETY: standard output, written only here (never through `std::io::stdout`).
        let mut out = std::mem::ManuallyDrop::new(unsafe { <std::fs::File as std::os::fd::FromRawFd>::from_raw_fd(1) });
        let r = out.write_all(&self.frame);
        zeroize::Zeroize::zeroize(&mut *self.frame);
        r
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
    stash: &mut Stash,
    vision: Option<&Vision>,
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
    // (CONTROL literals in what people wrote come guarded: text, not structure.)
    let mut tokens = match tokenizer.encode_guarded(text, true) {
        Ok(t) => Zeroizing::new(t),
        Err(_) => return respond(output, wire::REJECTED, b"native_request_invalid"),
    };
    // Pictures: encoded, and each one's image token widened to its rows (image tokens without
    // pictures are refused before anything runs).
    let mut images = Vec::new();
    // The image token (the encoder's language model's; Qwen's without an encoder).
    let pad_text = vision.map_or("<|image_pad|>", |e| e.image_token_text());
    let pad = tokenizer.encode(pad_text, true).ok().filter(|p| p.len() == 1).map(|p| p[0]);
    if request.images.is_empty() && pad.is_some_and(|p| tokens.contains(&p)) {
        return respond(output, wire::REJECTED, b"native_images_invalid");
    }
    if !request.images.is_empty() {
        let Some(encoder) = vision else {
            return respond(output, wire::REJECTED, b"native_images_unsupported");
        };
        let Some(pad) = pad else {
            return respond(output, wire::REJECTED, b"native_images_unsupported");
        };
        if tokens.iter().filter(|&&t| t == pad).count() != request.images.len() {
            return respond(output, wire::REJECTED, b"native_images_invalid");
        }
        // Decoded and sized now (encoded later, only past what the caches already hold).
        for bytes in &request.images {
            let hash = picture_hash(bytes);
            match encoder {
                // (Unlimited-SVG's pictures prepared as its recipe does: on the canvas.)
                Vision::Svg(_) => match kuno_llm::svg_vision::prepare(bytes) {
                    Ok((canvas, _)) => {
                        let side = kuno_llm::svg_vision::SIDE;
                        images.push(Picture { rgb: Zeroizing::new(canvas), width: side, height: side, cells: kuno_llm::svg_vision::IMAGE_TOKENS, hash });
                    }
                    Err(_) => return respond(output, wire::REJECTED, b"native_images_invalid"),
                },
                Vision::Qwen(e) => match kuno_llm::vision::decode_image(bytes, 16384) {
                    Ok((rgb, w, h)) => {
                        let cells = e.cells(w, h, IMAGE_MIN_TOKENS, IMAGE_MAX_TOKENS);
                        images.push(Picture { rgb: Zeroizing::new(rgb), width: w, height: h, cells, hash });
                    }
                    Err(_) => return respond(output, wire::REJECTED, b"native_images_invalid"),
                },
            }
        }
        let mut wide = Zeroizing::new(Vec::with_capacity(tokens.len() + images.iter().map(|i| i.cells).sum::<usize>()));
        let mut k = 0;
        for &t in tokens.iter() {
            if t == pad {
                wide.extend(std::iter::repeat(pad).take(images[k].cells));
                k += 1;
            } else {
                wide.push(t);
            }
        }
        tokens = wide;
    }
    // Models whose prompts start with BOS (Llama 3, Mistral) get it unless the text has it.
    if tokenizer.adds_bos() && tokens.first() != Some(&tokenizer.bos_token_id()) {
        tokens.insert(0, tokenizer.bos_token_id());
    }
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
    // Per position a key: its token, or for a picture's position the picture's hash and the
    // position within it (the same tokens with another picture are another sequence).
    let keys = position_keys(&tokens, pad, &images);
    let skip = request.skip.to_bits();
    let live = saved.live.clone();
    let continues = !live.is_empty() && keys.len() > live.len() && keys.starts_with(&live) && engine.sequence().len() == live.len() && saved.skip == skip;
    // Another chat (not this one's next turn, nor a reply to it again): the one the engine
    // is in is stashed before anything overwrites it.
    if !continues && common_prefix(&keys, &live) * 2 < live.len() {
        stash.keep(engine, &live, saved.skip);
    }
    // (State computed with another skip is never reused: exact replies stay exact.)
    if engine.set_skip(request.skip) {
        saved.clear();
        saved.live.clear();
    }
    saved.skip = skip;
    let mut used = None;
    let point = if continues { None } else { saved.best(engine, &keys, &tokens) };
    let point_len = point.and_then(|k| saved.slots[k].as_ref().map(|p| p.len())).unwrap_or(0);
    let stashed = if continues { None } else { stash.best(&keys, skip).filter(|h| h.len() >= point_len + STASH_GAIN) };
    let from = if continues {
        live.len()
    } else if let Some(i) = stashed {
        // (Saved points are not kept by a state put back.)
        saved.clear();
        engine.forget_points();
        stash.restore(engine, i, skip).unwrap_or(0)
    } else if let Some(slot) = point {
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
    let slot = saved.slot_for(&keys, used);
    // The pictures past what is reused: encoded now (a reused prefix holds its own).
    let mut encoded = Vec::new();
    if !images.is_empty() {
        let Some(encoder) = vision else {
            return respond(output, wire::REJECTED, b"native_images_unsupported");
        };
        let mut start = 0;
        let mut i = 0;
        for img in &images {
            // The picture's run: the next run of pad tokens.
            while i < tokens.len() && Some(tokens[i]) != pad {
                i += 1;
            }
            start = i;
            i += img.cells;
            if start >= from {
                let result = match encoder {
                    Vision::Qwen(e) => e.encode_picture(&img.rgb, img.width, img.height, IMAGE_MIN_TOKENS, IMAGE_MAX_TOKENS),
                    Vision::Svg(v) => v.encode_canvas(&img.rgb),
                };
                match result {
                    Ok(e) if e.nx * e.ny == img.cells => encoded.push(e),
                    Ok(_) | Err("vision_image_invalid") => return respond(output, wire::REJECTED, b"native_images_invalid"),
                    Err(_) => return failed(output, "native_worker_failed"),
                }
            } else if start + img.cells > from {
                // (A reused prefix never ends inside a picture: prompts cannot end in one.)
                return failed(output, "native_worker_failed");
            }
        }
        let _ = start;
    }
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
    // (Every draft the engine can take: decode drafts fewer where they do not pay.)
    let drafts = usize::MAX;
    if !encoded.is_empty() && engine.set_images(std::mem::take(&mut encoded)).is_err() {
        return respond(output, wire::REJECTED, b"native_images_unsupported");
    }
    let result = engine.decode(&feed, request.outputs as usize, drafts, &mut sampler, Some(slot), constraint, &mut |token| {
        first.get_or_insert_with(Instant::now);
        if PAUSE.load(std::sync::atomic::Ordering::Acquire) {
            return false;
        }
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
    saved.set(slot, keys.clone());
    // The live state: the prompt's keys, then the reply's tokens (text).
    let mut live = keys;
    live.extend(engine.sequence().get(tokens.len()..).unwrap_or(&[]).iter().map(|&t| t as u64));
    saved.live = live;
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
    slots: [Option<Zeroizing<Vec<u64>>>; POINTS],
    used: [u64; POINTS],
    clock: u64,
    /// The live state's position keys (the prompt's, then the reply's tokens).
    live: Vec<u64>,
    /// The skip the live state was computed with (its bits).
    skip: u32,
}

/// Positions a stashed state must hold beyond what the engine resumes from otherwise (a
/// state put back costs about as much as reading this many).
const STASH_GAIN: usize = 64;
/// Shorter sequences are read again rather than stashed.
const STASH_MIN: usize = 256;
/// Host memory stashes take at most, and per GiB of the host's capacity.
const STASH_MAX: u64 = 4 << 30;
const STASH_PER_GIB: u64 = 32 << 20;

/// Sequences' states kept in host memory when the engine leaves them (for another chat, or
/// parking for another model): a request extending one starts from it instead of reading it
/// again. Content: in this process's memory only (never swapped: the worker runs without),
/// the least recently used dropped past the cap, every one given up when memory is asked back.
/// Each is also written to the chat cache on disk, sealed (`chat_cache`), when the gateway
/// gave one: chats kept past the cap, and past the worker.
struct Stash {
    entries: Vec<Stashed>,
    clock: u64,
    cap: u64,
    device: Option<kuno_image::engine::gpu::Gpu>,
    disk: Option<crate::chat_cache::Disk>,
}

struct Stashed {
    keys: Zeroizing<Vec<u64>>,
    tokens: Zeroizing<Vec<u32>>,
    skip: u32,
    state: std::sync::Arc<kuno_llm::model::State>,
    used: u64,
}

/// Where a stashed state is: in host memory (entry), or on disk (file name); its length.
enum Hit {
    Ram(usize, usize),
    Disk(String, usize),
}

impl Hit {
    fn len(&self) -> usize {
        match self {
            Hit::Ram(_, n) | Hit::Disk(_, n) => *n,
        }
    }
}

impl Stash {
    fn new(device: Option<kuno_image::engine::gpu::Gpu>, disk: Option<crate::chat_cache::Disk>) -> Self {
        let capacity = kuno_image::host_memory::capacity().unwrap_or(0);
        Self { entries: Vec::new(), clock: 0, cap: (capacity >> 30).saturating_mul(STASH_PER_GIB).min(STASH_MAX), device, disk }
    }

    fn bytes(&self) -> u64 {
        self.entries.iter().map(|e| e.state.len()).sum()
    }

    /// Waits for the disk writes asked for so far.
    fn finish(&mut self) {
        if let Some(d) = self.disk.take() {
            d.finish();
        }
    }

    /// The chat cache's key, from a request.
    fn set_key(&mut self, key: &[u8; 32]) {
        if let Some(d) = self.disk.as_mut() {
            d.set_key(key);
        }
    }

    /// Stashes the engine's state, whose positions' keys are `keys` (computed with `skip`),
    /// if it is long enough and host memory allows (else nothing: it is read again).
    fn keep(&mut self, engine: &Engine, keys: &[u64], skip: u32) {
        if keys.len() < STASH_MIN || engine.sequence().len() != keys.len() || self.cap == 0 {
            return;
        }
        self.clock += 1;
        if let Some(e) = self.entries.iter_mut().find(|e| e.skip == skip && *e.keys == *keys) {
            e.used = self.clock;
            return;
        }
        // (A rough bound first: states run about 64 KiB a position.)
        if kuno_image::host_memory::take((keys.len() as u64) << 17).is_err() {
            return;
        }
        let Ok(state) = engine.export_state() else { return };
        if state.len() > self.cap {
            return;
        }
        let state = std::sync::Arc::new(state);
        let keys = Zeroizing::new(keys.to_vec());
        let tokens = Zeroizing::new(engine.sequence().to_vec());
        if let Some(d) = self.disk.as_mut() {
            d.keep(crate::chat_cache::Job { keys: keys.clone(), tokens: tokens.clone(), skip, state: state.clone() });
        }
        self.insert(Stashed { keys, tokens, skip, state, used: self.clock });
    }

    fn insert(&mut self, e: Stashed) {
        // Those it extends say nothing more.
        self.entries.retain(|x| !(x.skip == e.skip && e.keys.starts_with(&x.keys)));
        self.entries.push(e);
        while self.bytes() > self.cap {
            self.drop_oldest();
        }
    }

    /// The longest stashed state the request's `keys` extend (computed with `skip`): host
    /// memory's, or the disk's if longer.
    fn best(&mut self, keys: &[u64], skip: u32) -> Option<Hit> {
        let ram = (0..self.entries.len())
            .filter(|&i| {
                let e = &self.entries[i];
                e.skip == skip && e.keys.len() < keys.len() && keys.starts_with(&e.keys)
            })
            .max_by_key(|&i| self.entries[i].keys.len())
            .map(|i| Hit::Ram(i, self.entries[i].keys.len()));
        let disk = self.disk.as_mut().and_then(|d| d.best(keys, skip)).map(|(name, n)| Hit::Disk(name, n));
        match (ram, disk) {
            (Some(r), Some(d)) => Some(if d.len() > r.len() { d } else { r }),
            (r, d) => r.or(d),
        }
    }

    /// Puts a stashed state back in the engine: the position it resumes from (an error: the
    /// engine is reset by the caller and reads from the start).
    fn restore(&mut self, engine: &mut Engine, hit: Hit, skip: u32) -> Result<usize, &'static str> {
        self.clock += 1;
        let i = match hit {
            Hit::Ram(i, _) => i,
            Hit::Disk(name, _) => {
                let (Some(disk), Some(gpu)) = (self.disk.as_mut(), self.device.as_ref()) else { return Err("native_state_invalid") };
                let (keys, tokens, state) = disk.read(&name, gpu).ok_or("native_state_invalid")?;
                // (In host memory too, for the next time: on disk already.)
                self.insert(Stashed { keys, tokens, skip, state: std::sync::Arc::new(state), used: self.clock });
                self.entries.iter().position(|e| e.used == self.clock).ok_or("native_state_invalid")?
            }
        };
        let e = &mut self.entries[i];
        e.used = self.clock;
        engine.import_state(&e.state, &e.tokens)?;
        Ok(e.tokens.len())
    }

    /// Before sleep: every stashed state dropped (each zeroed as it goes), every chat on
    /// disk forgotten and deleted.
    fn forget_all(&mut self) {
        self.entries.clear();
        if let Some(d) = self.disk.as_mut() {
            d.forget_all();
        }
    }

    fn drop_oldest(&mut self) -> u64 {
        let Some(i) = (0..self.entries.len()).min_by_key(|&i| self.entries[i].used) else { return 0 };
        self.entries.swap_remove(i).state.len()
    }

    /// Gives up at least `bytes` of host memory if it holds that much (least recently used
    /// first): the bytes given. (Those on disk stay there.)
    fn give(&mut self, bytes: u64) -> u64 {
        let mut given = 0;
        while given < bytes && !self.entries.is_empty() {
            given += self.drop_oldest();
        }
        given
    }
}

/// What identifies the model's files (paths, sizes, modification times) and the state's
/// layout: chats on disk from other files are not used.
fn fingerprint(shards: &[PathBuf]) -> u64 {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(b"kuno-llm state 1");
    for p in shards {
        h.update(p.as_os_str().as_encoded_bytes());
        if let Ok(m) = std::fs::metadata(p) {
            h.update(m.len().to_le_bytes());
            let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
            h.update(t.to_le_bytes());
        }
    }
    u64::from_le_bytes(h.finalize()[..8].try_into().unwrap_or([0; 8]))
}

/// How many leading keys `a` and `b` share.
fn common_prefix(a: &[u64], b: &[u64]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// A request's picture, decoded and sized (`cells` image tokens), and its content hash.
struct Picture {
    rgb: Zeroizing<Vec<u8>>,
    width: usize,
    height: usize,
    cells: usize,
    hash: u64,
}

/// Keys of picture positions start here (token ids are below 2^32).
const IMAGE_KEY: u64 = 1 << 63;

fn picture_hash(bytes: &[u8]) -> u64 {
    use sha2::{Digest, Sha256};
    u64::from_le_bytes(Sha256::digest(bytes)[..8].try_into().unwrap_or([0; 8]))
}

/// Position keys: a token's id, or for the k-th run of `pad` tokens (the k-th picture) the
/// picture's hash mixed with the position within it.
fn position_keys(tokens: &[u32], pad: Option<u32>, images: &[Picture]) -> Vec<u64> {
    let mut keys = Vec::with_capacity(tokens.len());
    let mut i = 0;
    let mut k = 0;
    while i < tokens.len() {
        if Some(tokens[i]) == pad && k < images.len() {
            for j in 0..images[k].cells {
                keys.push(IMAGE_KEY | ((images[k].hash ^ (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 1));
            }
            i += images[k].cells;
            k += 1;
        } else {
            keys.push(tokens[i] as u64);
            i += 1;
        }
    }
    keys
}


impl Saved {
    fn best(&self, engine: &Engine, keys: &[u64], tokens: &[u32]) -> Option<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(k, p)| p.as_ref().map(|p| (k, p)))
            .filter(|(k, p)| p.len() < keys.len() && keys.starts_with(p) && engine.point(*k) == Some(p.len()) && engine.holds(&tokens[..p.len()]))
            .max_by_key(|(_, p)| p.len())
            .map(|(k, _)| k)
    }

    fn slot_for(&self, keys: &[u64], keep: Option<usize>) -> usize {
        if let Some(k) = self.slots.iter().position(|p| p.as_ref().is_some_and(|p| **p == *keys)) {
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

    fn set(&mut self, slot: usize, keys: Vec<u64>) {
        self.clock += 1;
        self.used[slot] = self.clock;
        self.slots[slot] = Some(Zeroizing::new(keys));
    }

    fn clear(&mut self) {
        self.slots = Default::default();
    }
}
