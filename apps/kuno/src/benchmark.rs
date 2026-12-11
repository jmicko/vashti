//! Measures what the scheduler needs to know about each model on each GPU of this host:
//! load times (cold and from the page cache), the GPU memory and RAM a loaded model holds
//! (with its optional expert cache and without), prompt and generation speed, and whether
//! the output is right. Nothing is assumed about the hardware: every number comes from a
//! run on it.
//!
//! The prompt is synthetic (a counting sequence) and only numbers are kept, so results are
//! content-free. They are stored in the state directory (`benchmarks.json`), keyed by the
//! model's files, the device and the Kuno version, so a new model, a changed file, a new
//! card or a new engine is measured again.
use crate::native_protocol as wire;
use crate::native_text::{Launch, Worker};
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use tokio::io::AsyncWriteExt;
use zeroize::Zeroizing;

pub const FILE: &str = "benchmarks.json";
/// The counting prompt ends at this number; a correct model continues with the next ones.
const COUNT_TO: u32 = 400;
const OUTPUTS: u32 = 128;
const CONTEXT: u32 = 4096;

/// One model the benchmark can run (a native text engine's worker).
#[derive(Clone, Debug)]
pub struct Target {
    pub model: String,
    pub launch: Launch,
    pub probe: Probe,
}

/// What a run asks the model.
#[derive(Clone, Debug)]
pub enum Probe {
    /// A language model continues a counting sequence (the check: the next numbers).
    Count,
    /// A picture model (vectorize) gets a synthetic picture with its workflow's prompt (the
    /// check: the reply is SVG).
    Picture { prompt: &'static str, context: u32 },
}

impl Probe {
    /// The short request that shows the model is loaded, and the measured one.
    fn requests(&self) -> (Request, Request) {
        match self {
            Probe::Count => (
                Request { prompt: counting(3), outputs: 4, context: CONTEXT, picture: None },
                Request { prompt: counting(COUNT_TO), outputs: OUTPUTS, context: CONTEXT, picture: None },
            ),
            Probe::Picture { prompt, context } => (
                Request { prompt: (*prompt).into(), outputs: 4, context: *context, picture: Some(picture()) },
                Request { prompt: (*prompt).into(), outputs: OUTPUTS, context: *context, picture: Some(picture()) },
            ),
        }
    }
    /// The short request's reply (4 tokens: the next number; pictures: too short to tell).
    fn correct_start(&self, text: &str) -> bool {
        match self {
            Probe::Count => text.split(',').next().is_some_and(|n| n.trim() == "4"),
            Probe::Picture { .. } => true,
        }
    }
    fn correct(&self, text: &str) -> bool {
        match self {
            Probe::Count => continues_count(text, COUNT_TO),
            Probe::Picture { .. } => text.contains("<path") || text.contains("<circle") || text.contains("<ellipse") || text.contains("<svg"),
        }
    }
}

struct Request {
    prompt: String,
    outputs: u32,
    context: u32,
    picture: Option<Vec<u8>>,
}

/// A 256 x 256 PNG: a red disc on white (synthetic, so runs stay content-free).
fn picture() -> Vec<u8> {
    let side = 256u32;
    let mut raw = Vec::with_capacity((side * (side * 3 + 1)) as usize);
    for y in 0..side {
        raw.push(0);
        for x in 0..side {
            let (dx, dy) = (x as i32 - 128, y as i32 - 128);
            let inside = dx * dx + dy * dy < 80 * 80;
            raw.extend_from_slice(if inside { &[220, 30, 30] } else { &[255, 255, 255] });
        }
    }
    fn crc(bytes: &[u8]) -> u32 {
        let mut c = !0u32;
        for &b in bytes {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            }
        }
        !c
    }
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8], data: &[u8]| {
        png.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut body = kind.to_vec();
        body.extend_from_slice(data);
        png.extend_from_slice(&body);
        png.extend_from_slice(&crc(&body).to_be_bytes());
    };
    let mut header = side.to_be_bytes().to_vec();
    header.extend_from_slice(&side.to_be_bytes());
    header.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(b"IHDR", &header);
    chunk(b"IDAT", &miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6));
    chunk(b"IEND", &[]);
    png
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Device {
    pub pci_address: String,
    pub name: Option<String>,
    pub vendor_id: u16,
    pub device_id: u16,
    pub driver: Option<String>,
    pub total_bytes: Option<u64>,
}

/// One run: a model on a device with an expert-cache budget.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Run {
    pub model: String,
    /// Hash of the model files' paths, sizes and modification times.
    pub model_fingerprint: String,
    pub device: String,
    pub kuno_version: String,
    /// `None`: the engine's default (as much as the card holds); `Some(0)`: none (the
    /// model's fixed GPU memory, its experts in RAM).
    pub expert_mib: Option<u64>,
    /// `ok`, or the error code the run stopped with (e.g. the model does not fit).
    pub outcome: String,
    /// Start until a first short reply, with the model's files out of the page cache
    /// (`None` when not run).
    pub load_cold_s: Option<f64>,
    /// The same with the files in the page cache (as far as RAM holds them).
    pub load_warm_s: Option<f64>,
    /// GPU memory the loaded model holds on its device.
    pub vram_bytes: Option<u64>,
    /// RAM the loaded model takes from the host (the drop in available memory: GPU
    /// drivers' system-memory buffers do not show in the worker's own resident size).
    pub ram_bytes: Option<u64>,
    pub prefill_tokens: Option<u32>,
    pub prefill_tok_s: Option<f64>,
    pub decode_tokens: Option<u32>,
    pub decode_tok_s: Option<f64>,
    /// Picture models: what one generation was (e.g. "512x512, 8 steps") and its time with
    /// the model loaded.
    #[serde(default)]
    pub work: Option<String>,
    #[serde(default)]
    pub generate_s: Option<f64>,
    /// Whether the model continued the count correctly (a wrong result on a device means
    /// its output there cannot be trusted).
    pub output_correct: Option<bool>,
    /// MoE models at the default budget: the GPU memory the engine frees when asked for all
    /// it can give up (the model stays loaded, parked when its engine can give up the whole
    /// device; the scheduler asks this of it instead of unloading), the time that took, and
    /// the next short reply's (the engine takes the device back first). None: not measured,
    /// or the engine cannot.
    #[serde(default)]
    pub freeable_bytes: Option<u64>,
    /// Parked so: the host memory it can give up as well (its least used experts left in
    /// the model file; the most used, as many as its GPU held, kept).
    #[serde(default)]
    pub ram_freeable_bytes: Option<u64>,
    /// MoE models: the GPU memory it runs with when its experts give up all they can (it
    /// sizes its expert cache from the room it finds: it loads in less than `vram_bytes`).
    #[serde(default)]
    pub min_vram_bytes: Option<u64>,
    #[serde(default)]
    pub shrink_s: Option<f64>,
    #[serde(default)]
    pub regrow_reply_s: Option<f64>,
    pub measured_unix: u64,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Store {
    pub version: u32,
    pub devices: Vec<Device>,
    pub runs: Vec<Run>,
}

impl Store {
    pub fn load(state_dir: &Path) -> Self {
        std::fs::read(state_dir.join(FILE))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or(Store { version: 1, ..Default::default() })
    }
    /// Written atomically (a crash leaves the previous file).
    pub fn save(&self, state_dir: &Path) -> Result<(), &'static str> {
        let bytes = serde_json::to_vec_pretty(self).map_err(|_| "benchmark_store_failed")?;
        let temporary = state_dir.join(format!("{FILE}.tmp"));
        std::fs::write(&temporary, bytes).map_err(|_| "benchmark_store_failed")?;
        std::fs::rename(&temporary, state_dir.join(FILE)).map_err(|_| "benchmark_store_failed")
    }
    pub fn record_device(&mut self, device: Device) {
        self.devices.retain(|d| d.pci_address != device.pci_address);
        self.devices.push(device);
    }
    /// Replaces an earlier run of the same model, device and budget.
    pub fn record(&mut self, run: Run) {
        self.runs.retain(|r| !(r.model == run.model && r.device == run.device && r.expert_mib == run.expert_mib));
        self.runs.push(run);
    }
}

/// The GPUs on this host that a worker can open (a render node and known memory).
/// Largest first (a model's fixed memory measured on a large card tells which smaller
/// cards it cannot fit).
pub async fn devices() -> Vec<Device> {
    let mut devices: Vec<Device> = crate::resources::hardware()
        .await
        .unwrap_or_default()
        .into_iter()
        .filter(|g| g.render_node.is_some())
        .map(|g| Device {
            pci_address: g.pci_address,
            name: g.name,
            vendor_id: g.vendor_id,
            device_id: g.device_id,
            driver: g.driver,
            total_bytes: g.memory.map(|m| m.total_bytes),
        })
        .collect();
    devices.sort_by_key(|d| std::cmp::Reverse(d.total_bytes.unwrap_or(0)));
    devices
}

/// A run not made: the model's fixed GPU memory (measured on another card) exceeds this
/// card's memory.
pub fn too_large(target: &Target, device: &Device, expert_mib: Option<u64>, fixed: u64) -> Run {
    let files = files(&target.launch);
    Run {
        model: target.model.clone(),
        model_fingerprint: fingerprint(&files),
        device: device.pci_address.clone(),
        kuno_version: env!("CARGO_PKG_VERSION").to_owned(),
        expert_mib,
        outcome: "model_too_large".into(),
        load_cold_s: None,
        load_warm_s: None,
        vram_bytes: Some(fixed),
        ram_bytes: None,
        prefill_tokens: None,
        prefill_tok_s: None,
        decode_tokens: None,
        decode_tok_s: None,
        work: None,
        generate_s: None,
        output_correct: None,
        freeable_bytes: None,
        ram_freeable_bytes: None,
        min_vram_bytes: None,
        shrink_s: None,
        regrow_reply_s: None,
        measured_unix: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()),
    }
}

async fn used_bytes(pci: &str) -> Option<u64> {
    crate::resources::hardware()
        .await
        .ok()?
        .into_iter()
        .find(|g| g.pci_address.eq_ignore_ascii_case(pci))?
        .memory?
        .used_bytes
}

/// The model files a worker reads (to drop them from the page cache for a cold load, and
/// to fingerprint them).
pub fn files(launch: &Launch) -> Vec<PathBuf> {
    let Some(source) = launch.args.get(1).and_then(|a| a.to_str()) else {
        return Vec::new();
    };
    let mut files = Vec::new();
    if let Ok((shards, mtp)) = crate::llm::sources(source) {
        files.extend(shards);
        files.extend(mtp);
    }
    if Path::new(source).is_file()
        && let Some(v) = crate::llm::vision_source(source)
    {
        files.push(v);
    }
    // (A models directory's vision encoder comes as the fifth argument.)
    if let Some(p) = launch.args.get(4) {
        files.push(PathBuf::from(p));
    }
    files
}

pub fn fingerprint(files: &[PathBuf]) -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    for f in files {
        let (size, modified) = std::fs::metadata(f)
            .map(|m| (m.len(), m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs())))
            .unwrap_or((0, 0));
        hash.update(format!("{}\0{size}\0{modified}\n", f.display()));
    }
    hash.finalize().iter().take(16).map(|b| format!("{b:02x}")).collect()
}

/// Drops the files' pages from the page cache (a cold load reads them from disk again).
fn uncache(files: &[PathBuf]) {
    use std::os::fd::AsRawFd;
    for f in files {
        if let Ok(file) = std::fs::File::open(f) {
            unsafe {
                libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
            }
        }
    }
}

pub(crate) fn on_device(launch: &Launch, pci: &str) -> Result<Launch, &'static str> {
    let mut launch = launch.clone();
    if launch.args.first().and_then(|a| a.to_str()) != Some("llm-worker") || launch.args.len() < 3 {
        return Err("benchmark_target_unsupported");
    }
    launch.args[2] = pci.into();
    Ok(launch)
}

fn counting(to: u32) -> String {
    (1..=to).map(|n| format!("{n}, ")).collect::<String>().trim_end().to_owned()
}

/// Whether `text` continues "…, to," with the next numbers (at least three of them).
fn continues_count(text: &str, to: u32) -> bool {
    let numbers: Vec<&str> = text.split(',').map(str::trim).take(4).collect();
    numbers.len() >= 3 && numbers.iter().take(3).enumerate().all(|(i, n)| *n == (to + 1 + i as u32).to_string())
}

struct Reply {
    text: String,
    prompt_tokens: u32,
    outputs: u32,
    prompt_ns: u64,
    eval_ns: u64,
}

async fn generate(worker: &mut Worker, r: &Request) -> Result<Reply, &'static str> {
    let request = wire::Generate {
        prompt: Zeroizing::new(r.prompt.as_bytes().to_vec()),
        outputs: r.outputs,
        context: r.context,
        seed: 0,
        temperature: 0.,
        top_p: 1.,
        min_p: 0.,
        top_k: 1,
        continuation: false,
        images: r.picture.iter().map(|p| Zeroizing::new(p.clone())).collect(),
        free: None,
        free_ram: None,
        skip: 0.0,
        cache_key: None,
    };
    let mut frame = Vec::new();
    wire::write_request(&mut frame, &request).map_err(|_| "native_request_invalid")?;
    let input = worker.input.as_mut().ok_or("native_worker_unavailable")?;
    input.write_all(&frame).await.map_err(|_| "native_worker_pipe_failed")?;
    input.flush().await.map_err(|_| "native_worker_pipe_failed")?;
    let mut text = Vec::new();
    loop {
        let (kind, bytes) = crate::native_text::read_response(&mut worker.output).await?;
        match kind {
            wire::TEXT => text.extend_from_slice(&bytes),
            wire::DONE if bytes.len() == 33 => {
                let word = |at| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
                let long = |at| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
                return Ok(Reply {
                    text: String::from_utf8_lossy(&text).into_owned(),
                    prompt_tokens: word(0),
                    outputs: word(4),
                    prompt_ns: long(16),
                    eval_ns: long(24),
                });
            }
            wire::REJECTED | wire::ERROR => return Err(crate::native_text::worker_error(&bytes)),
            _ => return Err("native_worker_protocol_failed"),
        }
    }
}

async fn stop(mut worker: Worker) {
    worker.input.take();
    if !matches!(tokio::time::timeout(Duration::from_secs(180), worker.child.wait()).await, Ok(Ok(_))) {
        let _ = worker.child.start_kill();
        let _ = tokio::time::timeout(Duration::from_secs(30), worker.child.wait()).await;
    }
}

pub(crate) fn available_bytes() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = info.lines().find(|l| l.starts_with("MemAvailable:"))?;
    line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|k| k * 1024)
}

fn rate(tokens: u32, ns: u64) -> Option<f64> {
    (ns > 0 && tokens > 0).then(|| tokens as f64 / (ns as f64 / 1e9))
}

/// Runs `target` on `device`. Every other model must already be off the GPUs (the caller
/// holds admission and has evicted them). `cold`: drop the files from the page cache first
/// and measure a second, warm start too.
pub async fn measure(target: &Target, device: &str, expert_mib: Option<u64>, cold: bool) -> Run {
    let files = files(&target.launch);
    let mut run = Run {
        model: target.model.clone(),
        model_fingerprint: fingerprint(&files),
        device: device.to_owned(),
        kuno_version: env!("CARGO_PKG_VERSION").to_owned(),
        expert_mib,
        outcome: "ok".into(),
        load_cold_s: None,
        load_warm_s: None,
        vram_bytes: None,
        ram_bytes: None,
        prefill_tokens: None,
        prefill_tok_s: None,
        decode_tokens: None,
        decode_tok_s: None,
        work: None,
        generate_s: None,
        output_correct: None,
        freeable_bytes: None,
        ram_freeable_bytes: None,
        min_vram_bytes: None,
        shrink_s: None,
        regrow_reply_s: None,
        measured_unix: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()),
    };
    if let Err(code) = measure_into(&mut run, target, &files, device, expert_mib, cold).await {
        run.outcome = code.into();
    }
    run
}

async fn measure_into(run: &mut Run, target: &Target, files: &[PathBuf], device: &str, expert_mib: Option<u64>, cold: bool) -> Result<(), &'static str> {
    let launch = on_device(&target.launch, device)?;
    let env: Vec<(&str, String)> = expert_mib.map(|m| ("KUNO_LLM_EXPERT_MIB", m.to_string())).into_iter().collect();
    let baseline = used_bytes(device).await;
    let available = available_bytes();
    if cold {
        uncache(files);
    }
    let (first, measured) = target.probe.requests();
    let started = Instant::now();
    let mut worker = crate::native_text::start(&launch, &env).await?;
    let result = async {
        // Loaded means able to answer: a short request first, since some engines load
        // parts on first use (GLM's experts) or compile; the measured request follows.
        generate(&mut worker, &first).await?;
        let loaded = started.elapsed().as_secs_f64();
        if cold {
            run.load_cold_s = Some(loaded);
        } else {
            run.load_warm_s = Some(loaded);
        }
        let reply = generate(&mut worker, &measured).await?;
        run.prefill_tokens = Some(reply.prompt_tokens);
        run.prefill_tok_s = rate(reply.prompt_tokens, reply.prompt_ns);
        run.decode_tokens = Some(reply.outputs);
        run.decode_tok_s = rate(reply.outputs, reply.eval_ns);
        run.output_correct = Some(target.probe.correct(&reply.text));
        run.ram_bytes = match (available, available_bytes()) {
            (Some(before), Some(now)) => Some(before.saturating_sub(now)),
            _ => None,
        };
        run.vram_bytes = match (used_bytes(device).await, baseline) {
            (Some(now), Some(before)) => Some(now.saturating_sub(before)),
            _ => None,
        };
        if expert_mib.is_none() {
            let started = Instant::now();
            let freed = crate::native_text::free_worker(&mut worker, u64::MAX, 0).await?;
            if freed.vram > 0 {
                run.freeable_bytes = Some(freed.vram);
                run.ram_freeable_bytes = Some(freed.ram_left).filter(|_| freed.parked);
                run.min_vram_bytes = run.vram_bytes.map(|v| v.saturating_sub(freed.experts)).filter(|_| freed.experts > 0);
                run.shrink_s = Some(started.elapsed().as_secs_f64());
                let started = Instant::now();
                let reply = generate(&mut worker, &first).await?;
                run.regrow_reply_s = Some(started.elapsed().as_secs_f64());
                // (A wrong reply after taking the memory back: its output cannot be trusted.)
                if !target.probe.correct_start(&reply.text) {
                    run.output_correct = Some(false);
                }
            }
        }
        Ok::<_, &'static str>(())
    }
    .await;
    stop(worker).await;
    result?;
    if cold {
        let started = Instant::now();
        let mut worker = crate::native_text::start(&launch, &env).await?;
        let answered = generate(&mut worker, &first).await;
        run.load_warm_s = Some(started.elapsed().as_secs_f64());
        stop(worker).await;
        answered?;
    }
    Ok(())
}

/// An image workflow's run on `device`: two generations of a fixed synthetic prompt and seed,
/// the first loading the model (its time less the second's is the load), the second with it
/// resident. `reference`: the same picture from the first card measured; a card whose
/// picture differs from it (PSNR under 30 dB) has its output marked wrong. Returns the
/// picture for later cards to compare with.
pub async fn measure_image(
    runtime: &crate::image_residency::ImageRuntime,
    config: &crate::image_runtime::ImageConfig,
    workflow: &str,
    device: &str,
    reference: Option<&kuno_image::references::Pixels>,
) -> (Run, Option<kuno_image::references::Pixels>) {
    let (width, height, steps) = (512u32, 512u32, 8u32);
    let mut run = Run {
        model: workflow.to_owned(),
        model_fingerprint: fingerprint(&[config.models.clone()]),
        device: device.to_owned(),
        kuno_version: env!("CARGO_PKG_VERSION").to_owned(),
        expert_mib: None,
        outcome: "ok".into(),
        load_cold_s: None,
        load_warm_s: None,
        vram_bytes: None,
        ram_bytes: None,
        prefill_tokens: None,
        prefill_tok_s: None,
        decode_tokens: None,
        decode_tok_s: None,
        work: Some(format!("{width}x{height}, {steps} steps")),
        generate_s: None,
        output_correct: None,
        freeable_bytes: None,
        ram_freeable_bytes: None,
        min_vram_bytes: None,
        shrink_s: None,
        regrow_reply_s: None,
        measured_unix: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()),
    };
    let mut config = config.clone();
    config.pci_address = device.to_owned();
    let recipe = || kuno_protocol::ImageRecipe {
        workflow: workflow.to_owned(),
        prompt: "A red apple on a white table, studio light".into(),
        negative_prompt: String::new(),
        seed: "42".into(),
        width,
        height,
        steps,
        cfg: 4.0,
        attention: Default::default(),
        flow_shift: (workflow == kuno_protocol::QWEN_RECIPE).then_some(3.0),
        reference_images: Vec::new(),
    };
    let Ok(executable) = std::env::current_exe() else {
        run.outcome = "executable_unavailable".into();
        return (run, None);
    };
    let baseline = used_bytes(device).await;
    let available = available_bytes();
    let generate = || async {
        let (mut send, _receive) = tokio::sync::oneshot::channel();
        let (_stop, shutdown) = tokio::sync::watch::channel(false);
        let (previews, _) = tokio::sync::watch::channel(None);
        let started = Instant::now();
        let finished = runtime.run(&executable, &config, recipe(), &mut send, shutdown, previews).await;
        (finished.output, started.elapsed().as_secs_f64())
    };
    let result = async {
        let (first, loading) = generate().await;
        first?;
        run.ram_bytes = match (available, available_bytes()) {
            (Some(before), Some(now)) => Some(before.saturating_sub(now)),
            _ => None,
        };
        run.vram_bytes = match (used_bytes(device).await, baseline) {
            (Some(now), Some(before)) => Some(now.saturating_sub(before)),
            _ => None,
        };
        let (second, resident) = generate().await;
        let picture = second?;
        run.generate_s = Some(resident);
        run.load_warm_s = Some((loading - resident).max(0.0));
        use base64::Engine;
        let pixels = kuno_image::references::decode(&[base64::engine::general_purpose::STANDARD.encode(&picture)])
            .ok()
            .and_then(|mut v| v.pop())
            .ok_or("benchmark_image_unreadable")?;
        run.output_correct = Some(reference.is_none_or(|r| psnr(r, &pixels) >= 30.0));
        Ok::<_, &'static str>(pixels)
    }
    .await;
    let _ = runtime.evict().await;
    match result {
        Ok(pixels) => (run, Some(pixels)),
        Err(code) => {
            run.outcome = code.into();
            (run, None)
        }
    }
}

/// The audio model on `device`: speech of a fixed sentence twice (the first loads the
/// model: its time less the second's is the load), then a transcription of that speech (the
/// check: it gives the sentence back). Two runs: `<collection>/speak` and `/transcribe`.
pub async fn measure_audio(models: &Path, device: &str) -> Vec<Run> {
    const SENTENCE: &str = "The quick brown fox jumps over the lazy dog.";
    let blank = |name: &str| Run {
        model: format!("{}/{name}", kuno_protocol::AUDIO_COLLECTION),
        model_fingerprint: fingerprint(&[models.to_path_buf()]),
        device: device.to_owned(),
        kuno_version: env!("CARGO_PKG_VERSION").to_owned(),
        expert_mib: None,
        outcome: "ok".into(),
        load_cold_s: None,
        load_warm_s: None,
        vram_bytes: None,
        ram_bytes: None,
        prefill_tokens: None,
        prefill_tok_s: None,
        decode_tokens: None,
        decode_tok_s: None,
        work: None,
        generate_s: None,
        output_correct: None,
        freeable_bytes: None,
        ram_freeable_bytes: None,
        min_vram_bytes: None,
        shrink_s: None,
        regrow_reply_s: None,
        measured_unix: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()),
    };
    let (mut speak, mut listen) = (blank("speak"), blank("transcribe"));
    speak.work = Some(format!("speech of a {}-character sentence", SENTENCE.len()));
    let Ok(executable) = std::env::current_exe() else {
        speak.outcome = "executable_unavailable".into();
        return vec![speak];
    };
    let runtime = crate::audio::AudioRuntime::default();
    let baseline = used_bytes(device).await;
    let run = |job: crate::audio::Job| {
        let runtime = &runtime;
        let executable = &executable;
        async move {
            let chunks = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let sink = chunks.clone();
            let started = Instant::now();
            let body = runtime
                .run(executable, models, Some(device), job, std::future::pending(), move |b| {
                    sink.lock().map(|mut c| c.extend(b)).is_ok()
                })
                .await?;
            let pcm = std::mem::take(&mut *chunks.lock().map_err(|_| "audio_worker_failed")?);
            Ok::<_, &'static str>((body, pcm, started.elapsed().as_secs_f64()))
        }
    };
    let speech = || crate::audio::Job::Speak { text: SENTENCE.into(), language: Some("en".into()), voice: None, seed: 7 };
    let result = async {
        let (_, _, loading) = run(speech()).await?;
        speak.vram_bytes = match (used_bytes(device).await, baseline) {
            (Some(now), Some(before)) => Some(now.saturating_sub(before)),
            _ => None,
        };
        let (_, pcm, resident) = run(speech()).await?;
        speak.generate_s = Some(resident);
        speak.load_warm_s = Some((loading - resident).max(0.0));
        let seconds = pcm.len() as f64 / 2.0 / kuno_audio::SAMPLE_RATE as f64;
        listen.work = Some(format!("transcription of {seconds:.1} s of speech"));
        let mut wav = kuno_audio::wav::header(kuno_audio::SAMPLE_RATE, pcm.len() as u32);
        wav.extend(pcm);
        let (text, _, took) = run(crate::audio::Job::Transcribe { wav, language: Some("en".into()) }).await?;
        listen.generate_s = Some(took);
        let text = String::from_utf8_lossy(&text).to_lowercase();
        let heard = text.contains("fox") && text.contains("dog");
        speak.output_correct = Some(heard);
        listen.output_correct = Some(heard);
        Ok::<_, &'static str>(())
    }
    .await;
    runtime.evict().await;
    if let Err(code) = result {
        speak.outcome = code.into();
        listen.outcome = code.into();
    }
    vec![speak, listen]
}

/// Peak signal-to-noise ratio of two pictures' RGB (0 for different sizes).
fn psnr(a: &kuno_image::references::Pixels, b: &kuno_image::references::Pixels) -> f64 {
    if (a.width, a.height) != (b.width, b.height) || a.rgba.len() != b.rgba.len() {
        return 0.0;
    }
    let (mut sum, mut n) = (0f64, 0f64);
    for (x, y) in a.rgba.chunks(4).zip(b.rgba.chunks(4)) {
        for c in 0..3 {
            let d = x[c] as f64 - y[c] as f64;
            sum += d * d;
            n += 1.0;
        }
    }
    if sum == 0.0 { f64::INFINITY } else { 10.0 * (255.0 * 255.0 / (sum / n)).log10() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_count_continues_with_the_next_number() {
        assert!(Probe::Count.correct_start("4, 5,"));
        assert!(Probe::Count.correct_start(" 4"));
        assert!(!Probe::Count.correct_start("5, 6"));
        assert!(!Probe::Count.correct_start(""));
    }

    #[test]
    fn the_count_check_wants_the_next_three_numbers() {
        assert!(continues_count(" 401, 402, 403, 404", 400));
        assert!(continues_count("401, 402, 403", 400));
        assert!(!continues_count(" 401, 402, 404", 400));
        assert!(!continues_count(" 401, 402", 400));
        assert!(!continues_count(" garbage", 400));
        assert_eq!(counting(3), "1, 2, 3,");
    }

    #[test]
    fn the_synthetic_picture_is_a_png() {
        let png = picture();
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n") && png.ends_with(&[0xae, 0x42, 0x60, 0x82]));
    }

    #[test]
    fn a_new_run_replaces_the_same_model_device_and_budget() {
        let mut store = Store::default();
        let run = |model: &str, mib: Option<u64>, outcome: &str| Run {
            model: model.into(),
            model_fingerprint: String::new(),
            device: "0000:2d:00.0".into(),
            kuno_version: String::new(),
            expert_mib: mib,
            outcome: outcome.into(),
            load_cold_s: None,
            load_warm_s: None,
            vram_bytes: None,
            ram_bytes: None,
            prefill_tokens: None,
            prefill_tok_s: None,
            decode_tokens: None,
            decode_tok_s: None,
            work: None,
            generate_s: None,
            output_correct: None,
            freeable_bytes: None,
            ram_freeable_bytes: None,
            min_vram_bytes: None,
            shrink_s: None,
            regrow_reply_s: None,
            measured_unix: 0,
        };
        store.record(run("a", None, "x"));
        store.record(run("a", Some(0), "x"));
        store.record(run("a", None, "ok"));
        assert_eq!(store.runs.len(), 2);
        assert!(store.runs.iter().any(|r| r.expert_mib.is_none() && r.outcome == "ok"));
    }
}
