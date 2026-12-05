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
    /// Whether the model continued the count correctly (a wrong result on a device means
    /// its output there cannot be trusted).
    pub output_correct: Option<bool>,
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
        output_correct: None,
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

fn on_device(launch: &Launch, pci: &str) -> Result<Launch, &'static str> {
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

async fn generate(worker: &mut Worker, prompt: &str, outputs: u32) -> Result<Reply, &'static str> {
    let request = wire::Generate {
        prompt: Zeroizing::new(prompt.as_bytes().to_vec()),
        outputs,
        context: CONTEXT,
        seed: 0,
        temperature: 0.,
        top_p: 1.,
        min_p: 0.,
        top_k: 1,
        continuation: false,
        images: Vec::new(),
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

fn available_bytes() -> Option<u64> {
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
        output_correct: None,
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
    let started = Instant::now();
    let mut worker = crate::native_text::start(&launch, &env).await?;
    let result = async {
        // Loaded means able to answer: a short request first, since some engines load
        // parts on first use (GLM's experts) or compile; the measured request follows.
        generate(&mut worker, &counting(3), 4).await?;
        let loaded = started.elapsed().as_secs_f64();
        if cold {
            run.load_cold_s = Some(loaded);
        } else {
            run.load_warm_s = Some(loaded);
        }
        let reply = generate(&mut worker, &counting(COUNT_TO), OUTPUTS).await?;
        run.prefill_tokens = Some(reply.prompt_tokens);
        run.prefill_tok_s = rate(reply.prompt_tokens, reply.prompt_ns);
        run.decode_tokens = Some(reply.outputs);
        run.decode_tok_s = rate(reply.outputs, reply.eval_ns);
        run.output_correct = Some(continues_count(&reply.text, COUNT_TO));
        run.ram_bytes = match (available, available_bytes()) {
            (Some(before), Some(now)) => Some(before.saturating_sub(now)),
            _ => None,
        };
        run.vram_bytes = match (used_bytes(device).await, baseline) {
            (Some(now), Some(before)) => Some(now.saturating_sub(before)),
            _ => None,
        };
        Ok::<_, &'static str>(())
    }
    .await;
    stop(worker).await;
    result?;
    if cold {
        let started = Instant::now();
        let mut worker = crate::native_text::start(&launch, &env).await?;
        let answered = generate(&mut worker, &counting(3), 4).await;
        run.load_warm_s = Some(started.elapsed().as_secs_f64());
        stop(worker).await;
        answered?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
            output_correct: None,
            measured_unix: 0,
        };
        store.record(run("a", None, "x"));
        store.record(run("a", Some(0), "x"));
        store.record(run("a", None, "ok"));
        assert_eq!(store.runs.len(), 2);
        assert!(store.runs.iter().any(|r| r.expert_mib.is_none() && r.outcome == "ok"));
    }
}
