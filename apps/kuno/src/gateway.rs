use crate::{
    admission::{Admission, Lease},
    config::Config,
    lifecycle::{Outcome, Span, Stage},
    observe::Observer,
    usage::{Catalog, CatalogModel, Usage, UsageSnapshot},
};
use axum::{
    Json, Router,
    body::Body,
    extract::{Request, State},
    http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use bytes::Bytes;
use http_body::{Body as HttpBody, Frame, SizeHint};
use hyper::body::Incoming;
use hyper_util::{
    client::legacy::{Client, connect::HttpConnector},
    rt::TokioExecutor,
};
use kuno_protocol::{API_VERSION, Status};
use std::{
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context, Poll},
    time::Duration,
};
use tokio::time::Sleep;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestClass {
    Metadata,
    Inference,
    Catalog,
    Opaque,
}

/// Exact method/path allowlist. Unknown methods and paths acquire the same
/// exclusive lease as inference, including future endpoints and mutations.
pub fn classify(method: &Method, path: &str) -> RequestClass {
    if (matches!(*method, Method::GET | Method::HEAD)
        && matches!(
            path,
            "/" | "/api/version" | "/api/tags" | "/api/ps" | "/api/status" | "/v1/models"
        ))
        || (*method == Method::POST && path == "/api/show")
    {
        return RequestClass::Metadata;
    }
    if *method == Method::POST
        && matches!(
            path,
            "/api/chat"
                | "/api/generate"
                | "/api/embed"
                | "/api/embeddings"
                | "/v1/chat/completions"
                | "/v1/completions"
                | "/v1/embeddings"
                | "/v1/responses"
                | "/v1/responses/compact"
                | "/v1/audio/transcriptions"
                | "/v1/messages"
        )
    {
        return RequestClass::Inference;
    }
    if (*method == Method::POST
        && matches!(
            path,
            "/api/pull" | "/api/push" | "/api/create" | "/api/copy"
        ))
        || (*method == Method::DELETE && path == "/api/delete")
    {
        return RequestClass::Catalog;
    }
    RequestClass::Opaque
}

pub struct Gateway {
    config: Config,
    client: Client<HttpConnector, Body>,
    pub admission: Arc<Admission>,
    token: Vec<u8>,
    pub usage: Usage,
    catalog: tokio::sync::Mutex<Option<(std::time::Instant, Catalog)>>,
    managed: Option<crate::pool::Pool>,
    image_shutdown: tokio::sync::watch::Sender<bool>,
    image_requests: Arc<tokio::sync::Semaphore>,
    audio: crate::audio::AudioRuntime,
    image_readiness: Arc<crate::image_access::ImageReadiness>,
    image_fast_attention: bool,
    /// A worker for each `native_text` model, in order.
    native_runtimes: Vec<crate::native_text::Runtime>,
    glm_runtime: crate::native_text::Runtime,
    /// Models served in Ollama's place, each with its worker.
    takeover: Vec<(crate::ollama_models::Model, crate::native_text::Runtime)>,
    image_runtime: crate::image_residency::ImageRuntime,
    vectorize_runtime: crate::native_text::Runtime,
    /// The workflow whose model the vectorize worker holds (changed only under the
    /// admission lease).
    vectorize_loaded: std::sync::Mutex<Option<String>>,
    /// Models protected from being stopped (scheduler names): in use, named in a running
    /// request's `keep_loaded`, or in a window after a reply that ended in a tool call.
    protection: std::sync::Mutex<std::collections::HashMap<String, Guard>>,
    /// Loads under way (by lease): memory they will still take.
    loading: std::sync::Mutex<Vec<(u64, Loading)>>,
    /// Models being reloaded ahead (named in a `keep_loaded`, not loaded).
    reloading: std::sync::Mutex<std::collections::HashSet<String>>,
    /// Preloads started (their ids in `loading`, beside the leases'), and each model's last
    /// failed one: the host's free memory then (tried again once more is free), or `None`:
    /// its engine cannot load parked (not tried again).
    preloads: std::sync::atomic::AtomicU64,
    preload_failed: std::sync::Mutex<std::collections::HashMap<String, Option<u64>>>,
    /// Each native model's CONTROL literals (scheduler name), read once from its tokenizer.
    guards: std::sync::Mutex<std::collections::HashMap<String, Arc<crate::native_text::Guard>>>,
}

/// One model's protection.
struct Guard {
    /// Running requests naming it in `keep_loaded`.
    active: usize,
    /// The end of its window.
    until: Option<std::time::Instant>,
    /// It holds against requests of this priority or lower.
    priority: crate::admission::Priority,
}

/// A load under way: its footprint and the free memory when it started (what it took since
/// shows as less free; the rest is still to come).
struct Loading {
    device: String,
    footprint: crate::scheduler::Footprint,
    vram_then: u64,
    ram_then: u64,
}

/// Where a model runs: its GPU, its launch there, and what it needs.
pub(crate) struct Placement {
    lanes: crate::admission::Lanes,
    launch: crate::native_text::Launch,
    need: crate::scheduler::Need,
    /// Loaded already.
    ready: bool,
}

/// The public route that ends protection windows early (a courtesy; see `release`).
pub const RELEASE_PATH: &str = "/kuno/v1/models/release";

/// The native text models: the configured `native_text` ones and GLM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Native {
    /// A `native_text` model (its index).
    Text(usize),
    Glm,
    /// A model taken over from Ollama (its index in `takeover`).
    Ollama(usize),
    /// Picture to SVG (`svg`): not a chat model, only `/kuno/v1/images/vectorize` runs it.
    Vectorize,
}

/// A native model's request admitted: placed, what was in its way stopped, its `keep_loaded`
/// models protected (call `ended` when it finishes).
struct Admitted {
    lease: Lease,
    placement: Placement,
    keep: Vec<String>,
    priority: crate::admission::Priority,
}

impl Admitted {
    /// The request finished (before its lease ends): the load is over, and its kept models
    /// get their window.
    fn ended(&self, gateway: &Gateway) {
        gateway.loaded(self.lease.id());
        gateway.unhold(&self.keep, self.priority);
    }
}

/// Admits a request for `native` (`workflow`: vectorize's): `release` ends those windows
/// first; `keep` (model names) are protected while it runs and reloaded ahead when not
/// loaded (on their GPU, which this request then avoids if it can).
async fn admit_native(gateway: &Arc<Gateway>, native: Native, workflow: Option<&str>, priority: crate::admission::Priority, keep: &[String], release: &[String]) -> Result<Admitted, &'static str> {
    if !release.is_empty() {
        gateway.release(release);
    }
    let mut kept = Vec::new();
    let mut avoid = Vec::new();
    let mut reload = Vec::new();
    for name in keep {
        let Some(n) = gateway.native_named(name) else { continue };
        let Some((unit, _, device, _)) = gateway.native_identity(n, None) else { continue };
        if !gateway.native(n).resident() && !gateway.native(n).busy() {
            avoid.push(device);
            reload.push(n);
        }
        kept.push(unit);
    }
    gateway.hold(&kept, priority);
    let workflow = workflow.map(str::to_owned);
    let place = gateway.clone();
    let placed = gateway
        .admission
        .acquire_placed(priority, move |view| {
            let (g, avoid, workflow) = (place.clone(), avoid.clone(), workflow.clone());
            async move { g.place_native(native, workflow.as_deref(), priority, &avoid, &view, false).await }
        })
        .await;
    let (lease, placement) = match placed {
        Ok(p) => p,
        Err(code) => {
            gateway.unhold(&kept, priority);
            return Err(code);
        }
    };
    let admitted = Admitted { lease, placement, keep: kept, priority };
    // The kept models reload once this request has its place.
    for n in reload {
        gateway.reload_ahead(n, priority);
    }
    if !admitted.placement.ready {
        if let Err(code) = gateway.settle(&admitted.placement.need, priority, &admitted.placement.lanes, None).await {
            admitted.ended(gateway);
            return Err(code);
        }
        gateway.loading(admitted.lease.id(), &admitted.placement.need, &gateway.free_now().await);
    }
    Ok(admitted)
}

/// How a native reply ended, told by both sides that see it: the response (whether the
/// reply called a tool) and the task running it (done, before its lease ends). A reply that
/// called a tool gets the tool window; while the response has not told yet, a short grace
/// holds (so no other request takes the GPU between the two).
struct Ending {
    unit: String,
    priority: crate::admission::Priority,
    /// (The response's verdict, the task done.)
    state: Mutex<(Option<bool>, bool)>,
}

const ENDING_GRACE: Duration = Duration::from_secs(2);

impl Ending {
    fn new(unit: String, priority: crate::admission::Priority) -> Self {
        Self { unit, priority, state: Mutex::new((None, false)) }
    }
    fn tool_window(gateway: &Gateway) -> Duration {
        Duration::from_secs(gateway.config.tool_window_seconds)
    }
    /// The response's verdict: the reply ended in a tool call or not.
    fn decided(&self, gateway: &Gateway, called: bool) {
        let Ok(mut s) = self.state.lock() else { return };
        if s.0.is_some() {
            return;
        }
        s.0 = Some(called);
        if s.1 {
            if called {
                gateway.window(&self.unit, self.priority, Self::tool_window(gateway));
            } else {
                gateway.unwindow(&self.unit);
            }
        }
    }
    /// The task is done (its lease ends next).
    fn task_done(&self, gateway: &Gateway) {
        let Ok(mut s) = self.state.lock() else { return };
        s.1 = true;
        match s.0 {
            Some(true) => gateway.window(&self.unit, self.priority, Self::tool_window(gateway)),
            Some(false) => {}
            None => gateway.window(&self.unit, self.priority, ENDING_GRACE),
        }
    }
}

/// Routes whose requests may name a native model (read before admission).
const NATIVE_PATHS: &[&str] = &[
    "/api/chat",
    "/api/generate",
    "/api/embed",
    "/api/embeddings",
    "/api/show",
    "/api/create",
    "/api/delete",
    "/api/pull",
    "/api/push",
    "/api/copy",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/responses",
    "/v1/messages",
];

/// Runs `request` on `native`, pausing for higher-priority requests: when one asks for this
/// request's GPU, the worker ends the reply after its current token, the GPU is given up, and
/// once admitted again (at this request's priority, possibly on another GPU, its model
/// reloaded) the reply continues from the prompt and the text so far, on the same response
/// (kept alive meanwhile). Nothing of it leaves memory. `slot`: the request's admission (the
/// current one when this returns; none if it could not be admitted again). Whether the
/// worker settled cleanly.
async fn run_resumable(
    gateway: &Arc<Gateway>,
    native: Native,
    slot: &mut Option<Admitted>,
    request: crate::native_protocol::Generate,
    sender: tokio::sync::mpsc::Sender<crate::native_text::Event>,
    keep: &[String],
) -> bool {
    use crate::native_text::Event;
    let runtime = gateway.native(native);
    let total = request.outputs;
    let prompt = request.prompt.clone();
    let images: Vec<zeroize::Zeroizing<Vec<u8>>> = request.images.clone();
    let (context, seed, temperature, top_p, min_p, top_k, skip) = (request.context, request.seed, request.temperature, request.top_p, request.min_p, request.top_k, request.skip);
    let mut text = zeroize::Zeroizing::new(Vec::new());
    let mut produced = 0u32;
    let mut sum: Option<crate::native_text::Metrics> = None;
    let mut request = Some(request);
    loop {
        let Some(admitted) = slot.as_mut() else { return true };
        let (yields, launch, priority) = (admitted.lease.yields(), admitted.placement.launch.clone(), admitted.priority);
        let (inner, mut events) = tokio::sync::mpsc::channel(4);
        let Some(this) = request.take() else { return true };
        let relay = async {
            let mut done = None;
            while let Some(event) = events.recv().await {
                match event {
                    Event::Text(bytes) => {
                        text.extend_from_slice(&bytes);
                        let _ = sender.send(Event::Text(bytes)).await;
                    }
                    Event::Done(m) => done = Some(m),
                    other => {
                        let _ = sender.send(other).await;
                    }
                }
            }
            done
        };
        // Asked to make way: the worker is told (again every half second, as a load or a
        // prompt may still be under way) until the reply ends.
        let (settled, done) = {
            let both = async { tokio::join!(runtime.run(&launch, this, inner), relay) };
            tokio::pin!(both);
            loop {
                tokio::select! {
                    r = &mut both => break r,
                    () = yields.wait() => {
                        runtime.interrupt();
                        tokio::select! {
                            r = &mut both => break r,
                            () = tokio::time::sleep(Duration::from_millis(500)) => {}
                        }
                    }
                }
            }
        };
        let Some(m) = done else { return settled };
        produced += m.outputs;
        sum = Some(match sum.take() {
            None => m,
            Some(s) => crate::native_text::Metrics {
                prompt: s.prompt,
                outputs: s.outputs + m.outputs,
                load_ns: s.load_ns + m.load_ns,
                prompt_ns: s.prompt_ns + m.prompt_ns,
                eval_ns: s.eval_ns + m.eval_ns,
                total_ns: s.total_ns + m.total_ns,
                eos: m.eos,
            },
        });
        let paused = settled && yields.asked() && !sum.as_ref().is_some_and(|s| s.eos) && produced < total;
        if !paused {
            if let Some(s) = sum {
                let _ = sender.send(Event::Done(s)).await;
            }
            return settled;
        }
        // Paused: the GPU given up (cleanly), then this request waits its turn again.
        if let Some(mut old) = slot.take() {
            old.ended(gateway);
            old.lease.complete();
        }
        let readmit = admit_native(gateway, native, None, priority, keep, &[]);
        tokio::pin!(readmit);
        let next = loop {
            tokio::select! {
                a = &mut readmit => break a,
                () = tokio::time::sleep(Duration::from_secs(5)) => {
                    // (A client gone: nothing to resume for.)
                    if sender.send(Event::Idle).await.is_err() {
                        return true;
                    }
                }
            }
        };
        let mut next = match next {
            Ok(a) => a,
            Err(code) => {
                let _ = sender.send(Event::Failed(code)).await;
                return true;
            }
        };
        if let Err(code) = next.lease.dispatched() {
            next.ended(gateway);
            let _ = sender.send(Event::Failed(code)).await;
            return true;
        }
        *slot = Some(next);
        let mut whole = zeroize::Zeroizing::new(prompt.to_vec());
        whole.extend_from_slice(&text);
        request = Some(crate::native_protocol::Generate {
            prompt: whole,
            outputs: total - produced,
            context,
            seed: seed.wrapping_add(u64::from(produced)),
            temperature,
            top_p,
            min_p,
            top_k,
            continuation: true,
            images: images.clone(),
            free: None,
            free_ram: None,
            skip,
            cache_key: None,
        });
    }
}

/// How the scheduler stops a resident.
enum Stop {
    Native(Native),
    Image,
    /// Ollama's workers on a GPU.
    Ollama(String),
}

/// What the benchmark measured for `model` on `device` with the engine's defaults, if the
/// run was good and (given the launch) the model's files are the ones measured.
fn measured(store: &crate::benchmark::Store, model: &str, device: &str, launch: Option<&crate::native_text::Launch>) -> Option<crate::scheduler::Footprint> {
    let fingerprint = launch.map(|l| crate::benchmark::fingerprint(&crate::benchmark::files(l)));
    let run = store.runs.iter().find(|r| {
        r.model == model
            && r.device.eq_ignore_ascii_case(device)
            && r.expert_mib.is_none()
            && r.outcome == "ok"
            && r.output_correct != Some(false)
            && fingerprint.as_ref().is_none_or(|f| *f == r.model_fingerprint)
    })?;
    let vram = run.vram_bytes?;
    // (The least it loads in: measured as its experts gave up all they could, else with no
    // experts on the GPU, run correct, of the same files.)
    let bare = store
        .runs
        .iter()
        .find(|r| {
            r.model == model
                && r.device.eq_ignore_ascii_case(device)
                && r.expert_mib == Some(0)
                && r.outcome == "ok"
                && r.output_correct == Some(true)
                && fingerprint.as_ref().is_none_or(|f| *f == r.model_fingerprint)
        })
        .and_then(|r| r.vram_bytes);
    let min_vram = [run.min_vram_bytes, bare].into_iter().flatten().min().unwrap_or(vram).min(vram);
    Some(crate::scheduler::Footprint {
        vram,
        min_vram,
        ram: run.ram_bytes.unwrap_or(0),
        load_s: run.load_warm_s.or(run.load_cold_s).unwrap_or(30.0),
    })
}

/// The device bytes a native model gives up without unloading, as its benchmark measured it:
/// what its engine freed when asked for everything, else its memory with the engine's
/// defaults less that with no experts on the device (runs correct, of the same files).
/// None: never measured so, or nothing to give.
fn shrink(store: &crate::benchmark::Store, model: &str, device: &str, launch: Option<&crate::native_text::Launch>) -> Option<u64> {
    let fingerprint = launch.map(|l| crate::benchmark::fingerprint(&crate::benchmark::files(l)));
    let run = |experts: Option<u64>| {
        store.runs.iter().find(|r| {
            r.model == model
                && r.device.eq_ignore_ascii_case(device)
                && r.expert_mib == experts
                && r.outcome == "ok"
                && r.output_correct == Some(true)
                && fingerprint.as_ref().is_none_or(|f| *f == r.model_fingerprint)
        })
    };
    let full = run(None)?;
    // (Measured by asking the engine; else the default's GPU memory less the run without
    // experts on the GPU.)
    if let Some(b) = full.freeable_bytes {
        return Some(b).filter(|&b| b > 0);
    }
    let least = run(Some(0))?.vram_bytes?;
    Some(full.vram_bytes?.saturating_sub(least)).filter(|&b| b > 0)
}

/// The host memory a model can give up parked, as its benchmark measured it.
fn ram_shrink(store: &crate::benchmark::Store, model: &str, device: &str, launch: Option<&crate::native_text::Launch>) -> Option<u64> {
    let fingerprint = launch.map(|l| crate::benchmark::fingerprint(&crate::benchmark::files(l)));
    store
        .runs
        .iter()
        .find(|r| {
            r.model == model
                && r.device.eq_ignore_ascii_case(device)
                && r.expert_mib.is_none()
                && r.outcome == "ok"
                && r.output_correct == Some(true)
                && fingerprint.as_ref().is_none_or(|f| *f == r.model_fingerprint)
        })?
        .ram_freeable_bytes
        .filter(|&b| b > 0)
}

/// Free memory now: each GPU's (as its driver reports it) and the host's available RAM.
async fn live_free() -> crate::scheduler::Free {
    let vram = crate::resources::hardware()
        .await
        .unwrap_or_default()
        .into_iter()
        .filter_map(|g| {
            let m = g.memory?;
            let free = m.free_bytes.or_else(|| m.used_bytes.map(|u| m.total_bytes.saturating_sub(u)))?;
            Some((g.pci_address, free))
        })
        .collect();
    // (RAM: what a load may take, the host's reserve kept: kuno_image::host_memory.)
    crate::scheduler::Free { vram, ram: kuno_image::host_memory::room().unwrap_or(0) }
}

impl Gateway {
    pub fn new(config: Config, token: &str) -> Result<Arc<Self>, &'static str> {
        let admission = Admission::new(
            config.max_waiting,
            Duration::from_secs(config.queue_timeout_seconds),
        );
        Self::with_admission(config, token, admission, false)
    }

    pub fn persistent(config: Config, token: &str) -> Result<Arc<Self>, &'static str> {
        config.validate()?;
        let admission = Admission::persistent(
            config.max_waiting,
            Duration::from_secs(config.queue_timeout_seconds),
            &config.state_dir,
        )?;
        Self::with_admission(config, token, admission, true)
    }

    fn with_admission(
        config: Config,
        token: &str,
        admission: Arc<Admission>,
        persistent: bool,
    ) -> Result<Arc<Self>, &'static str> {
        let takeover = match &config.ollama_takeover {
            Some(t) => {
                let (models, skipped) = crate::ollama_models::load(t);
                for (name, code) in skipped {
                    eprintln!("kuno: {name} stays with Ollama ({code})");
                }
                models.into_iter().map(|m| (m, Default::default())).collect()
            }
            None => Vec::new(),
        };
        config.validate()?;
        if token.len() < 32
            || token.len() > 256
            || !token
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        {
            return Err("control_token_must_be_32_to_256_url_safe_characters");
        }
        let mut connector = HttpConnector::new();
        connector.set_connect_timeout(Some(Duration::from_secs(10)));
        let client = Client::builder(TokioExecutor::new())
            // A request may mutate state or start inference. Never replay it.
            .retry_canceled_requests(false)
            // Each request owns its connection: dropping an unfinished body
            // closes that upstream connection instead of recycling it.
            .pool_max_idle_per_host(0)
            .build(connector);
        let usage = Usage::open(persistent.then_some(config.state_dir.as_path()))?;
        let managed = config
            .managed
            .clone()
            .map(|managed| {
                crate::pool::Pool::new(
                    managed,
                    config.upstream,
                    persistent.then_some(config.state_dir.as_path()),
                    config.max_waiting,
                    Duration::from_secs(config.queue_timeout_seconds),
                )
            })
            .transpose()?;
        // The embedded engine takes fast attention per request (int8 queries and keys on the
        // Intel and NVIDIA kernels; other GPUs run standard attention for it).
        let image_fast_attention = crate::image_engine::EMBEDDED_ENGINE;
        let image_readiness =
            crate::image_access::ImageReadiness::new(config.image.as_ref(), image_fast_attention);
        let native_runtimes = config.native_text.iter().map(|_| Default::default()).collect();
        Ok(Arc::new(Self {
            config,
            client,
            admission,
            token: format!("Bearer {token}").into_bytes(),
            usage,
            catalog: tokio::sync::Mutex::new(None),
            managed,
            image_shutdown: tokio::sync::watch::channel(false).0,
            image_requests: Arc::new(tokio::sync::Semaphore::new(2)),
            audio: crate::audio::AudioRuntime::default(),
            image_readiness,
            image_fast_attention,
            native_runtimes,
            glm_runtime: Default::default(),
            takeover,
            image_runtime: Default::default(),
            vectorize_runtime: Default::default(),
            vectorize_loaded: Default::default(),
            protection: Default::default(),
            loading: Default::default(),
            reloading: Default::default(),
            preloads: Default::default(),
            preload_failed: Default::default(),
            guards: Default::default(),
        }))
    }

    pub async fn initialize_workers(&self) -> Result<(), &'static str> {
        // Image prerequisites affect image availability, never healthy Ollama
        // forwarding. Generation checks them again before touching inference.
        self.image_readiness
            .snapshot(self.config.image.clone())
            .await;
        if let Some(pool) = &self.managed {
            pool.initialize().await?;
        }
        Ok(())
    }
    pub fn stop_images(&self) {
        self.image_shutdown.send_replace(true);
    }
    pub async fn evict_native_text(&self) -> Result<(), &'static str> {
        for r in &self.native_runtimes {
            r.evict().await?;
        }
        self.glm_runtime.evict().await?;
        for (_, r) in &self.takeover {
            r.evict().await?;
        }
        self.vectorize_runtime.evict().await?;
        Ok(())
    }
    /// Whether any native model is configured (Kuno's own, GLM, or taken over from Ollama).
    fn natives_configured(&self) -> bool {
        !self.config.native_text.is_empty() || self.config.glm.is_some() || !self.takeover.is_empty()
    }
    fn native(&self, native: Native) -> &crate::native_text::Runtime {
        match native {
            Native::Text(i) => &self.native_runtimes[i],
            Native::Glm => &self.glm_runtime,
            Native::Ollama(i) => &self.takeover[i].1,
            Native::Vectorize => &self.vectorize_runtime,
        }
    }
    /// The language model a scheduler name is (`text:<model>`), if any.
    fn native_unit(&self, unit: &str) -> Option<Native> {
        [Native::Glm].into_iter().chain((0..self.native_runtimes.len()).map(Native::Text)).chain((0..self.takeover.len()).map(Native::Ollama)).find(|&n| self.native_identity(n, None).is_some_and(|(u, ..)| u == unit))
    }
    /// The native model a request names, if any.
    fn native_named(&self, name: &str) -> Option<Native> {
        if let Some(i) = self.config.native_text.iter().position(|c| c.model == name) {
            Some(Native::Text(i))
        } else if self.config.glm.as_ref().is_some_and(|c| c.model == name || c.funky_name().as_deref() == Some(name)) {
            Some(Native::Glm)
        } else {
            self.takeover.iter().position(|(m, _)| m.name == name).map(Native::Ollama)
        }
    }
    /// Catalog entries (`/api/tags` form) and names of the native models.
    fn native_catalog_entries(&self) -> Vec<(String, serde_json::Value)> {
        let mut v = Vec::new();
        for c in &self.config.native_text {
            v.push((c.model.clone(), c.metadata()));
        }
        if let Some(c) = &self.config.glm {
            v.push((c.model.clone(), c.metadata()));
            if let Some(funky) = c.funky_name() {
                v.push((funky.clone(), c.metadata_as(&funky)));
            }
        }
        v
    }
    pub async fn evict_images(&self) -> Result<(), &'static str> {
        self.image_runtime.evict().await
    }

    /// A native model's name for the scheduler, its name in the benchmarks, its GPU and its
    /// launch (`workflow`: the vectorize workflow).
    fn native_identity(&self, native: Native, workflow: Option<&str>) -> Option<(String, String, String, crate::native_text::Launch)> {
        match native {
            Native::Text(i) => {
                let c = &self.config.native_text[i];
                Some((format!("text:{}", c.model), c.model.clone(), c.pci_address.clone(), c.launch()))
            }
            Native::Glm => {
                let c = self.config.glm.as_ref()?;
                Some((format!("text:{}", c.model), c.model.clone(), c.pci_address.clone(), c.launch().ok()?))
            }
            Native::Ollama(i) => {
                let m = &self.takeover[i].0;
                Some((format!("text:{}", m.name), m.name.clone(), m.pci_address.clone(), m.launch().ok()?))
            }
            Native::Vectorize => {
                let id = match workflow {
                    Some(id) => id.to_owned(),
                    None => self.vectorize_loaded.lock().ok()?.clone()?,
                };
                let model = self.config.vectorize.as_ref()?.workflows.get(&id)?;
                let launch = model.launch(crate::vectorize::workflow(&id)?).ok()?;
                Some((format!("vectorize:{id}"), id, model.pci_address.clone(), launch))
            }
        }
    }

    /// What the loaded models are (for the scheduler), each with how to stop it: busy when
    /// a request holds their GPU (`view`) or protected against `priority` (but `own`).
    async fn residents(&self, store: &crate::benchmark::Store, priority: crate::admission::Priority, own: &str, view: Option<&crate::admission::View>) -> Vec<(crate::scheduler::Resident, Stop)> {
        let mut out = Vec::new();
        let natives = [Native::Glm, Native::Vectorize]
            .into_iter()
            .chain((0..self.native_runtimes.len()).map(Native::Text))
            .chain((0..self.takeover.len()).map(Native::Ollama));
        for n in natives {
            let runtime = self.native(n);
            let busy = runtime.busy();
            if !runtime.resident() && !busy {
                continue;
            }
            let Some((unit, model, configured, launch)) = self.native_identity(n, None) else {
                continue;
            };
            let device = runtime.device().unwrap_or(configured);
            let shrinkable = shrink(store, &model, &device, Some(&launch)).map_or(0, |b| runtime.shrinkable(b));
            // (Measured 2026-12-06: models giving up host memory for each other, then computing
            // from the file and reading back slowly, served requests later than unloading. Now
            // given whole and read back at the disk's speed: being measured again.)
            // Host memory it can give up while parked (experts left in the file, read back before
            // it runs): another model shares the host with it instead of unloading it. Measured
            // 2026-12-08 against unloading on a GLM/Qwen4 mix: 19% less time, no errors.
            // (An expert cache: its benchmark saw it give memory up.)
            let grows = !runtime.parked() && shrink(store, &model, &device, Some(&launch)).is_some();
            let ram_shrinkable = ram_shrink(store, &model, &device, Some(&launch)).map_or(0, |b| runtime.ram_shrinkable(b));
            out.push((
                crate::scheduler::Resident {
                    unit,
                    footprint: measured(store, &model, &device, Some(&launch)),
                    device: Some(device),
                    busy,
                    idle_s: runtime.idle_s(),
                    gpu_only: false,
                    shrinkable,
                    parked: runtime.parked(),
                    ram_shrinkable,
                    grows,
                },
                Stop::Native(n),
            ));
        }
        if let Some(device) = self.image_runtime.resident_device().await {
            out.push((
                crate::scheduler::Resident { unit: "image".into(), device: Some(device), footprint: None, busy: false, idle_s: 0.0, gpu_only: false, shrinkable: 0, parked: false, ram_shrinkable: 0, grows: false },
                Stop::Image,
            ));
        }
        if let Some(pool) = &self.managed {
            let spilled = pool.spilled_devices();
            for device in pool.running_devices() {
                // (One holding a model partly in host memory holds RAM too.)
                let gpu_only = !spilled.iter().any(|d| d.eq_ignore_ascii_case(&device));
                out.push((
                    crate::scheduler::Resident { unit: format!("ollama:{device}"), device: Some(device.clone()), footprint: None, busy: false, idle_s: 0.0, gpu_only, shrinkable: 0, parked: false, ram_shrinkable: 0, grows: false },
                    Stop::Ollama(device),
                ));
            }
        }
        for (r, _) in &mut out {
            if r.unit != own && self.protected(&r.unit, priority) {
                r.busy = true;
            }
            if let (Some(view), Some(d)) = (view, &r.device)
                && view.held(d)
            {
                r.busy = true;
            }
        }
        out
    }

    /// Free memory now, less what loads under way will still take.
    async fn free_now(&self) -> crate::scheduler::Free {
        let mut free = live_free().await;
        if let Ok(loading) = self.loading.lock() {
            for (_, l) in loading.iter() {
                if let Some((_, f)) = free.vram.iter_mut().find(|(d, _)| d.eq_ignore_ascii_case(&l.device)) {
                    let taken = l.vram_then.saturating_sub(*f);
                    *f = f.saturating_sub(l.footprint.vram.saturating_sub(taken));
                }
                let taken = l.ram_then.saturating_sub(free.ram);
                free.ram = free.ram.saturating_sub(l.footprint.ram.saturating_sub(taken));
            }
        }
        free
    }

    /// Where `native` can run now (docs/kuno-scheduler.md, "Deciding where a request runs"):
    /// where it is loaded; else its configured GPU, stopping residents not protected against
    /// `priority`; else another GPU the benchmark verified it on, fastest first (`avoid`:
    /// GPUs tried last, where a `keep_loaded` model will reload). `preferred_only`: its
    /// configured GPU or nothing (a reload ahead). Never measured there: every GPU.
    async fn place_native(self: &Arc<Self>, native: Native, workflow: Option<&str>, priority: crate::admission::Priority, avoid: &[String], view: &crate::admission::View, preferred_only: bool) -> crate::admission::Attempt<Placement> {
        use crate::admission::{Attempt, Lanes};
        use crate::scheduler::Plan;
        let Some((unit, model, preferred, launch)) = self.native_identity(native, workflow) else {
            return Attempt::Fail("native_text_unavailable");
        };
        let store = crate::benchmark::Store::load(&self.config.state_dir);
        let residents: Vec<_> = self.residents(&store, priority, &unit, Some(view)).await.into_iter().map(|(r, _)| r).collect();
        // Parked: on its GPU again, room made there as for a load (its RAM it holds already).
        if let Some(r) = residents.iter().find(|r| r.unit == unit && r.parked) {
            let device = r.device.clone().unwrap_or(preferred);
            let lanes = Lanes::Devices(vec![device.clone()]);
            let (Ok(launch), Some(footprint)) = (crate::benchmark::on_device(&launch, &device), r.footprint) else {
                return Attempt::Fail("native_text_unavailable");
            };
            if !view.free(&device) || self.waiting_out(&residents, &unit, &device, priority) {
                return Attempt::Wait(lanes);
            }
            // (The host memory it gave up parked that it needs back to run.)
            let runtime = self.native(native);
            let free = self.free_now().await;
            let need = crate::scheduler::Need { unit, device: device.clone(), footprint: Some(crate::scheduler::Footprint { ram: runtime.ram_needed(), ..footprint }) };
            return match crate::scheduler::plan(&need, &residents, &free) {
                Plan::Wait => Attempt::Wait(lanes),
                Plan::Evict(units) => {
                    // What it stops elsewhere (for RAM) is its too.
                    let mut held = vec![device.clone()];
                    for r in residents.iter().filter(|r| units.contains(&r.unit)) {
                        if let Some(d) = &r.device
                            && !held.iter().any(|l| l.eq_ignore_ascii_case(d))
                        {
                            held.push(d.clone());
                        }
                    }
                    if !held.iter().all(|d| view.free(d)) {
                        return Attempt::Wait(Lanes::Devices(held));
                    }
                    let lanes = Lanes::Devices(held);
                    Attempt::Go(lanes.clone(), Placement { lanes, launch, need, ready: false })
                }
                Plan::Ready | Plan::Load | Plan::Shrink(_) => Attempt::Go(lanes.clone(), Placement { lanes, launch, need, ready: false }),
            };
        }
        // Loaded: there (its GPU free of other requests).
        if let Some(r) = residents.iter().find(|r| r.unit == unit) {
            let device = r.device.clone().unwrap_or(preferred);
            let lanes = Lanes::Devices(vec![device.clone()]);
            let Ok(launch) = crate::benchmark::on_device(&launch, &device) else {
                return Attempt::Fail("native_text_unavailable");
            };
            let need = crate::scheduler::Need { unit, device: device.clone(), footprint: None };
            if !view.free(&device) {
                return Attempt::Wait(lanes);
            }
            // (Its experts grow into the GPU's free room: idle models there go first, so it
            // runs whole; one only briefly protected is waited out, as for a load.)
            if r.grows {
                let others: Vec<_> = residents.iter().filter(|o| !o.parked).cloned().collect();
                if self.waiting_out(&others, &need.unit, &device, priority) {
                    return Attempt::Wait(lanes);
                }
            }
            let ready = !matches!(crate::scheduler::plan(&need, &residents, &self.free_now().await), Plan::Evict(_) | Plan::Shrink(_));
            return Attempt::Go(lanes.clone(), Placement { lanes, launch, need, ready });
        }
        let free = self.free_now().await;
        let Some(footprint) = measured(&store, &model, &preferred, Some(&launch)) else {
            // Never measured: everything else stops (as before the scheduler), once nothing
            // protected is in the way.
            let need = crate::scheduler::Need { unit, device: preferred, footprint: None };
            if view.held.is_empty() && view.reserved.is_empty() && crate::scheduler::plan(&need, &residents, &free) != Plan::Wait {
                return Attempt::Go(Lanes::All, Placement { lanes: Lanes::All, launch, need, ready: false });
            }
            return Attempt::Wait(Lanes::All);
        };
        let mut candidates = vec![(preferred.clone(), footprint)];
        if !preferred_only {
            let mut others: Vec<(String, crate::scheduler::Footprint, f64)> = store
                .runs
                .iter()
                .filter(|r| r.model == model && r.expert_mib.is_none() && r.output_correct == Some(true) && !r.device.eq_ignore_ascii_case(&preferred))
                .filter_map(|r| Some((r.device.clone(), measured(&store, &model, &r.device, Some(&launch))?, r.decode_tok_s.unwrap_or(0.0))))
                .collect();
            others.sort_by(|a, b| b.2.total_cmp(&a.2));
            candidates.extend(others.into_iter().map(|(d, f, _)| (d, f)));
            // GPUs a kept model will reload to: last.
            candidates.sort_by_key(|(d, _)| avoid.iter().any(|a| a.eq_ignore_ascii_case(d)));
        }
        for (device, footprint) in candidates {
            if !view.free(&device) || self.waiting_out(&residents, &unit, &device, priority) {
                continue;
            }
            let need = crate::scheduler::Need { unit: unit.clone(), device: device.clone(), footprint: Some(footprint) };
            let mut lanes = vec![device.clone()];
            match crate::scheduler::plan(&need, &residents, &free) {
                Plan::Wait => continue,
                Plan::Evict(units) => {
                    // What it stops elsewhere (for RAM) is its too.
                    for r in residents.iter().filter(|r| units.contains(&r.unit)) {
                        if let Some(d) = &r.device
                            && !lanes.iter().any(|l| l.eq_ignore_ascii_case(d))
                        {
                            lanes.push(d.clone());
                        }
                    }
                    if !lanes.iter().all(|d| view.free(d)) {
                        continue;
                    }
                }
                // (Shrinks happen on the same GPU: its lane is held already.)
                Plan::Ready | Plan::Load | Plan::Shrink(_) => {}
            }
            let Ok(launch) = crate::benchmark::on_device(&launch, &device) else {
                continue;
            };
            let lanes = Lanes::Devices(lanes);
            return Attempt::Go(lanes.clone(), Placement { lanes, launch, need, ready: false });
        }
        // Its GPU running another model's request: loaded parked meanwhile.
        if !preferred_only && view.held(&preferred) {
            self.preload(native, &unit, &preferred, &launch, footprint, &free);
        }
        Attempt::Wait(Lanes::Devices(vec![preferred]))
    }

    /// Loads `native` parked on `device` (its experts into host memory; the device's share
    /// left in the file), while another model's request holds that GPU: once it ends, the
    /// model only unparks (the device's share read straight there) instead of loading
    /// whole. Only when the host has room for it as things are (nothing is stopped or asked
    /// for it), for engines that park, once at a time, and after a failure only once the
    /// host has more memory free than then.
    fn preload(self: &Arc<Self>, native: Native, unit: &str, device: &str, launch: &crate::native_text::Launch, footprint: crate::scheduler::Footprint, free: &crate::scheduler::Free) {
        // (Language models only: a worker that cannot load parked says so, not tried again.)
        if native == Native::Vectorize {
            return;
        }
        let runtime = self.native(native);
        if runtime.resident() || runtime.busy() {
            return;
        }
        if footprint.ram == 0 || footprint.ram + crate::scheduler::RAM_MARGIN > free.ram {
            return;
        }
        // (Failed before: not until the host has more memory free than then.)
        if self.preload_failed.lock().is_ok_and(|f| f.get(unit).is_some_and(|then| then.is_none_or(|ram| free.ram < ram + crate::scheduler::RAM_MARGIN))) {
            return;
        }
        let ram_then = free.ram;
        let Ok(launch) = crate::benchmark::on_device(launch, device) else { return };
        let need = crate::scheduler::Need { unit: unit.to_owned(), device: device.to_owned(), footprint: Some(crate::scheduler::Footprint { vram: 0, min_vram: 0, ..footprint }) };
        let id = (1 << 63) | self.preloads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.loading(id, &need, free);
        let gateway = self.clone();
        let unit = unit.to_owned();
        tokio::spawn(async move {
            let started = std::time::Instant::now();
            let result = gateway.native(native).preload(&launch, footprint.ram).await;
            gateway.loaded(id);
            if let Ok(mut f) = gateway.preload_failed.lock() {
                match result {
                    Ok(()) => f.remove(&unit),
                    Err("native_preload_unsupported") => f.insert(unit.clone(), None),
                    Err(_) => f.insert(unit.clone(), Some(ram_then)),
                };
            }
            // (Units and sizes only.)
            eprintln!("kuno: native_preload unit={unit} host_mib={} secs={:.1} result={}", footprint.ram >> 20, started.elapsed().as_secs_f64(), result.err().unwrap_or("ok"));
            gateway.admission.wake();
        });
    }

    /// Stops what is in the way of `need` within the lanes a request holds (asking again with
    /// fresh numbers until it fits; what is outside them, busy or protected stays). `own`: a
    /// resident the caller manages itself (the image worker for a picture), left out.
    async fn settle(&self, need: &crate::scheduler::Need, priority: crate::admission::Priority, lanes: &crate::admission::Lanes, own: Option<&str>) -> Result<(), &'static str> {
        if let Some(pool) = &self.managed {
            if pool.recovery_required() {
                return Err("resource_recovery_required");
            }
            pool.release_catalog().await?;
        }
        let store = crate::benchmark::Store::load(&self.config.state_dir);
        for _ in 0..32 {
            let mut residents = self.residents(&store, priority, &need.unit, None).await;
            residents.retain(|(r, _)| Some(r.unit.as_str()) != own);
            for (r, _) in &mut residents {
                if r.device.as_deref().is_some_and(|d| !lanes.touches(d)) {
                    r.busy = true;
                }
            }
            let list: Vec<_> = residents.iter().map(|(r, _)| r.clone()).collect();
            let free = self.free_now().await;
            let planned = crate::scheduler::plan(need, &list, &free);
            // (Units and sizes only.)
            eprintln!(
                "kuno: plan unit={} need_vram_mib={} need_ram_mib={} free_ram_mib={} residents={} result={:?}",
                need.unit,
                need.footprint.map_or(0, |f| f.vram >> 20),
                need.footprint.map_or(0, |f| f.ram >> 20),
                free.ram >> 20,
                list.iter().map(|r| format!("{}(busy={},parked={},ram_give_mib={})", r.unit, r.busy, r.parked, r.ram_shrinkable >> 20)).collect::<Vec<_>>().join(","),
                planned
            );
            let units = match planned {
                crate::scheduler::Plan::Evict(units) => units,
                crate::scheduler::Plan::Shrink(asks) => {
                    // (A worker that gives less is marked rigid: the next round stops it.)
                    for a in asks {
                        if let Some((_, Stop::Native(n))) = residents.iter().find(|(r, _)| r.unit == a.unit) {
                            let freed = match self.native(*n).free_device(a.vram, a.ram).await {
                                Ok(f) => f,
                                Err(code) => {
                                    // (Its worker is gone: the next round plans without it.)
                                    eprintln!("kuno: native_shrink_failed unit={} for={} code={code}", a.unit, need.unit);
                                    continue;
                                }
                            };
                            eprintln!(
                                "kuno: native_shrink unit={} for={} asked_mib={} freed_mib={} asked_ram_mib={} freed_ram_mib={} parked={}",
                                a.unit,
                                need.unit,
                                a.vram >> 20,
                                freed.vram >> 20,
                                a.ram >> 20,
                                freed.ram >> 20,
                                freed.parked
                            );
                        }
                    }
                    continue;
                }
                crate::scheduler::Plan::Load => {
                    // Loading in less device memory than measured (beside another model): its
                    // host memory kept to what it holds loaded alone (device-visible host
                    // memory is capped by the driver).
                    let free_vram = free.vram.iter().find(|(d, _)| d.eq_ignore_ascii_case(&need.device)).map_or(0, |(_, f)| *f);
                    if let (Some(f), Some(n)) = (need.footprint, self.native_unit(&need.unit))
                        && f.ram > 0
                        && f.vram + crate::scheduler::VRAM_MARGIN > free_vram
                    {
                        self.native(n).load_within(f.ram);
                    }
                    return Ok(());
                }
                _ => return Ok(()),
            };
            for (r, stop) in &residents {
                if !units.contains(&r.unit) {
                    continue;
                }
                match stop {
                    Stop::Native(n) => self.native(*n).evict().await?,
                    Stop::Image => self.image_runtime.evict().await?,
                    Stop::Ollama(device) => {
                        if let Some(pool) = &self.managed {
                            pool.stop_device(device).await?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// A load under way for the lease `id` (until `loaded`).
    fn loading(&self, id: u64, need: &crate::scheduler::Need, free: &crate::scheduler::Free) {
        let Some(footprint) = need.footprint else { return };
        let vram_then = free.vram.iter().find(|(d, _)| d.eq_ignore_ascii_case(&need.device)).map_or(0, |(_, f)| *f);
        if let Ok(mut l) = self.loading.lock() {
            l.push((id, Loading { device: need.device.clone(), footprint, vram_then, ram_then: free.ram }));
        }
    }
    fn loaded(&self, id: u64) {
        if let Ok(mut l) = self.loading.lock() {
            l.retain(|(i, _)| *i != id);
        }
    }

    /// Whether `unit` is protected against a request of `priority`.
    fn protected(&self, unit: &str, priority: crate::admission::Priority) -> bool {
        let Ok(mut p) = self.protection.lock() else { return false };
        let now = std::time::Instant::now();
        p.retain(|_, g| g.active > 0 || g.until.is_some_and(|u| u > now));
        p.get(unit).is_some_and(|g| g.priority >= priority)
    }
    /// Whether `unit` is protected against `priority` only by a window about to end (a
    /// reply's ending grace or tool window; no running request holds it): a load on its GPU
    /// waits that out rather than planning around it as if it ran.
    fn briefly_protected(&self, unit: &str, priority: crate::admission::Priority) -> bool {
        let Ok(p) = self.protection.lock() else { return false };
        let soon = std::time::Instant::now() + Duration::from_secs(self.config.tool_window_seconds.max(2) + 1);
        p.get(unit).is_some_and(|g| g.active == 0 && g.priority >= priority && g.until.is_some_and(|u| u <= soon && u > std::time::Instant::now()))
    }
    /// Whether another model on `device` is only briefly protected (see `briefly_protected`).
    fn waiting_out(&self, residents: &[crate::scheduler::Resident], unit: &str, device: &str, priority: crate::admission::Priority) -> bool {
        residents.iter().any(|r| r.unit != unit && r.device.as_deref().is_some_and(|d| d.eq_ignore_ascii_case(device)) && self.briefly_protected(&r.unit, priority))
    }
    /// `units` protected while a request runs.
    fn hold(&self, units: &[String], priority: crate::admission::Priority) {
        if let Ok(mut p) = self.protection.lock() {
            for u in units {
                let g = p.entry(u.clone()).or_insert(Guard { active: 0, until: None, priority });
                g.active += 1;
                g.priority = g.priority.max(priority);
            }
        }
    }
    /// The request holding `units` ended: they get a window.
    fn unhold(&self, units: &[String], priority: crate::admission::Priority) {
        if let Ok(mut p) = self.protection.lock() {
            for u in units {
                if let Some(g) = p.get_mut(u) {
                    g.active = g.active.saturating_sub(1);
                }
            }
        }
        for u in units {
            self.window(u, priority, Duration::from_secs(self.config.tool_window_seconds));
        }
    }
    /// `unit` protected for `length` from now.
    fn window(&self, unit: &str, priority: crate::admission::Priority, length: Duration) {
        if length.is_zero() {
            return;
        }
        if let Ok(mut p) = self.protection.lock() {
            let until = std::time::Instant::now() + length;
            let g = p.entry(unit.to_owned()).or_insert(Guard { active: 0, until: None, priority });
            g.until = Some(g.until.map_or(until, |u| u.max(until)));
            g.priority = g.priority.max(priority);
        }
    }
    /// `native`'s guard for what people write (read from its tokenizer the first time).
    async fn guard(&self, native: Native) -> Result<Arc<crate::native_text::Guard>, &'static str> {
        let (unit, _, _, launch) = self.native_identity(native, None).ok_or("native_text_unavailable")?;
        if let Some(g) = self.guards.lock().ok().and_then(|g| g.get(&unit).cloned()) {
            return Ok(g);
        }
        let guard = Arc::new(tokio::task::spawn_blocking(move || crate::native_text::Guard::for_launch(&launch)).await.map_err(|_| "native_load_failed")??);
        if let Ok(mut g) = self.guards.lock() {
            g.insert(unit, guard.clone());
        }
        Ok(guard)
    }
    /// Ends `unit`'s window (a grace that turned out not needed).
    fn unwindow(&self, unit: &str) {
        if let Ok(mut p) = self.protection.lock()
            && let Some(g) = p.get_mut(unit)
        {
            g.until = None;
        }
        self.admission.wake();
    }
    /// Ends the windows of the models named (a courtesy: running requests keep theirs).
    pub fn release(&self, names: &[String]) {
        let units: Vec<String> = names.iter().filter_map(|n| self.unit_named(n)).collect();
        if let Ok(mut p) = self.protection.lock() {
            for u in &units {
                if let Some(g) = p.get_mut(u) {
                    g.until = None;
                }
            }
        }
        self.admission.wake();
    }
    /// The scheduler's name for a model a client names.
    fn unit_named(&self, name: &str) -> Option<String> {
        if let Some(n) = self.native_named(name) {
            return self.native_identity(n, None).map(|(unit, ..)| unit);
        }
        self.config.vectorize.as_ref().filter(|v| v.workflows.contains_key(name)).map(|_| format!("vectorize:{name}"))
    }

    /// Reloads `native` ahead on its configured GPU (a `keep_loaded` model not loaded: needed
    /// again soon), as soon as what is in the way there is idle and unprotected against
    /// `priority`; best effort, once per model at a time.
    fn reload_ahead(self: &Arc<Self>, native: Native, priority: crate::admission::Priority) {
        let Some((unit, ..)) = self.native_identity(native, None) else { return };
        if self.native(native).resident() || self.native(native).busy() {
            return;
        }
        if !self.reloading.lock().map(|mut r| r.insert(unit.clone())).unwrap_or(false) {
            return;
        }
        let gateway = self.clone();
        tokio::spawn(async move {
            let placed = gateway
                .admission
                .acquire_placed(priority, |view| {
                    let g = gateway.clone();
                    async move { g.place_native(native, None, priority, &[], &view, true).await }
                })
                .await;
            if let Ok((mut lease, placement)) = placed
                && !placement.ready
                && lease.dispatched().is_ok()
                && gateway.settle(&placement.need, priority, &placement.lanes, None).await.is_ok()
            {
                gateway.loading(lease.id(), &placement.need, &gateway.free_now().await);
                let (sender, mut receiver) = tokio::sync::mpsc::channel(4);
                let drain = async { while receiver.recv().await.is_some() {} };
                let (settled, ()) = tokio::join!(gateway.native(native).run(&placement.launch, crate::native_text::preload(), sender), drain);
                gateway.loaded(lease.id());
                if settled {
                    lease.complete();
                }
            }
            if let Ok(mut r) = gateway.reloading.lock() {
                r.remove(&unit);
            }
        });
    }

    /// Whether a request needing every GPU (`need`: of unknown memory) may start: nothing
    /// protected against `priority` is in its way. `own`: a resident the caller manages.
    async fn place_all(&self, need: &crate::scheduler::Need, priority: crate::admission::Priority, own: Option<&str>, view: &crate::admission::View) -> crate::admission::Attempt<()> {
        use crate::admission::{Attempt, Lanes};
        if !(view.held.is_empty() && view.reserved.is_empty()) {
            return Attempt::Wait(Lanes::All);
        }
        let store = crate::benchmark::Store::load(&self.config.state_dir);
        let residents: Vec<_> = self.residents(&store, priority, &need.unit, None).await.into_iter().map(|(r, _)| r).filter(|r| Some(r.unit.as_str()) != own).collect();
        if crate::scheduler::plan(need, &residents, &self.free_now().await) == crate::scheduler::Plan::Wait {
            Attempt::Wait(Lanes::All)
        } else {
            Attempt::Go(Lanes::All, ())
        }
    }

    pub fn compatibility(self: &Arc<Self>) -> Router {
        // Trusted-LAN inference is keyless, including images and discovery.
        // Local privileged controls retain their separate authentication.
        let images = Router::new()
            .route("/kuno/v1/capabilities", get(capabilities))
            .route("/kuno/v1/images/generate", post(generate_image))
            .route("/kuno/v1/videos/generate", post(generate_video))
            .route(kuno_protocol::VECTORIZE_PATH, post(vectorize_image))
            .route("/kuno/v1/audio/transcriptions", post(transcribe_audio))
            .route("/kuno/v1/audio/speech", post(speak_audio))
            .route(RELEASE_PATH, post(release_models))
            .layer(middleware::from_fn(inference_guard));
        images
            .fallback(compatibility_fallback)
            .with_state(self.clone())
    }

    pub fn control(self: &Arc<Self>) -> Router {
        Router::new()
            .route("/kuno/v1/status", get(status))
            .route("/kuno/v1/usage", get(usage))
            .route("/kuno/v1/resources", get(resources))
            .route("/kuno/v1/learning", get(learning))
            .route("/kuno/v1/admission/pause", post(pause))
            .route("/kuno/v1/admission/resume", post(resume))
            .route("/kuno/v1/benchmark", post(benchmark))
            .fallback(|| async { error(StatusCode::NOT_FOUND, "unknown_control_route") })
            .layer(middleware::from_fn_with_state(self.clone(), authenticate))
            .with_state(self.clone())
    }

    /// Ollama's `/api/show` for a model Kuno took over, with `continuation` among its
    /// capabilities (Kuno continues a trailing assistant reply for it).
    async fn takeover_show(&self, body: axum::body::Bytes) -> Option<serde_json::Value> {
        let request = Request::builder()
            .method(Method::POST)
            .uri(format!("http://{}/api/show", self.config.upstream))
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body))
            .ok()?;
        let mut show: serde_json::Value = tokio::time::timeout(Duration::from_secs(30), async {
            let response = self.client.request(request).await.ok()?;
            if !response.status().is_success() {
                return None;
            }
            let bytes = axum::body::to_bytes(Body::new(response.into_body()), 64 * 1024 * 1024).await.ok()?;
            serde_json::from_slice(&bytes).ok()
        })
        .await
        .ok()
        .flatten()?;
        with_continuation(&mut show);
        Some(show)
    }

    async fn catalog_model(&self, name: &str) -> Option<CatalogModel> {
        let mut cache = self.catalog.lock().await;
        if cache
            .as_ref()
            .is_none_or(|(when, _)| when.elapsed() > Duration::from_secs(60))
        {
            let request = Request::builder()
                .uri(format!("http://{}/api/tags", self.config.upstream))
                .body(Body::empty())
                .ok()?;
            let fetched = tokio::time::timeout(Duration::from_secs(2), async {
                let response = self.client.request(request).await.ok()?;
                if !response.status().is_success() {
                    return None;
                }
                let bytes = axum::body::to_bytes(Body::new(response.into_body()), 2 * 1024 * 1024)
                    .await
                    .ok()?;
                let catalog: Catalog = serde_json::from_slice(&bytes).ok()?;
                Some(catalog)
            })
            .await
            .ok()
            .flatten()?;
            *cache = Some((std::time::Instant::now(), fetched));
        }
        cache.as_ref()?.1.resolve(name).cloned()
    }
}

/// Adds `continuation` to a show response's capabilities (once).
fn with_continuation(show: &mut serde_json::Value) {
    let Some(map) = show.as_object_mut() else { return };
    let list = map.entry("capabilities").or_insert_with(|| serde_json::json!(["completion"]));
    if let Some(list) = list.as_array_mut()
        && !list.iter().any(|c| c == "continuation")
    {
        list.push("continuation".into());
    }
}

async fn resources(
    State(gateway): State<Arc<Gateway>>,
) -> Json<crate::resources::ResourceSnapshot> {
    Json(crate::resources::snapshot(gateway.config.upstream).await)
}

async fn learning(State(gateway): State<Arc<Gateway>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "api_version": API_VERSION,
        "persistent": false,
        "blacklisting_enabled": false,
        "workers": gateway.managed.as_ref().map(|p| p.learning()).unwrap_or_default(),
    }))
}

async fn usage(State(gateway): State<Arc<Gateway>>) -> Json<UsageSnapshot> {
    Json(gateway.usage.snapshot())
}

async fn authenticate(
    State(gateway): State<Arc<Gateway>>,
    request: Request,
    next: Next,
) -> Response {
    let supplied = request
        .headers()
        .get(header::AUTHORIZATION)
        .map(|v| v.as_bytes())
        .unwrap_or_default();
    let expected = &gateway.token;
    // Compare all bytes of a valid-length token without prefix-dependent exits.
    let valid = supplied.len() == expected.len()
        && supplied
            .iter()
            .zip(expected)
            .fold(0u8, |diff, (a, b)| diff | (a ^ b))
            == 0;
    if !valid {
        return error(StatusCode::UNAUTHORIZED, "unauthorized");
    }
    next.run(request).await
}

async fn status(State(gateway): State<Arc<Gateway>>) -> Json<Status> {
    let mut admission = gateway.admission.status();
    admission.recovery_required |= gateway
        .managed
        .as_ref()
        .is_some_and(|p| p.recovery_required());
    Json(Status {
        api_version: API_VERSION,
        mode: if gateway.managed.is_some() {
            "managed_experimental"
        } else {
            "gateway_only"
        }
        .into(),
        admission,
        gpu_placement_verified: false,
        image_generation: gateway.config.image.is_some() && crate::image_engine::EMBEDDED_ENGINE,
    })
}

async fn capabilities(State(gateway): State<Arc<Gateway>>) -> Response {
    let discovery = gateway
        .image_readiness
        .snapshot(gateway.config.image.clone())
        .await;
    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(kuno_protocol::Capabilities {
            service: "kuno".into(),
            discovery_version: 1,
            version: env!("CARGO_PKG_VERSION").into(),
            inference_auth: "none".into(),
            images: discovery.images,
            videos: Some(discovery.videos),
            audio: Some(audio_capabilities(&gateway).await),
            vectorize: Some(vectorize_capabilities(&gateway)),
            scheduling: Some(kuno_protocol::SchedulingCapabilities {
                keep_loaded: true,
                release: true,
                release_path: RELEASE_PATH.into(),
                priority: true,
                tool_window_seconds: gateway.config.tool_window_seconds,
            }),
        }),
    )
        .into_response()
}

/// `kuno fetch-models lfm3-audio-2b --directory D`, then `kuno configure-audio --models D`
/// (or D the image models directory).
fn audio_models(gateway: &Gateway) -> Option<std::path::PathBuf> {
    gateway
        .config
        .audio
        .as_ref()
        .map(|a| a.models.clone())
        .or_else(|| gateway.config.image.as_ref().map(|c| c.models.clone()))
}
fn audio_gpu(gateway: &Gateway) -> Option<String> {
    gateway.config.audio.as_ref().and_then(|a| a.gpu.clone())
}

async fn audio_capabilities(gateway: &Gateway) -> kuno_protocol::AudioCapabilities {
    let (state, reason) = match audio_models(gateway) {
        None => ("disabled", None),
        Some(models) => match crate::audio::ready(models).await {
            Ok(()) => ("ready", None),
            Err(code) => ("unavailable", Some(code.to_owned())),
        },
    };
    kuno_protocol::AudioCapabilities {
        api_version: 1,
        access: "trusted_lan".into(),
        state: state.into(),
        reason,
        transcription_path: "/kuno/v1/audio/transcriptions".into(),
        speech_path: "/kuno/v1/audio/speech".into(),
        voices: kuno_protocol::SPEECH_VOICES
            .iter()
            .map(|v| (*v).into())
            .collect(),
        languages: kuno_protocol::SPEECH_LANGUAGES
            .iter()
            .map(|(c, _)| (*c).into())
            .collect(),
        max_request_bytes: kuno_protocol::MAX_AUDIO_REQUEST_BYTES,
        max_speech_characters: kuno_protocol::MAX_SPEECH_CHARACTERS,
        speech_sample_rate: kuno_audio::SAMPLE_RATE,
        speech_stream: true,
        device: gateway.audio.device(),
    }
}

/// Reads a JSON audio request; content stays in memory only.
async fn audio_request<T: serde::de::DeserializeOwned>(
    request: Request,
) -> Result<T, (StatusCode, &'static str)> {
    let bytes = match tokio::time::timeout(
        Duration::from_secs(120),
        axum::body::to_bytes(request.into_body(), kuno_protocol::MAX_AUDIO_REQUEST_BYTES),
    )
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(_)) => return Err((StatusCode::PAYLOAD_TOO_LARGE, "audio_request_too_large")),
        Err(_) => return Err((StatusCode::REQUEST_TIMEOUT, "audio_request_timeout")),
    };
    serde_json::from_slice(&bytes).map_err(|_| (StatusCode::BAD_REQUEST, "audio_request_invalid"))
}

fn audio_status(code: &'static str) -> StatusCode {
    match code {
        "audio_format_unsupported"
        | "audio_too_short"
        | "text_invalid"
        | "audio_request_invalid" => StatusCode::BAD_REQUEST,
        "audio_cancelled" => StatusCode::REQUEST_TIMEOUT,
        _ => StatusCode::SERVICE_UNAVAILABLE,
    }
}

/// Runs an audio job in its own task, so that a client leaving stops the worker instead of
/// abandoning it mid-frame.
/// What an audio job reports: speech chunks (16-bit PCM) as they are decoded, then its end
/// (the transcript, empty for speech, or an error).
enum AudioEvent {
    Chunk(Vec<u8>),
    End(Result<Vec<u8>, (StatusCode, &'static str)>),
}

/// Starts an audio job in its own task. Dropping the receiver (a client that went away)
/// stops the worker instead of leaving it mid-frame.
async fn run_audio(
    gateway: Arc<Gateway>,
    job: crate::audio::Job,
) -> tokio::sync::mpsc::UnboundedReceiver<AudioEvent> {
    let (send, receive) = tokio::sync::mpsc::unbounded_channel();
    let Some(models) = audio_models(&gateway) else {
        let _ = send.send(AudioEvent::End(Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "audio_not_configured",
        ))));
        return receive;
    };
    if let Err(code) = crate::audio::ready(models.clone()).await {
        let _ = send.send(AudioEvent::End(Err((
            StatusCode::SERVICE_UNAVAILABLE,
            code,
        ))));
        return receive;
    }
    let Ok(executable) = std::env::current_exe() else {
        let _ = send.send(AudioEvent::End(Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "executable_unavailable",
        ))));
        return receive;
    };
    tokio::spawn(async move {
        let result = {
            let chunks = send.clone();
            let gpu = audio_gpu(&gateway);
            gateway
                .audio
                .run(
                    &executable,
                    &models,
                    gpu.as_deref(),
                    job,
                    send.closed(),
                    move |bytes| chunks.send(AudioEvent::Chunk(bytes)).is_ok(),
                )
                .await
        };
        let _ = send.send(AudioEvent::End(
            result.map_err(|code| (audio_status(code), code)),
        ));
    });
    receive
}

/// Waits for a job's end, gathering its chunks.
async fn finish_audio(
    mut events: tokio::sync::mpsc::UnboundedReceiver<AudioEvent>,
) -> Result<(Vec<u8>, Vec<u8>), (StatusCode, &'static str)> {
    let mut chunks = Vec::new();
    while let Some(event) = events.recv().await {
        match event {
            AudioEvent::Chunk(bytes) => chunks.extend(bytes),
            AudioEvent::End(result) => return result.map(|body| (body, chunks)),
        }
    }
    Err((StatusCode::SERVICE_UNAVAILABLE, "audio_worker_failed"))
}

async fn transcribe_audio(State(gateway): State<Arc<Gateway>>, request: Request) -> Response {
    use base64::Engine;
    let body: kuno_protocol::TranscriptionRequest = match audio_request(request).await {
        Ok(body) => body,
        Err((status, code)) => return error(status, code),
    };
    if let Err(code) = body.validate() {
        return error(StatusCode::BAD_REQUEST, code);
    }
    let Ok(wav) = base64::engine::general_purpose::STANDARD.decode(body.audio.as_bytes()) else {
        return error(StatusCode::BAD_REQUEST, "transcription_audio_invalid");
    };
    let language = body
        .language
        .as_deref()
        .and_then(kuno_protocol::transcription_language)
        .map(str::to_owned);
    let events = run_audio(gateway, crate::audio::Job::Transcribe { wav, language }).await;
    match finish_audio(events).await.map(|(text, _)| text) {
        Ok(text) => (
            [(header::CACHE_CONTROL, "no-store")],
            Json(kuno_protocol::TranscriptionResponse {
                text: String::from_utf8_lossy(&text).into_owned(),
            }),
        )
            .into_response(),
        Err((status, code)) => error(status, code),
    }
}

async fn speak_audio(State(gateway): State<Arc<Gateway>>, request: Request) -> Response {
    let body: kuno_protocol::SpeechRequest = match audio_request(request).await {
        Ok(body) => body,
        Err((status, code)) => return error(status, code),
    };
    if let Err(code) = body.validate() {
        return error(StatusCode::BAD_REQUEST, code);
    }
    let language = body
        .language
        .as_deref()
        .and_then(kuno_protocol::speech_language)
        .map(str::to_owned);
    let job = crate::audio::Job::Speak {
        text: body.input,
        language,
        voice: body.voice,
        seed: body.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos() as u64)
        }),
    };
    let stream = body.stream;
    let mut events = run_audio(gateway, job).await;
    let rate = kuno_audio::SAMPLE_RATE;
    if !stream {
        return match finish_audio(events).await {
            Ok((_, pcm)) => {
                let mut wav = kuno_audio::wav::header(rate, pcm.len() as u32);
                wav.extend(pcm);
                (
                    [
                        (header::CONTENT_TYPE, "audio/wav"),
                        (header::CACHE_CONTROL, "no-store"),
                    ],
                    wav,
                )
                    .into_response()
            }
            Err((status, code)) => error(status, code),
        };
    }
    // Streaming: errors before the first audio keep their status; after it the stream
    // just ends. The header declares an unknown length.
    let first = match events.recv().await {
        Some(AudioEvent::Chunk(bytes)) => bytes,
        Some(AudioEvent::End(Ok(_))) => Vec::new(),
        Some(AudioEvent::End(Err((status, code)))) => return error(status, code),
        None => return error(StatusCode::SERVICE_UNAVAILABLE, "audio_worker_failed"),
    };
    let mut opening = kuno_audio::wav::header(rate, u32::MAX);
    opening.extend(first);
    let rest = futures_util::stream::unfold(events, |mut events| async move {
        match events.recv().await {
            Some(AudioEvent::Chunk(bytes)) => Some((
                Ok::<_, std::convert::Infallible>(Bytes::from(bytes)),
                events,
            )),
            _ => None,
        }
    });
    let body = futures_util::StreamExt::chain(
        futures_util::stream::once(async move {
            Ok::<_, std::convert::Infallible>(Bytes::from(opening))
        }),
        rest,
    );
    (
        [
            (header::CONTENT_TYPE, "audio/wav"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        Body::from_stream(body),
    )
        .into_response()
}

async fn inference_guard(request: Request, next: Next) -> Response {
    // Vashti connects server-to-server. Do not grant cross-origin browser access
    // to keyless Kuno-owned routes; leave Ollama's origin policy untouched.
    if request.headers().contains_key(header::ORIGIN) {
        return error(StatusCode::FORBIDDEN, "inference_origin_forbidden");
    }
    if request.method() == Method::POST {
        let json = request
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split(';').next())
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("application/json"));
        if !json {
            return error(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "image_content_type_required",
            );
        }
    }
    next.run(request).await
}

async fn compatibility_fallback(State(gateway): State<Arc<Gateway>>, request: Request) -> Response {
    if request.uri().path() == "/kuno" || request.uri().path().starts_with("/kuno/") {
        return error(StatusCode::NOT_FOUND, "unknown_inference_route");
    }
    proxy(State(gateway), request).await
}

async fn image_recipe(
    request: Request,
    privacy: impl std::future::Future<Output = Result<(), &'static str>>,
) -> Result<kuno_protocol::ImageRecipe, (StatusCode, &'static str)> {
    privacy
        .await
        .map_err(|code| (StatusCode::SERVICE_UNAVAILABLE, code))?;
    let bytes = match tokio::time::timeout(
        Duration::from_secs(60),
        axum::body::to_bytes(request.into_body(), kuno_protocol::MAX_IMAGE_REQUEST_BYTES),
    )
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(_)) => return Err((StatusCode::PAYLOAD_TOO_LARGE, "image_request_too_large")),
        Err(_) => return Err((StatusCode::REQUEST_TIMEOUT, "image_request_timeout")),
    };
    serde_json::from_slice(&bytes).map_err(|_| (StatusCode::BAD_REQUEST, "image_request_invalid"))
}

async fn generate_image(State(gateway): State<Arc<Gateway>>, request: Request) -> Response {
    let Some(config) = gateway.config.image.clone() else {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "image_generation_not_configured",
        );
    };
    if !crate::image_engine::EMBEDDED_ENGINE {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "image_engine_not_in_this_build",
        );
    }
    // Bound content-bearing memory before reading large multi-image requests.
    let slot = match gateway.image_requests.clone().try_acquire_owned() {
        Ok(slot) => Arc::new(slot),
        Err(_) => return error(StatusCode::SERVICE_UNAVAILABLE, "image_queue_full"),
    };
    let recipe = match image_recipe(request, crate::image_access::require_privacy()).await {
        Ok(recipe) => recipe,
        Err((status, code)) => return error(status, code),
    };
    if let Err(code) = recipe.validate_execution() {
        return error(StatusCode::BAD_REQUEST, code);
    }
    if !config
        .collections
        .iter()
        .any(|id| recipe.collection_ids().contains(&id.as_str()))
    {
        return error(StatusCode::BAD_REQUEST, "image_collection_not_enabled");
    }
    if recipe.seed.parse::<i64>().is_err() {
        return error(
            StatusCode::BAD_REQUEST,
            "native_image_seed_range_unsupported",
        );
    }
    // The workflow's advertised attention modes decide (fast needs CUDA, or an ABI 5
    // managed runtime).
    if let Err(code) = crate::image_access::require_workflow(
        config.clone(),
        &recipe.workflow,
        recipe.attention,
        gateway.image_fast_attention,
    )
    .await
    {
        let status = if code == "image_attention_unsupported" {
            StatusCode::BAD_REQUEST
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        };
        return error(status, code);
    }
    // Every GPU, once nothing protected is in the way (a picture's memory is not measured
    // yet: everything else stops, as before the scheduler, but Ollama's workers on other GPUs).
    let need = crate::scheduler::Need { unit: "image:load".into(), device: config.pci_address.clone(), footprint: None };
    let place = gateway.clone();
    let placed_need = need.clone();
    let mut lease = match gateway
        .admission
        .acquire_placed(crate::admission::Priority::Normal, move |view| {
            let (g, need) = (place.clone(), placed_need.clone());
            async move { g.place_all(&need, crate::admission::Priority::Normal, Some("image"), &view).await }
        })
        .await
    {
        Ok((lease, ())) => lease,
        Err(code) => return error(StatusCode::SERVICE_UNAVAILABLE, code),
    };
    let (previews, stream_previews) = tokio::sync::watch::channel(None);
    let (mut send, receive) = tokio::sync::oneshot::channel();
    let task_slot = slot.clone();
    // The task owns cleanup even when HTTP drops the waiting handler. No next
    // model may enter until the native process is reaped, or recovery is set.
    tokio::spawn(async move {
        let _request_slot = task_slot;
        let result = async {
            if send.is_closed() {
                return Err("image_cancelled");
            }
            lease.dispatched()?;
            gateway
                .managed
                .as_ref()
                .ok_or("image_requires_managed_pool")?;
            gateway.settle(&need, crate::admission::Priority::Normal, &crate::admission::Lanes::All, Some("image")).await?;
            let executable = std::env::current_exe().map_err(|_| "executable_unavailable")?;
            let finished = gateway
                .image_runtime
                .run(
                    &executable,
                    &config,
                    recipe,
                    &mut send,
                    gateway.image_shutdown.subscribe(),
                    previews,
                )
                .await;
            if finished.settled
                && !finished.forced
                && !matches!(finished.output, Err("image_vulkan_device_lost"))
            {
                lease.complete();
            }
            finished.output
        }
        .await;
        drop(lease);
        let _ = send.send(result);
    });
    crate::image_stream::response(receive, stream_previews, slot)
}

async fn video_recipe(
    request: Request,
    privacy: impl std::future::Future<Output = Result<(), &'static str>>,
) -> Result<kuno_protocol::VideoRecipe, (StatusCode, &'static str)> {
    privacy
        .await
        .map_err(|code| (StatusCode::SERVICE_UNAVAILABLE, code))?;
    let bytes = match tokio::time::timeout(
        Duration::from_secs(60),
        axum::body::to_bytes(request.into_body(), kuno_protocol::MAX_IMAGE_REQUEST_BYTES),
    )
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(_)) => return Err((StatusCode::PAYLOAD_TOO_LARGE, "image_request_too_large")),
        Err(_) => return Err((StatusCode::REQUEST_TIMEOUT, "image_request_timeout")),
    };
    serde_json::from_slice(&bytes).map_err(|_| (StatusCode::BAD_REQUEST, "video_request_invalid"))
}

/// MiniMax H3 video. Same admission, eviction, worker and cleanup as images.
async fn generate_video(State(gateway): State<Arc<Gateway>>, request: Request) -> Response {
    let Some(config) = gateway.config.image.clone().filter(|c| c.video_enabled()) else {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "video_generation_not_configured",
        );
    };
    let slot = match gateway.image_requests.clone().try_acquire_owned() {
        Ok(slot) => Arc::new(slot),
        Err(_) => return error(StatusCode::SERVICE_UNAVAILABLE, "image_queue_full"),
    };
    let recipe = match video_recipe(request, crate::image_access::require_privacy()).await {
        Ok(recipe) => kuno_image::worker_protocol::TransientVideoRecipe::from(recipe),
        Err((status, code)) => return error(status, code),
    };
    if let Err(code) = recipe.validate() {
        return error(StatusCode::BAD_REQUEST, code);
    }
    // Reject undecodable images before admission; decoded pixels are cleared.
    let mut images: Vec<(&'static str, Vec<String>)> = Vec::new();
    if let Some(frame) = &recipe.first_frame {
        images.push(("video_first_frame_invalid", vec![frame.clone()]));
    }
    if let Some(frame) = &recipe.last_frame {
        images.push(("video_last_frame_invalid", vec![frame.clone()]));
    }
    if !recipe.reference_images.is_empty() {
        images.push((
            "video_reference_images_invalid",
            recipe.reference_images.clone(),
        ));
    }
    let decoded = tokio::task::spawn_blocking(move || {
        let mut failed = None;
        for (code, encoded) in images {
            let mut encoded: Vec<_> = encoded
                .into_iter()
                .map(|s| kuno_image::worker_protocol::TransientBytes(s.into_bytes()))
                .collect();
            let strings: Option<Vec<&str>> = encoded
                .iter()
                .map(|e| std::str::from_utf8(&e.0).ok())
                .collect();
            let ok = strings
                .and_then(|s| kuno_image::references::decode(&s).ok())
                .map(|mut pixels| {
                    for p in &mut pixels {
                        kuno_image::worker_protocol::clear_bytes(&mut p.rgba);
                    }
                })
                .is_some();
            for e in &mut encoded {
                kuno_image::worker_protocol::clear_bytes(&mut e.0);
            }
            if !ok && failed.is_none() {
                failed = Some(code);
            }
        }
        failed
    })
    .await;
    match decoded {
        Ok(None) => (),
        Ok(Some(code)) => return error(StatusCode::BAD_REQUEST, code),
        Err(_) => return error(StatusCode::BAD_REQUEST, "video_request_invalid"),
    }
    if let Err(code) = crate::image_access::require_video(config.clone(), &recipe.workflow).await {
        return error(StatusCode::SERVICE_UNAVAILABLE, code);
    }
    let meta = crate::image_stream::VideoMeta {
        width: recipe.width,
        height: recipe.height,
        frames: recipe.frames,
        audio: recipe.audio,
        steps: recipe.steps(),
    };
    // Every GPU, once nothing protected is in the way (a picture's memory is not measured
    // yet: everything else stops, as before the scheduler, but Ollama's workers on other GPUs).
    let need = crate::scheduler::Need { unit: "image:load".into(), device: config.pci_address.clone(), footprint: None };
    let place = gateway.clone();
    let placed_need = need.clone();
    let mut lease = match gateway
        .admission
        .acquire_placed(crate::admission::Priority::Normal, move |view| {
            let (g, need) = (place.clone(), placed_need.clone());
            async move { g.place_all(&need, crate::admission::Priority::Normal, Some("image"), &view).await }
        })
        .await
    {
        Ok((lease, ())) => lease,
        Err(code) => return error(StatusCode::SERVICE_UNAVAILABLE, code),
    };
    let (previews, stream_previews) = tokio::sync::watch::channel(None);
    let (progress, stream_progress) = tokio::sync::watch::channel(None);
    let (mut send, receive) = tokio::sync::oneshot::channel();
    let task_slot = slot.clone();
    tokio::spawn(async move {
        let _request_slot = task_slot;
        let result = async {
            if send.is_closed() {
                return Err("image_cancelled");
            }
            lease.dispatched()?;
            gateway
                .managed
                .as_ref()
                .ok_or("image_requires_managed_pool")?;
            gateway.settle(&need, crate::admission::Priority::Normal, &crate::admission::Lanes::All, Some("image")).await?;
            let executable = std::env::current_exe().map_err(|_| "executable_unavailable")?;
            let job = crate::image_residency::Job::Video(recipe, progress);
            let finished = gateway
                .image_runtime
                .run_job(
                    &executable,
                    &config,
                    job,
                    &mut send,
                    gateway.image_shutdown.subscribe(),
                    previews,
                )
                .await;
            if finished.settled
                && !finished.forced
                && !matches!(finished.output, Err("image_vulkan_device_lost"))
            {
                lease.complete();
            }
            finished.output
        }
        .await;
        drop(lease);
        let _ = send.send(result);
    });
    crate::image_stream::video_response(receive, stream_previews, stream_progress, meta, slot)
}

async fn pause(State(gateway): State<Arc<Gateway>>) -> Json<Status> {
    gateway.admission.pause(true);
    status(State(gateway)).await
}

#[derive(serde::Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
struct BenchmarkRequest {
    /// Model names (default: every native model).
    models: Vec<String>,
    /// GPU PCI addresses (default: every GPU a worker can open).
    devices: Vec<String>,
}

/// Measures the native models on the host's GPUs (`benchmark`), holding admission for the
/// whole run: requests wait, and every model is unloaded first. Streams one JSON line per
/// run and stores the results in the state directory.
async fn benchmark(State(gateway): State<Arc<Gateway>>, body: Bytes) -> Response {
    let request: BenchmarkRequest = if body.is_empty() {
        BenchmarkRequest::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(_) => return error(StatusCode::BAD_REQUEST, "benchmark_request_invalid"),
        }
    };
    let mut targets = Vec::new();
    for c in &gateway.config.native_text {
        targets.push(crate::benchmark::Target { model: c.model.clone(), launch: c.launch(), probe: crate::benchmark::Probe::Count });
    }
    if let Some(c) = &gateway.config.glm
        && let Ok(launch) = c.launch()
    {
        targets.push(crate::benchmark::Target { model: c.model.clone(), launch, probe: crate::benchmark::Probe::Count });
    }
    for (m, _) in &gateway.takeover {
        if let Ok(launch) = m.launch() {
            targets.push(crate::benchmark::Target { model: m.name.clone(), launch, probe: crate::benchmark::Probe::Count });
        }
    }
    // Vectorize workflows, named by workflow id.
    if let Some(v) = &gateway.config.vectorize {
        for (id, model) in &v.workflows {
            if let Some(w) = crate::vectorize::workflow(id)
                && let Ok(launch) = model.launch(w)
            {
                targets.push(crate::benchmark::Target { model: id.clone(), launch, probe: crate::benchmark::Probe::Picture { prompt: w.prompt, context: w.context } });
            }
        }
    }
    if !request.models.is_empty() {
        if request.models.iter().any(|m| !targets.iter().any(|t| &t.model == m) && m != kuno_protocol::QWEN_RECIPE && m != kuno_protocol::QWEN21_RECIPE && m != kuno_protocol::AUDIO_COLLECTION) {
            return error(StatusCode::NOT_FOUND, "model_not_found");
        }
        targets.retain(|t| request.models.contains(&t.model));
    }
    let mut devices = crate::benchmark::devices().await;
    if !request.devices.is_empty() {
        if request.devices.iter().any(|d| !devices.iter().any(|x| x.pci_address.eq_ignore_ascii_case(d))) {
            return error(StatusCode::NOT_FOUND, "device_not_found");
        }
        devices.retain(|d| request.devices.iter().any(|x| x.eq_ignore_ascii_case(&d.pci_address)));
    }
    let mut lease = match gateway.admission.acquire().await {
        Ok(lease) => lease,
        Err(code) => return error(StatusCode::SERVICE_UNAVAILABLE, code),
    };
    if let Err(code) = gateway.evict_native_text().await {
        return error(StatusCode::SERVICE_UNAVAILABLE, code);
    }
    if let Err(code) = gateway.evict_images().await {
        return error(StatusCode::SERVICE_UNAVAILABLE, code);
    }
    if let Some(pool) = &gateway.managed
        && let Err(code) = pool.prepare_native_text().await
    {
        return error(StatusCode::SERVICE_UNAVAILABLE, code);
    }
    // Image workflows whose collections are enabled, named by workflow (unless models were
    // named and none of them is one).
    let image_workflows: Vec<&'static str> = match &gateway.config.image {
        Some(c) => [kuno_protocol::QWEN_RECIPE, kuno_protocol::QWEN21_RECIPE]
            .into_iter()
            .filter(|w| {
                let ids: &[&str] = if *w == kuno_protocol::QWEN_RECIPE { &["qwen-image-2512-int8", "qwen-image-2512-fp8"] } else { &["qwen-image-2.1-int8"] };
                c.collections.iter().any(|id| ids.contains(&id.as_str()))
            })
            .filter(|w| request.models.is_empty() || request.models.iter().any(|m| m == w))
            .collect(),
        None => Vec::new(),
    };
    let (sender, receiver) = tokio::sync::mpsc::channel::<Bytes>(4);
    let state_dir = gateway.config.state_dir.clone();
    let gateway = gateway.clone();
    tokio::spawn(async move {
        let mut store = crate::benchmark::Store::load(&state_dir);
        for d in &devices {
            store.record_device(d.clone());
        }
        for target in &targets {
            // The model's fixed GPU memory, once a card has measured it.
            let mut fixed: Option<u64> = None;
            for device in &devices {
                // The engine's default (experts filling the card), from a cold page cache;
                // then none (the model's fixed GPU memory), which may fit where the
                // default does not.
                for (expert_mib, cold) in [(None, true), (Some(0), false)] {
                    let run = match (fixed, device.total_bytes) {
                        (Some(f), Some(total)) if f > total => crate::benchmark::too_large(target, device, expert_mib, f),
                        _ => crate::benchmark::measure(target, &device.pci_address, expert_mib, cold).await,
                    };
                    if run.expert_mib == Some(0) && run.outcome == "ok" {
                        fixed = run.vram_bytes;
                    }
                    let mut line = serde_json::to_vec(&run).unwrap_or_default();
                    line.push(b'\n');
                    store.record(run);
                    let _ = store.save(&state_dir);
                    let _ = sender.send(Bytes::from(line)).await;
                }
            }
        }
        if let Some(config) = &gateway.config.image {
            for workflow in &image_workflows {
                let mut reference = None;
                for device in &devices {
                    let (run, pixels) = crate::benchmark::measure_image(&gateway.image_runtime, config, workflow, &device.pci_address, reference.as_ref()).await;
                    if reference.is_none() {
                        reference = pixels;
                    }
                    let mut line = serde_json::to_vec(&run).unwrap_or_default();
                    line.push(b'\n');
                    store.record(run);
                    let _ = store.save(&state_dir);
                    let _ = sender.send(Bytes::from(line)).await;
                }
            }
        }
        // The audio model (named by its collection), unless models were named without it.
        if let Some(models) = audio_models(&gateway)
            && gateway.config.audio.is_some()
            && (request.models.is_empty() || request.models.iter().any(|m| m == kuno_protocol::AUDIO_COLLECTION))
        {
            for device in &devices {
                for run in crate::benchmark::measure_audio(&models, &device.pci_address).await {
                    let mut line = serde_json::to_vec(&run).unwrap_or_default();
                    line.push(b'\n');
                    store.record(run);
                    let _ = store.save(&state_dir);
                    let _ = sender.send(Bytes::from(line)).await;
                }
            }
        }
        let _ = sender.send(Bytes::from_static(b"{\"done\":true}\n")).await;
        lease.complete();
        drop(lease);
    });
    let events = futures_util::stream::unfold(receiver, |mut r| async move {
        r.recv().await.map(|b| (Ok::<_, std::convert::Infallible>(b), r))
    });
    Response::builder()
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .body(Body::from_stream(events))
        .unwrap_or_else(|_| error(StatusCode::INTERNAL_SERVER_ERROR, "response_failed"))
}

async fn resume(State(gateway): State<Arc<Gateway>>) -> Json<Status> {
    gateway.admission.pause(false);
    status(State(gateway)).await
}

pub fn error(status: StatusCode, code: &'static str) -> Response {
    // (Server-side failures leave their code in the log, nothing of the request: a fixed
    // string, so one that happens once can be traced afterward.)
    if status.is_server_error() {
        eprintln!("kuno: request_failed status={} code={code}", status.as_u16());
    }
    (status, Json(serde_json::json!({"error": code}))).into_response()
}

/// Releases admission only when a managed job proved its worker group is gone.
/// An unproven group keeps the reservation quarantined and the upstream
/// uncertain, so the installed supervisor stops the service instead.
async fn finish_uncertain(lease: Option<Lease>, job: Option<crate::managed::Job>) {
    if let Some(job) = job
        && job.abort().await.is_ok()
        && let Some(mut lease) = lease
    {
        lease.complete();
    }
}

fn response_deadline(seconds: u64) -> Option<Duration> {
    (seconds != 0).then(|| Duration::from_secs(seconds))
}

async fn optional_timeout<F: std::future::Future>(
    limit: Option<Duration>,
    future: F,
) -> Result<F::Output, tokio::time::error::Elapsed> {
    match limit {
        Some(limit) => tokio::time::timeout(limit, future).await,
        None => Ok(future.await),
    }
}

fn strip_hop_headers(headers: &mut HeaderMap) {
    let nominated: Vec<HeaderName> = headers
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .filter_map(|v| HeaderName::from_bytes(v.trim().as_bytes()).ok())
        .collect();
    for name in nominated {
        headers.remove(name);
    }
    for name in [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "proxy-connection",
    ] {
        headers.remove(name);
    }
}

async fn proxy(State(gateway): State<Arc<Gateway>>, request: Request) -> Response {
    if request.method() == Method::CONNECT || request.headers().contains_key(header::UPGRADE) {
        return error(StatusCode::NOT_IMPLEMENTED, "protocol_upgrade_unsupported");
    }
    if (!gateway.config.native_text.is_empty()
        || gateway.config.glm.is_some()
        || !gateway.takeover.is_empty())
        && request.method() == Method::GET
        && matches!(request.uri().path(), "/api/tags" | "/v1/models")
    {
        return native_catalog(gateway, request).await;
    }
    let class = classify(request.method(), request.uri().path());
    if request.method() == Method::GET
        && request.uri().path() == "/api/ps"
        && let Some(pool) = &gateway.managed
    {
        return match pool.running().await {
            Ok(mut report) => {
                if let Some(models) = report["models"].as_array_mut() {
                    for (config, r) in gateway.config.native_text.iter().zip(&gateway.native_runtimes) {
                        if r.resident() {
                            models.push(config.metadata());
                        }
                    }
                    if gateway.glm_runtime.resident()
                        && let Some(config) = &gateway.config.glm
                    {
                        models.push(config.metadata());
                    }
                    for (m, r) in &gateway.takeover {
                        if r.resident() {
                            models.push(m.metadata());
                        }
                    }
                }
                Json(report).into_response()
            }
            Err(code) => error(StatusCode::SERVICE_UNAVAILABLE, code),
        };
    }
    // Requests that may name a native model are admitted once read (`forward`): the
    // scheduler places those on a GPU instead of every GPU.
    let deferred = gateway.natives_configured() && NATIVE_PATHS.contains(&request.uri().path());
    let lease = if class != RequestClass::Metadata && !deferred {
        match gateway.admission.acquire().await {
            Ok(lease) => Some(lease),
            Err(code) => return error(StatusCode::SERVICE_UNAVAILABLE, code),
        }
    } else {
        None
    };

    // Once admitted, keep ownership until the upstream response completes even
    // if the downstream disconnects before receiving headers. The body wrapper
    // drains abandoned responses without retaining their contents.
    tokio::spawn(forward(gateway, request, class, lease))
        .await
        .unwrap_or_else(|_| error(StatusCode::BAD_GATEWAY, "upstream_task_failed"))
}

async fn forward(
    gateway: Arc<Gateway>,
    request: Request,
    class: RequestClass,
    mut lease: Option<Lease>,
) -> Response {
    let (mut parts, mut body) = request.into_parts();
    let mut priority = crate::admission::Priority::Normal;
    // (Any native model: Kuno's own, or one taken over from Ollama.)
    if gateway.natives_configured() {
        if NATIVE_PATHS.contains(&parts.uri.path()) {
            let bytes = match tokio::time::timeout(
                Duration::from_secs(300),
                axum::body::to_bytes(body, 64 * 1024 * 1024),
            )
            .await
            {
                Ok(Ok(b)) => b,
                _ => return error(StatusCode::BAD_REQUEST, "native_request_body_unavailable"),
            };
            if let Ok(mut value) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                priority = crate::admission::Priority::parse(value.get("priority")).unwrap_or_default();
                let named = ["model", "name", "source", "destination"]
                    .iter()
                    .find_map(|key| {
                        value
                            .get(key)
                            .and_then(serde_json::Value::as_str)
                            .and_then(|name| gateway.native_named(name))
                    });
                // A taken-over model's show is Ollama's, with the capability Kuno adds.
                if parts.uri.path() == "/api/show"
                    && let Some(Native::Ollama(_)) = named
                    && let Some(show) = gateway.takeover_show(bytes.clone()).await
                {
                    return Json(show).into_response();
                }
                // Taken-over models: Kuno serves their chats and generations it can; the rest
                // (show, pull, delete, the OpenAI endpoints, tools, images) stay Ollama's.
                let named = match named {
                    Some(Native::Ollama(i)) => {
                        let ours = matches!(parts.uri.path(), "/api/chat" | "/api/generate")
                            && crate::native_text::prepare_for(parts.uri.path(), &value, crate::native_chat::Format::Qwen, Some(gateway.takeover[i].0.template_for(crate::native_text::has_tools(&value)))).err() != Some("native_forward");
                        ours.then_some(Native::Ollama(i))
                    }
                    other => other,
                };
                if let Some(native) = named {
                    if parts.uri.path() == "/api/show" {
                        let show = match native {
                            Native::Text(i) => Some(gateway.config.native_text[i].show()),
                            Native::Glm => gateway.config.glm.as_ref().map(|c| c.show()),
                            Native::Ollama(i) => Some(gateway.takeover[i].0.show()),
                            Native::Vectorize => None,
                        };
                        return Json(show.unwrap_or_default()).into_response();
                    }
                    drop(lease);
                    return native_inference(gateway, value, parts.uri.path(), native).await;
                }
                crate::native_text::scrub_json(&mut value);
            }
            body = Body::from(bytes);
        }
        // Not a native model's: every GPU, once no native model protected against it is in
        // the way (Ollama's memory is not known to the scheduler).
        if lease.is_none() && class != RequestClass::Metadata {
            let need = crate::scheduler::Need { unit: "ollama:request".into(), device: String::new(), footprint: None };
            let place = gateway.clone();
            match gateway
                .admission
                .acquire_placed(priority, move |view| {
                    let (g, need) = (place.clone(), need.clone());
                    async move { g.place_all(&need, priority, None, &view).await }
                })
                .await
            {
                Ok((l, ())) => lease = Some(l),
                Err(code) => return error(StatusCode::SERVICE_UNAVAILABLE, code),
            }
        }
        if class != RequestClass::Metadata
            && let Err(code) = gateway.evict_native_text().await
        {
            return error(StatusCode::SERVICE_UNAVAILABLE, code);
        }
    }
    let mut managed_job = None;
    let mut address = gateway.config.upstream;
    if let Some(pool) = &gateway.managed {
        if class == RequestClass::Inference && crate::pool::Pool::supports(parts.uri.path()) {
            let bytes = match tokio::time::timeout(
                // Bound receiving the request separately from inference. A
                // disabled response deadline must not mean an immediate
                // upload timeout, or change the existing upload allowance.
                Duration::from_secs(300),
                axum::body::to_bytes(body, 64 * 1024 * 1024),
            )
            .await
            {
                Ok(Ok(bytes)) => bytes,
                _ => {
                    return error(
                        StatusCode::BAD_REQUEST,
                        "managed_request_body_unavailable_or_too_large",
                    );
                }
            };
            let mut value: serde_json::Value = match serde_json::from_slice(&bytes) {
                Ok(value) => value,
                Err(_) => return error(StatusCode::BAD_REQUEST, "managed_request_json_invalid"),
            };
            let model = value
                .get("model")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned);
            let unload = value.get("keep_alive").and_then(serde_json::Value::as_i64) == Some(0)
                && value.get("prompt").is_none_or(|v| v.as_str() == Some(""))
                && value
                    .get("messages")
                    .is_none_or(|v| v.as_array().is_some_and(|a| a.is_empty()))
                && value.get("input").is_none();
            if !unload
                && let Some(name) = model
                && let Some(model) = gateway.catalog_model(&name).await
                && !model.is_remote()
            {
                let resident_device = gateway.image_runtime.resident_device().await;
                let prepared = if let Some(pci) = resident_device {
                    match pool
                        .prepare_with_resident_image(
                            parts.uri.path(),
                            &mut value,
                            &model.name,
                            &model.digest,
                            &pci,
                        )
                        .await
                    {
                        Err("image_resident_needs_eviction") => {
                            if let Err(code) = gateway.evict_images().await {
                                if let Some(lease) = &mut lease {
                                    let _ = lease.dispatched();
                                }
                                return error(StatusCode::SERVICE_UNAVAILABLE, code);
                            }
                            pool.prepare(parts.uri.path(), &mut value, &model.name, &model.digest)
                                .await
                        }
                        result => result,
                    }
                } else {
                    pool.prepare(parts.uri.path(), &mut value, &model.name, &model.digest)
                        .await
                };
                match prepared {
                    Ok(job) => {
                        address = job.address();
                        managed_job = Some(job);
                    }
                    Err(code) => return error(StatusCode::SERVICE_UNAVAILABLE, code),
                }
            } else {
                if let Err(code) = gateway.evict_images().await {
                    if let Some(lease) = &mut lease {
                        let _ = lease.dispatched();
                    }
                    return error(StatusCode::SERVICE_UNAVAILABLE, code);
                }
                if let Err(code) = pool.stop_all().await {
                    return error(StatusCode::SERVICE_UNAVAILABLE, code);
                }
            }
            let encoded = match serde_json::to_vec(&value) {
                Ok(bytes) => bytes,
                Err(_) => return error(StatusCode::BAD_REQUEST, "managed_request_json_invalid"),
            };
            parts.headers.remove(header::CONTENT_LENGTH);
            body = Body::from(encoded);
        } else if class != RequestClass::Metadata {
            if let Err(code) = gateway.evict_images().await {
                if let Some(lease) = &mut lease {
                    let _ = lease.dispatched();
                }
                return error(StatusCode::SERVICE_UNAVAILABLE, code);
            }
            if let Err(code) = pool.stop_all().await {
                return error(StatusCode::SERVICE_UNAVAILABLE, code);
            }
        }
    } else if class != RequestClass::Metadata
        && let Err(code) = gateway.evict_images().await
    {
        if let Some(lease) = &mut lease {
            let _ = lease.dispatched();
        }
        return error(StatusCode::SERVICE_UNAVAILABLE, code);
    }
    let observation =
        (class == RequestClass::Inference).then(|| Arc::new(Mutex::new(Observer::default())));
    let body = if let Some(observation) = &observation {
        Body::new(ObservedBody {
            inner: body,
            observation: observation.clone(),
        })
    } else {
        body
    };
    let path = parts
        .uri
        .path_and_query()
        .map(|p| p.as_str())
        .unwrap_or("/");
    parts.uri = match format!("http://{address}{path}").parse() {
        Ok(uri) => uri,
        Err(_) => return error(StatusCode::BAD_REQUEST, "invalid_request_target"),
    };
    strip_hop_headers(&mut parts.headers);
    parts.headers.insert(
        header::HOST,
        HeaderValue::from_str(&address.to_string()).unwrap(),
    );
    if let Some(lease) = &mut lease
        && let Err(code) = lease.dispatched()
    {
        return error(StatusCode::SERVICE_UNAVAILABLE, code);
    }
    let headers =
        (class != RequestClass::Metadata).then(|| Span::new(Stage::UpstreamHeaders, None, None));
    let upstream = match optional_timeout(
        response_deadline(gateway.config.response_header_timeout_seconds),
        gateway.client.request(Request::from_parts(parts, body)),
    )
    .await
    {
        Ok(Ok(response)) => {
            if let Some(span) = headers {
                span.finish(if response.status().is_success() {
                    Outcome::Success
                } else {
                    Outcome::Rejected
                });
            }
            response
        }
        // The request may already have reached the upstream. A managed worker
        // can prove that it stopped; an opaque upstream stays uncertain.
        Ok(Err(_)) => {
            if let Some(span) = headers {
                span.finish(Outcome::TransportError);
            }
            finish_uncertain(lease, managed_job).await;
            return error(StatusCode::BAD_GATEWAY, "upstream_transport_failed");
        }
        Err(_) => {
            if let Some(span) = headers {
                span.finish(Outcome::Timeout);
            }
            finish_uncertain(lease, managed_job).await;
            return error(StatusCode::GATEWAY_TIMEOUT, "upstream_headers_timeout");
        }
    };
    let (mut parts, body) = upstream.into_parts();
    if parts.status.is_success()
        && let Some(observation) = observation
    {
        let model = observation.lock().unwrap().model().map(str::to_owned);
        if let Some(name) = model {
            let model = gateway.catalog_model(&name).await;
            gateway.usage.record(model.as_ref(), crate::usage::now());
        }
    }
    // Mutations and opaque endpoints can change model artifacts. Never reuse a
    // pre-mutation identity for the next user request.
    if matches!(class, RequestClass::Catalog | RequestClass::Opaque) {
        *gateway.catalog.lock().await = None;
    }
    strip_hop_headers(&mut parts.headers);
    let idle = response_deadline(gateway.config.stream_idle_timeout_seconds);
    // A higher-priority request needing the GPU: the reply runs on for the grace, then ends
    // (a managed worker can be stopped cleanly; an opaque upstream finishes).
    let kind = parts.headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("");
    let notice = if kind.starts_with("application/x-ndjson") {
        Some(Bytes::from_static(b"{\"error\":\"kuno_preempted\"}\n"))
    } else if kind.starts_with("text/event-stream") {
        Some(Bytes::from_static(b"data: {\"error\":{\"message\":\"kuno_preempted\",\"type\":\"kuno_preempted\"}}\n\n"))
    } else {
        None
    };
    let preempt: Option<Pin<Box<dyn std::future::Future<Output = ()> + Send>>> = match (&lease, &managed_job) {
        (Some(lease), Some(_)) => {
            let (yields, grace) = (lease.yields(), Duration::from_secs(gateway.config.ollama_grace_seconds));
            Some(Box::pin(async move {
                yields.wait().await;
                tokio::time::sleep(grace).await;
            }))
        }
        _ => None,
    };
    let body = LeasedBody {
        preempt,
        notice,
        preempted: false,
        inner: Some(body),
        lease,
        managed_job,
        idle,
        timer: idle.map(|limit| Box::pin(tokio::time::sleep(limit))),
        settled: false,
        uncertain: false,
        lifecycle: (class != RequestClass::Metadata)
            .then(|| Span::new(Stage::UpstreamBody, None, None)),
    };
    Response::from_parts(parts, Body::new(body))
}

struct ObservedBody {
    inner: Body,
    observation: Arc<Mutex<Observer>>,
}

impl HttpBody for ObservedBody {
    type Data = Bytes;
    type Error = axum::Error;
    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        let frame = Pin::new(&mut self.inner).poll_frame(cx);
        if let Poll::Ready(Some(Ok(frame))) = &frame
            && let Some(bytes) = frame.data_ref()
        {
            self.observation.lock().unwrap().feed(bytes);
        }
        frame
    }
    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }
    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

/// Ties admission to the upstream body's lifetime, not the response headers.
/// Interrupted bodies mark the upstream uncertain before releasing the permit.
struct LeasedBody {
    /// Ready when the reply must make way (asked, and its grace over).
    preempt: Option<Pin<Box<dyn std::future::Future<Output = ()> + Send>>>,
    /// The stream's own error line for that (none: the body just ends).
    notice: Option<Bytes>,
    preempted: bool,
    inner: Option<Incoming>,
    lease: Option<Lease>,
    managed_job: Option<crate::managed::Job>,
    idle: Option<Duration>,
    timer: Option<Pin<Box<Sleep>>>,
    settled: bool,
    uncertain: bool,
    lifecycle: Option<Span>,
}

impl LeasedBody {
    fn observed(&mut self, outcome: Outcome) {
        if let Some(span) = self.lifecycle.take() {
            span.finish(outcome);
        }
    }

    fn finish(&mut self) {
        if self.settled {
            return;
        }
        self.settled = true;
        self.observed(Outcome::Success);
        if let Some(job) = self.managed_job.take() {
            job.complete();
        }
        if let Some(mut lease) = self.lease.take() {
            lease.complete();
        }
    }
}

impl HttpBody for LeasedBody {
    type Data = Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        if self.preempted {
            return Poll::Ready(None);
        }
        // Made way: the client gets the stream's error line and the end; the managed worker
        // is stopped (as for an interrupted reply), which frees the GPU and the lease.
        if self.preempt.as_mut().is_some_and(|p| p.as_mut().poll(cx).is_ready()) {
            self.preempt = None;
            self.preempted = true;
            self.uncertain = true;
            self.observed(Outcome::Cancelled);
            return Poll::Ready(self.notice.take().map(|n| Ok(Frame::data(n))));
        }
        match Pin::new(self.inner.as_mut().expect("response body present")).poll_frame(cx) {
            Poll::Ready(None) => {
                if !self.uncertain {
                    self.finish();
                }
                Poll::Ready(None)
            }
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(idle) = self.idle
                    && let Some(timer) = self.timer.as_mut()
                {
                    timer.as_mut().reset(tokio::time::Instant::now() + idle);
                }
                if !self.uncertain && self.inner.as_ref().is_none_or(HttpBody::is_end_stream) {
                    self.finish();
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(Some(Err(_))) => {
                self.uncertain = true;
                self.observed(Outcome::BodyError);
                Poll::Ready(Some(Err(std::io::Error::other("upstream_body_failed"))))
            }
            Poll::Pending => {
                if self
                    .timer
                    .as_mut()
                    .is_some_and(|timer| timer.as_mut().poll(cx).is_ready())
                {
                    self.uncertain = true;
                    self.observed(Outcome::Timeout);
                    Poll::Ready(Some(Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "upstream_body_timeout",
                    ))))
                } else {
                    Poll::Pending
                }
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        self.preempted || self.inner.as_ref().is_none_or(HttpBody::is_end_stream)
    }
    fn size_hint(&self) -> SizeHint {
        self.inner
            .as_ref()
            .map(HttpBody::size_hint)
            .unwrap_or_default()
    }
}

impl Drop for LeasedBody {
    fn drop(&mut self) {
        if self.settled {
            return;
        }
        if !self.uncertain && self.inner.as_ref().is_none_or(HttpBody::is_end_stream) {
            self.finish();
            return;
        }
        self.settled = true;
        self.observed(Outcome::Cancelled);
        let Some(mut lease) = self.lease.take() else {
            return;
        };
        let job = self.managed_job.take();
        let body = if self.uncertain {
            None
        } else {
            self.inner.take()
        };
        let uncertain = self.uncertain;
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let limit = self.idle;
        runtime.spawn(async move {
            let completed = if uncertain {
                false
            } else if let Some(mut body) = body {
                let drain = Span::new(Stage::UpstreamDrain, None, None);
                // Discarding until EOF proves completion without retaining or
                // replaying content. Only an explicitly configured idle limit
                // applies; continuing response progress resets that limit.
                let result = async {
                    while let Some(frame) = optional_timeout(
                        limit,
                        std::future::poll_fn(|cx| Pin::new(&mut body).poll_frame(cx)),
                    )
                    .await?
                    {
                        if frame.is_err() {
                            return Ok::<_, tokio::time::error::Elapsed>(false);
                        }
                    }
                    Ok(true)
                }
                .await;
                drain.finish(match result {
                    Ok(true) => Outcome::Success,
                    Ok(false) => Outcome::BodyError,
                    Err(_) => Outcome::Timeout,
                });
                result.unwrap_or(false)
            } else {
                false
            };
            if completed {
                lease.complete();
                if let Some(job) = job {
                    job.complete();
                }
            } else if let Some(job) = job
                && job.abort().await.is_ok()
            {
                lease.complete();
            }
        });
    }
}

async fn native_catalog(gateway: Arc<Gateway>, request: Request) -> Response {
    let path = request.uri().path().to_owned();
    let (mut parts, body) = request.into_parts();
    let target = parts
        .uri
        .path_and_query()
        .map(|p| p.as_str())
        .unwrap_or("/");
    parts.uri = match format!("http://{}{}", gateway.config.upstream, target).parse() {
        Ok(uri) => uri,
        Err(_) => return error(StatusCode::BAD_GATEWAY, "upstream_uri_invalid"),
    };
    strip_hop_headers(&mut parts.headers);
    parts.headers.insert(
        header::HOST,
        HeaderValue::from_str(&gateway.config.upstream.to_string()).unwrap(),
    );
    let response = match gateway
        .client
        .request(Request::from_parts(parts, body))
        .await
    {
        Ok(r) => r,
        Err(_) => return error(StatusCode::BAD_GATEWAY, "upstream_connection_failed"),
    };
    if !response.status().is_success() {
        return response.map(Body::new);
    }
    let bytes = match axum::body::to_bytes(Body::new(response.into_body()), 2 * 1024 * 1024).await {
        Ok(b) => b,
        Err(_) => return error(StatusCode::BAD_GATEWAY, "native_catalog_unavailable"),
    };
    let mut value: serde_json::Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return error(StatusCode::BAD_GATEWAY, "native_catalog_invalid"),
    };
    let key = if path == "/api/tags" {
        "models"
    } else {
        "data"
    };
    let Some(models) = value.get_mut(key).and_then(serde_json::Value::as_array_mut) else {
        return error(StatusCode::BAD_GATEWAY, "native_catalog_invalid");
    };
    for (name, metadata) in gateway.native_catalog_entries() {
        if !models
            .iter()
            .any(|m| m["name"] == name.as_str() || m["id"] == name.as_str())
        {
            models.push(if key == "models" {
                metadata
            } else {
                serde_json::json!({"id":name,"object":"model","owned_by":"kuno","created":1792368000})
            });
        }
    }
    Json(value).into_response()
}

fn vectorize_capabilities(gateway: &Gateway) -> kuno_protocol::VectorizeCapabilities {
    let workflows: Vec<_> = crate::vectorize::WORKFLOWS
        .iter()
        .map(|w| {
            let model = gateway.config.vectorize.as_ref().and_then(|c| c.workflows.get(w.id));
            let (state, reason) = match model.map(|m| m.ready()) {
                None => ("disabled", None),
                Some(Ok(())) => ("ready", None),
                Some(Err(code)) => ("unavailable", Some(code.to_owned())),
            };
            kuno_protocol::VectorizeWorkflowCapability {
                id: w.id.into(),
                state: state.into(),
                reason,
                canvas: w.canvas,
                max_outputs: w.max_outputs,
                default_outputs: w.default_outputs,
            }
        })
        .collect();
    let (state, reason) = if workflows.iter().any(|w| w.state == "ready") {
        ("ready", None)
    } else if let Some(w) = workflows.iter().find(|w| w.state == "unavailable") {
        ("unavailable", w.reason.clone())
    } else {
        ("disabled", None)
    };
    kuno_protocol::VectorizeCapabilities {
        api_version: 1,
        access: "trusted_lan".into(),
        state: state.into(),
        reason,
        path: kuno_protocol::VECTORIZE_PATH.into(),
        workflows,
        max_request_bytes: kuno_protocol::MAX_VECTORIZE_REQUEST_BYTES,
        max_image_bytes: kuno_protocol::MAX_VECTORIZE_IMAGE_BYTES,
        max_image_side: kuno_protocol::MAX_VECTORIZE_IMAGE_SIDE,
    }
}

/// `POST /kuno/v1/models/release {"models": [...]}`: their protection windows end now (a
/// courtesy, e.g. before a long tool runs). Never interrupts or unloads anything itself.
async fn release_models(State(gateway): State<Arc<Gateway>>, body: axum::body::Bytes) -> Response {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&body) else {
        return error(StatusCode::BAD_REQUEST, "release_request_invalid");
    };
    let Some(models) = value.get("models").and_then(serde_json::Value::as_array) else {
        return error(StatusCode::BAD_REQUEST, "release_request_invalid");
    };
    let names: Vec<String> = models.iter().filter_map(|m| m.as_str().map(str::to_owned)).collect();
    if names.len() != models.len() || names.len() > 64 {
        return error(StatusCode::BAD_REQUEST, "release_request_invalid");
    }
    gateway.release(&names);
    Json(serde_json::json!({"released": names})).into_response()
}

/// Picture to SVG: validated and the picture's place on the canvas found before admission,
/// then (the other models off the GPU) the worker writes the SVG, streamed as NDJSON:
/// `started` (canvas and content box), `text` pieces, then one `result` (the whole SVG) or
/// `error`. A client that goes away stops the worker.
async fn vectorize_image(State(gateway): State<Arc<Gateway>>, request: Request) -> Response {
    use base64::Engine;
    let bytes = match tokio::time::timeout(
        Duration::from_secs(120),
        axum::body::to_bytes(request.into_body(), kuno_protocol::MAX_VECTORIZE_REQUEST_BYTES),
    )
    .await
    {
        Ok(Ok(bytes)) => zeroize::Zeroizing::new(bytes.to_vec()),
        Ok(Err(_)) => return error(StatusCode::PAYLOAD_TOO_LARGE, "vectorize_request_too_large"),
        Err(_) => return error(StatusCode::REQUEST_TIMEOUT, "vectorize_request_timeout"),
    };
    let mut body: kuno_protocol::VectorizeRequest = match serde_json::from_slice(&bytes) {
        Ok(b) => b,
        Err(_) => return error(StatusCode::BAD_REQUEST, "vectorize_request_invalid"),
    };
    drop(bytes);
    let workflow = body.validate().and_then(|()| {
        let w = crate::vectorize::workflow(&body.workflow).ok_or("unsupported_vectorize_workflow")?;
        match body.max_tokens {
            Some(n) if n > w.max_outputs => Err("vectorize_max_tokens_invalid"),
            _ => Ok(w),
        }
    });
    let workflow = match workflow {
        Ok(w) => w,
        Err(code) => {
            zeroize::Zeroize::zeroize(&mut body.image);
            return error(StatusCode::BAD_REQUEST, code);
        }
    };
    let picture = base64::engine::general_purpose::STANDARD.decode(body.image.trim()).map(zeroize::Zeroizing::new);
    zeroize::Zeroize::zeroize(&mut body.image);
    let picture = match picture {
        Ok(p) if !p.is_empty() && p.len() <= kuno_protocol::MAX_VECTORIZE_IMAGE_BYTES => p,
        _ => return error(StatusCode::BAD_REQUEST, "vectorize_image_invalid"),
    };
    let Ok([x, y, w, h]) = (workflow.content)(&picture) else {
        return error(StatusCode::BAD_REQUEST, "vectorize_image_invalid");
    };
    let content = kuno_protocol::ContentBox { x: x as u32, y: y as u32, width: w as u32, height: h as u32 };
    // (Requests are checked whole before the configuration, as the other media routes.)
    let Some(model) = gateway.config.vectorize.as_ref().and_then(|c| c.workflows.get(workflow.id)) else {
        return error(StatusCode::SERVICE_UNAVAILABLE, "vectorize_not_configured");
    };
    if let Err(code) = model.launch(workflow) {
        return error(StatusCode::SERVICE_UNAVAILABLE, code);
    }
    let seed = body.seed.as_deref().and_then(|s| s.parse::<u64>().ok()).unwrap_or_else(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64)
    });
    let request = crate::native_protocol::Generate {
        prompt: zeroize::Zeroizing::new(workflow.prompt.as_bytes().to_vec()),
        outputs: body.max_tokens.unwrap_or(workflow.default_outputs),
        context: workflow.context,
        seed,
        temperature: body.temperature.unwrap_or(0.0),
        top_p: body.top_p.unwrap_or(1.0),
        min_p: body.min_p.unwrap_or(0.0),
        top_k: body.top_k.unwrap_or(0) as i32,
        continuation: false,
        images: vec![picture],
        free: None,
        free_ram: None,
        skip: 0.0,
        cache_key: None,
    };
    let priority = match crate::admission::Priority::parse(body.priority.as_ref().map(|p| serde_json::Value::String(p.clone())).as_ref()) {
        Ok(p) => p,
        Err(code) => return error(StatusCode::BAD_REQUEST, code),
    };
    let admitted = match admit_native(&gateway, Native::Vectorize, Some(workflow.id), priority, &body.keep_loaded.clone().unwrap_or_default(), &body.release.clone().unwrap_or_default()).await {
        Ok(a) => a,
        Err(code) => return error(StatusCode::SERVICE_UNAVAILABLE, code),
    };
    // Its launch on the GPU it was placed on.
    let launch = admitted.placement.launch.clone();
    // A worker holding another workflow's model is replaced.
    let loaded = gateway.vectorize_loaded.lock().map(|l| l.clone()).unwrap_or_default();
    if loaded.as_deref() != Some(workflow.id) {
        if let Err(code) = gateway.vectorize_runtime.evict().await {
            admitted.ended(&gateway);
            return error(StatusCode::SERVICE_UNAVAILABLE, code);
        }
        if let Ok(mut l) = gateway.vectorize_loaded.lock() {
            *l = Some(workflow.id.to_owned());
        }
    }
    let mut admitted = admitted;
    if let Err(code) = admitted.lease.dispatched() {
        admitted.ended(&gateway);
        return error(StatusCode::SERVICE_UNAVAILABLE, code);
    }
    let (sender, receiver) = tokio::sync::mpsc::channel(8);
    let task_gateway = gateway.clone();
    tokio::spawn(async move {
        let settled = task_gateway.vectorize_runtime.run_with(&launch, request, sender, true).await;
        admitted.ended(&task_gateway);
        // Stopped after a few idle minutes (its memory back to language models).
        let seen = task_gateway.vectorize_runtime.uses();
        let idle = task_gateway.clone();
        tokio::spawn(async move {
            tokio::time::sleep(crate::vectorize::IDLE).await;
            let _ = idle.vectorize_runtime.evict_if_idle(seen).await;
        });
        if settled {
            admitted.lease.complete();
        }
    });
    let canvas = workflow.canvas;
    let started = serde_json::json!({"type":"started","canvas":{"width":canvas,"height":canvas},"content":content});
    let events = futures_util::stream::unfold(
        (receiver, Some(started), zeroize::Zeroizing::new(String::new()), false),
        move |(mut receiver, mut first, mut svg, terminal)| async move {
            if terminal {
                return None;
            }
            let mut terminal = false;
            let value = match first.take() {
                Some(v) => v,
                None => match receiver.recv().await {
                    Some(crate::native_text::Event::Text(bytes)) => match std::str::from_utf8(&bytes) {
                        Ok(text) => {
                            svg.push_str(text);
                            serde_json::json!({"type":"text","text":text})
                        }
                        Err(_) => {
                            terminal = true;
                            serde_json::json!({"type":"error","code":"native_worker_utf8_invalid"})
                        }
                    },
                    Some(crate::native_text::Event::Done(m)) => {
                        terminal = true;
                        serde_json::json!({"type":"result","mime_type":"image/svg+xml","svg":svg.as_str(),
                            "complete":m.eos,"tokens":m.outputs,"canvas":{"width":canvas,"height":canvas},"content":content,
                            "prompt_ms":m.prompt_ns / 1_000_000,"generate_ms":m.eval_ns / 1_000_000,"total_ms":m.total_ns / 1_000_000})
                    }
                    Some(crate::native_text::Event::Failed(code)) => {
                        terminal = true;
                        let code = if code == "native_images_invalid" { "vectorize_image_invalid" } else { code };
                        serde_json::json!({"type":"error","code":code})
                    }
                    // (Vectorize is never paused.)
                    Some(crate::native_text::Event::Idle) => serde_json::json!({"type":"text","text":""}),
                    None => {
                        terminal = true;
                        serde_json::json!({"type":"error","code":"native_worker_response_incomplete"})
                    }
                },
            };
            let mut line = serde_json::to_vec(&value).unwrap();
            drop(value);
            line.push(b'\n');
            Some((Ok::<_, std::convert::Infallible>(line), (receiver, None, svg, terminal)))
        },
    );
    (
        [
            (header::CONTENT_TYPE, "application/x-ndjson"),
            (header::CACHE_CONTROL, "no-store"),
            (header::HeaderName::from_static("x-accel-buffering"), "no"),
        ],
        Body::from_stream(events),
    )
        .into_response()
}

async fn native_inference(
    gateway: Arc<Gateway>,
    value: serde_json::Value,
    path: &str,
    native: Native,
) -> Response {
    let mut value = value;
    // The scheduler's fields (Kuno's; Ollama ignores them).
    let priority = match crate::admission::Priority::parse(value.get("priority")) {
        Ok(p) => p,
        Err(code) => return error(StatusCode::BAD_REQUEST, code),
    };
    let names = |key: &str| -> Vec<String> {
        value.get(key).and_then(serde_json::Value::as_array).map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect()).unwrap_or_default()
    };
    let (keep, release) = (names("keep_loaded"), names("release"));
    // (The name asked for: a funky name runs the same model, not exactly.)
    let asked = value.get("model").and_then(serde_json::Value::as_str).unwrap_or_default().to_owned();
    let format = match native {
        // (The enrolled model's format: Qwen3.8 Flash Next's or Qwen4's.)
        Native::Text(i) => gateway.config.native_text[i].format(),
        Native::Ollama(_) => crate::native_chat::Format::Qwen,
        Native::Glm => crate::native_chat::Format::Glm,
        Native::Vectorize => return error(StatusCode::NOT_FOUND, "model_not_found"),
    };
    let template = match native {
        Native::Ollama(i) => Some(gateway.takeover[i].0.template_for(crate::native_text::has_tools(&value))),
        _ => None,
    };
    // What people wrote cannot carry the prompt's structure (its CONTROL tokens). (A request
    // that is invalid anyway says so first.)
    match if crate::native_text::Guard::needed(&value) { gateway.guard(native).await.map(Some) } else { Ok(None) } {
        Ok(guard) => guard.iter().for_each(|g| g.apply(&mut value)),
        Err(code) => {
            if let Err(invalid) = crate::native_text::prepare_for(path, &value, format, template) {
                crate::native_text::scrub_json(&mut value);
                return error(StatusCode::BAD_REQUEST, invalid);
            }
            crate::native_text::scrub_json(&mut value);
            return error(StatusCode::SERVICE_UNAVAILABLE, code);
        }
    }
    let prepared = crate::native_text::prepare_for(path, &value, format, template);
    // A taken-over model offered tools: the same request without them, asked instead when the
    // model calls a function none defines (it had no use for them).
    let fallback = match native {
        Native::Ollama(i) if crate::native_text::has_tools(&value) => {
            let mut plain = value.clone();
            if let Some(o) = plain.as_object_mut() {
                o.remove("tools");
            }
            let p = crate::native_text::prepare_for(path, &plain, format, Some(&gateway.takeover[i].0.template));
            crate::native_text::scrub_json(&mut plain);
            let tools = crate::native_chat::tools(value.get("tools")).unwrap_or_default();
            p.ok().and_then(|p| p.request).map(|r| (r, tools))
        }
        _ => None,
    };
    crate::native_text::scrub_json(&mut value);
    drop(value);
    let mut prepared = match prepared {
        Ok(p) => p,
        Err(code) => return error(StatusCode::BAD_REQUEST, code),
    };
    if let (Native::Glm, Some(c), Some(r)) = (native, gateway.config.glm.as_ref(), prepared.request.as_mut()) {
        r.skip = c.skip_for(&asked);
    }
    let (model, launch) = match native {
        Native::Text(i) => {
            let c = &gateway.config.native_text[i];
            (c.model.clone(), c.launch())
        }
        Native::Glm => match gateway
            .config
            .glm
            .as_ref()
            .map(|c| (if c.skip_for(&asked) > 0.0 { asked.clone() } else { c.model.clone() }, c.launch()))
        {
            Some((m, Ok(l))) => (m, l),
            Some((_, Err(code))) => return error(StatusCode::SERVICE_UNAVAILABLE, code),
            None => return error(StatusCode::SERVICE_UNAVAILABLE, "native_text_unavailable"),
        },
        Native::Ollama(i) => match gateway.takeover[i].0.launch() {
            Ok(l) => (gateway.takeover[i].0.name.clone(), l),
            Err(code) => return error(StatusCode::SERVICE_UNAVAILABLE, code),
        },
        Native::Vectorize => return error(StatusCode::NOT_FOUND, "model_not_found"),
    };
    let chat = prepared.chat;
    let stream = prepared.stream;
    let _ = launch;
    // An unload (`keep_alive: 0` and nothing to answer): every GPU, then it stops.
    let Some(request) = prepared.request else {
        let mut lease = match gateway.admission.acquire_all(priority).await {
            Ok(lease) => Some(lease),
            Err(code) => return error(StatusCode::SERVICE_UNAVAILABLE, code),
        };
        if let Some(lease) = &mut lease
            && let Err(code) = lease.dispatched()
        {
            return error(StatusCode::SERVICE_UNAVAILABLE, code);
        }
        let result = gateway.native(native).evict().await;
        // evict only returns after wait/reap; a live process retains uncertainty.
        if result != Err("native_worker_reap_failed")
            && let Some(lease) = &mut lease
        {
            lease.complete();
        }
        return match result {
            Ok(()) => {
                let mut v = crate::native_text::chunk(&model, chat, "", None);
                v["done"] = true.into();
                v["done_reason"] = "unload".into();
                Json(v).into_response()
            }
            Err(code) => error(StatusCode::SERVICE_UNAVAILABLE, code),
        };
    };
    // Placed (where it is loaded, or where it fits: the scheduler), what was in the way stopped.
    let mut admitted = match admit_native(&gateway, native, None, priority, &keep, &release).await {
        Ok(a) => a,
        Err(code) => return error(StatusCode::SERVICE_UNAVAILABLE, code),
    };
    if let Err(code) = admitted.lease.dispatched() {
        admitted.ended(&gateway);
        return error(StatusCode::SERVICE_UNAVAILABLE, code);
    }
    let launch = admitted.placement.launch.clone();
    // How the reply ended decides the model's window (a tool call: protected a few seconds).
    let ending = Arc::new(Ending::new(admitted.placement.need.unit.clone(), priority));
    let preload = request.outputs == 0;
    let mut output = prepared.output;
    let (sender, mut receiver) = tokio::sync::mpsc::channel(2);
    let task_gateway = gateway.clone();
    let task_ending = ending.clone();
    let task_keep = keep.clone();
    tokio::spawn(async move {
        let runtime = task_gateway.native(native);
        let mut slot = Some(admitted);
        let settled = match fallback {
            // (A preload has nothing to pause.)
            None if !preload => run_resumable(&task_gateway, native, &mut slot, request, sender, &task_keep).await,
            None => runtime.run(&launch, request, sender).await,
            Some((plain, tools)) => {
                // The reply held while it may be a call; an invented one is dropped and the
                // request asked again without tools (nothing was sent of the first).
                let (inner, mut events) = tokio::sync::mpsc::channel(64);
                let relay = async {
                    let mut held: Vec<crate::native_text::Event> = Vec::new();
                    let mut text = zeroize::Zeroizing::new(String::new());
                    let mut passing = false;
                    while let Some(event) = events.recv().await {
                        if passing {
                            if sender.send(event).await.is_err() {
                                return false;
                            }
                            continue;
                        }
                        let end = !matches!(event, crate::native_text::Event::Text(_));
                        if let crate::native_text::Event::Text(b) = &event {
                            text.push_str(&String::from_utf8_lossy(b));
                        }
                        held.push(event);
                        match crate::native_chat::may_be_call(&text, end) {
                            Some(false) => passing = true,
                            Some(true) if end => {
                                if matches!(held.last(), Some(crate::native_text::Event::Done(_))) && crate::native_chat::invented_call(&text, &tools) {
                                    return true;
                                }
                                passing = true;
                            }
                            _ => {}
                        }
                        if passing {
                            for e in held.drain(..) {
                                if sender.send(e).await.is_err() {
                                    return false;
                                }
                            }
                        }
                    }
                    for e in held.drain(..) {
                        let _ = sender.send(e).await;
                    }
                    false
                };
                let (ran, retry) = tokio::join!(runtime.run(&launch, request, inner), relay);
                if retry && ran {
                    runtime.run(&launch, plain, sender).await
                } else {
                    ran
                }
            }
        };
        let closed = if !prepared.keep_alive {
            task_gateway.native(native).evict().await
        } else {
            Ok(())
        };
        // GLM holds most of the host's RAM: stopped after a few idle minutes.
        if native == Native::Glm && prepared.keep_alive {
            let seen = task_gateway.glm_runtime.uses();
            let idle = task_gateway.clone();
            tokio::spawn(async move {
                tokio::time::sleep(crate::glm::IDLE).await;
                let _ = idle.glm_runtime.evict_if_idle(seen).await;
            });
        }
        if let Some(admitted) = &mut slot {
            admitted.ended(&task_gateway);
            if settled && closed != Err("native_worker_reap_failed") {
                admitted.lease.complete();
            }
        }
        if prepared.keep_alive {
            task_ending.task_done(&task_gateway);
        }
    });
    if !stream {
        let mut collected = crate::native_chat::Collected::default();
        while let Some(event) = receiver.recv().await {
            match event {
                crate::native_text::Event::Text(bytes) => {
                    let part = match std::str::from_utf8(&bytes) {
                        Ok(v) => v,
                        Err(_) => {
                            return error(StatusCode::BAD_GATEWAY, "native_worker_utf8_invalid");
                        }
                    };
                    match output.feed(part, false) {
                        Ok(delta) => collected.push(delta),
                        Err(code) => return error(StatusCode::BAD_GATEWAY, code),
                    }
                }
                crate::native_text::Event::Done(metrics) => {
                    match output.feed("", true) {
                        Ok(delta) => collected.push(delta),
                        Err(code) => return error(StatusCode::BAD_GATEWAY, code),
                    }
                    ending.decided(&gateway, output.called());
                    let mut v =
                        crate::native_text::chunk(&model, chat, &collected.content, Some(&metrics));
                    collected.annotate(&mut v, chat);
                    if preload {
                        v["done_reason"] = "load".into();
                    }
                    return Json(v).into_response();
                }
                crate::native_text::Event::Failed(code) => {
                    return error(crate::native_text::error_status(code), code);
                }
                crate::native_text::Event::Idle => {}
            }
        }
        return error(StatusCode::BAD_GATEWAY, "native_worker_response_incomplete");
    }
    // Hold headers through startup/load: an OOM before the first token is a
    // real HTTP503. Later stream failures use the ordinary NDJSON error form.
    let first = match receiver.recv().await {
        Some(crate::native_text::Event::Failed(code)) => {
            return error(crate::native_text::error_status(code), code);
        }
        Some(event) => event,
        None => return error(StatusCode::BAD_GATEWAY, "native_worker_response_incomplete"),
    };
    let stream_gateway = gateway.clone();
    let events = futures_util::stream::unfold(
        (receiver, model, Some(first), output, false),
        move |(mut receiver, model, mut first, mut output, mut terminal)| {
        let (gateway, ending) = (stream_gateway.clone(), ending.clone());
        async move {
            if terminal {
                return None;
            }
            let mut value = loop {
                let event = match first.take() {
                    Some(event) => event,
                    None => receiver.recv().await?,
                };
                break match event {
                    crate::native_text::Event::Text(bytes) => match std::str::from_utf8(&bytes) {
                        Ok(text) => match output.feed(text, false) {
                            // (Nothing to show yet, e.g. a tool call being held: no empty chunk.)
                            Ok(delta) if delta.is_empty() => continue,
                            Ok(mut delta) => {
                                let mut v =
                                    crate::native_text::chunk(&model, chat, &delta.content, None);
                                delta.annotate(&mut v, chat);
                                v
                            }
                            Err(code) => {
                                terminal = true;
                                serde_json::json!({"error":code})
                            }
                        },
                        Err(_) => {
                            terminal = true;
                            serde_json::json!({"error":"native_worker_utf8_invalid"})
                        }
                    },
                    crate::native_text::Event::Done(metrics) => {
                        terminal = true;
                        let fed = output.feed("", true);
                        ending.decided(&gateway, output.called());
                        match fed {
                            Ok(mut delta) => {
                                let mut v = crate::native_text::chunk(
                                    &model,
                                    chat,
                                    &delta.content,
                                    Some(&metrics),
                                );
                                delta.annotate(&mut v, chat);
                                if preload {
                                    v["done_reason"] = "load".into();
                                }
                                v
                            }
                            Err(code) => serde_json::json!({"error":code}),
                        }
                    }
                    crate::native_text::Event::Failed(code) => {
                        terminal = true;
                        serde_json::json!({"error":code})
                    }
                    // Paused: an empty chunk, so the stream does not look dead.
                    crate::native_text::Event::Idle => crate::native_text::chunk(&model, chat, "", None),
                };
            };
            let mut encoded = serde_json::to_vec(&value).unwrap();
            crate::native_text::scrub_json(&mut value);
            encoded.push(b'\n');
            Some((
                Ok::<_, std::convert::Infallible>(encoded),
                (receiver, model, first, output, terminal),
            ))
        }},
    );
    (
        [
            (header::CONTENT_TYPE, "application/x-ndjson"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        Body::from_stream(events),
    )
        .into_response()
}

#[cfg(test)]
mod response_deadline_tests {
    use super::*;

    #[tokio::test]
    async fn privacy_failure_never_polls_the_content_body() {
        let polls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = polls.clone();
        let body = Body::from_stream(futures_util::stream::poll_fn(move |_| {
            seen.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Poll::Ready(Some(Ok::<_, std::convert::Infallible>(Bytes::from_static(
                b"{}",
            ))))
        }));
        let request = Request::builder().body(body).unwrap();
        let result = image_recipe(request, async { Err("image_privacy_unavailable") }).await;
        assert_eq!(
            result.err(),
            Some((StatusCode::SERVICE_UNAVAILABLE, "image_privacy_unavailable"))
        );
        assert_eq!(polls.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    #[tokio::test(start_paused = true)]
    async fn disabled_deadline_allows_long_work_and_preserves_backend_errors() {
        let future = async {
            tokio::time::sleep(Duration::from_secs(3_600)).await;
            Err::<(), _>("backend_failed")
        };
        assert_eq!(
            optional_timeout(response_deadline(0), future)
                .await
                .unwrap(),
            Err("backend_failed")
        );
    }

    #[tokio::test(start_paused = true)]
    async fn explicit_deadline_still_expires() {
        assert!(
            optional_timeout(response_deadline(300), std::future::pending::<()>())
                .await
                .is_err()
        );
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    #[test]
    fn taken_over_shows_gain_continuation_once() {
        let mut show = json!({"capabilities": ["completion", "tools"], "template": "t"});
        super::with_continuation(&mut show);
        super::with_continuation(&mut show);
        assert_eq!(show["capabilities"], json!(["completion", "tools", "continuation"]));
        let mut bare = json!({"template": "t"});
        super::with_continuation(&mut bare);
        assert_eq!(bare["capabilities"], json!(["completion", "continuation"]));
    }

    #[test]
    fn what_a_model_gives_up_is_measured_or_derived() {
        let run = |mib: Option<u64>, vram: u64, freeable: Option<u64>| {
            serde_json::from_value::<crate::benchmark::Run>(json!({
                "model": "m", "model_fingerprint": "", "device": "0000:2d:00.0", "kuno_version": "",
                "expert_mib": mib, "outcome": "ok", "load_cold_s": null, "load_warm_s": null,
                "vram_bytes": vram, "ram_bytes": null, "prefill_tokens": null, "prefill_tok_s": null,
                "decode_tokens": null, "decode_tok_s": null, "output_correct": true,
                "freeable_bytes": freeable, "measured_unix": 0
            }))
            .unwrap()
        };
        let mut store = crate::benchmark::Store::default();
        // (A model too large for host memory without experts on the GPU: measured only.)
        store.runs.push(run(None, 30 << 30, Some(15 << 30)));
        assert_eq!(super::shrink(&store, "m", "0000:2d:00.0", None), Some(15 << 30));
        store.runs[0].freeable_bytes = None;
        assert_eq!(super::shrink(&store, "m", "0000:2d:00.0", None), None);
        store.runs.push(run(Some(0), 13 << 30, None));
        assert_eq!(super::shrink(&store, "m", "0000:2d:00.0", None), Some(17 << 30));
    }
}
