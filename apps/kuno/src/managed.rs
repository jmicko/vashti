//! Placement plans executed against a Kuno-owned Ollama worker. The returned
//! job owns its reservation until verified upstream completion. This supervisor
//! is separate from the legacy opaque gateway until routing is fully integrated.
use crate::{
    learning::{Failure, FailureKind, History, MemorySample, Outcome, ResidentWorkload},
    lifecycle::{Outcome as EventOutcome, Span, Stage},
    placement::{self, Candidate, Decision, Device, Requirement, Resident, Snapshot, Workload},
    reservations::{Reservation, Reservations, Resource, Scope},
    worker::{Worker, WorkerConfig},
};
use std::{
    collections::BTreeMap,
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::{Mutex, OwnedMutexGuard};

type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone)]
pub struct LoadRequest {
    pub model: String,
    pub digest: String,
    pub context: u32,
    /// Estimate for this exact workload on this backend, including KV/cache
    /// and workspace. Unknown workloads need an isolated profiling operation;
    /// a file-size estimate must not be labelled a measured profile.
    pub resident_bytes: u64,
    pub peak_bytes: u64,
}

struct Record {
    workload: Workload,
    context: u32,
    last_used: u64,
    /// Loaded partly (or wholly) in host memory: accepted so (`spill`).
    spilled: bool,
}
struct State {
    worker: Option<Worker>,
    records: BTreeMap<String, Record>,
    sequence: u64,
    profiles: BTreeMap<(String, u32), (u64, u64)>,
}

pub struct ManagedWorker {
    config: WorkerConfig,
    id: String,
    reserve: u64,
    reservations: Arc<Reservations>,
    state: Arc<Mutex<State>>,
    pid: AtomicU32,
    // Separate from the job-held state lock so diagnostics stay responsive.
    history: std::sync::Mutex<History>,
    /// Loads may spill to host memory (the pool's largest GPU: a model too large for it
    /// runs slower rather than not at all), and whether this worker's Ollama has (holding
    /// host memory until it stops).
    spill: std::sync::atomic::AtomicBool,
    spilled: std::sync::atomic::AtomicBool,
}

impl ManagedWorker {
    pub fn new(
        config: WorkerConfig,
        id: String,
        reserve: u64,
        reservations: Arc<Reservations>,
    ) -> Result<Arc<Self>> {
        config.validate()?;
        if id.is_empty() || id.len() > 128 || id.chars().any(char::is_control) || reserve == 0 {
            return Err("managed_worker_configuration_invalid");
        }
        Ok(Arc::new(Self {
            config,
            id,
            reserve,
            reservations,
            state: Arc::new(Mutex::new(State {
                worker: None,
                records: BTreeMap::new(),
                sequence: 0,
                profiles: BTreeMap::new(),
            })),
            pid: AtomicU32::new(0),
            history: std::sync::Mutex::new(History::default()),
            spill: Default::default(),
            spilled: Default::default(),
        }))
    }

    /// Whether loads here may spill to host memory (see `spill`).
    pub fn allow_spill(&self, yes: bool) {
        self.spill.store(yes, Ordering::Release);
    }
    /// Its Ollama holds a model partly in host memory (until it stops).
    pub fn spilled(&self) -> bool {
        self.running() && self.spilled.load(Ordering::Acquire)
    }
    pub fn pci_address(&self) -> &str {
        self.config.device.pci_address()
    }

    fn device_id(&self) -> String {
        format!("pci:{}", self.config.device.pci_address())
    }
    fn scope(&self) -> Scope {
        [
            Resource::Device(self.device_id()),
            Resource::Worker(self.id.clone()),
        ]
        .into()
    }

    /// Stops a quarantined owned worker before reopening its reservation. Does
    /// not affect other workers or infer that failed combinations are unsafe.
    /// The reservation stays quarantined unless the worker's process group is
    /// proven empty; a later attempt can retry the same proof.
    pub async fn recover(&self) -> Result<()> {
        let mut state = self.state.lock().await;
        if !self
            .reservations
            .quarantined()
            .contains(&Resource::Worker(self.id.clone()))
        {
            return Err("managed_worker_not_quarantined");
        }
        if let Some(worker) = &mut state.worker {
            worker.stop().await?;
        }
        state.worker = None;
        self.pid.store(0, Ordering::Release);
        state.records.clear();
        self.reservations.reconciled(&self.scope())
    }

    async fn spawn_locked(&self, state: &mut State, image_resident: bool) -> Result<()> {
        if state.worker.is_none() {
            if !image_resident {
                let samples = self.unloaded_samples().await;
                self.history.lock().unwrap().calibrate(&samples);
                state.profiles.clear();
            }
            let worker = Worker::spawn(self.config.clone())?;
            self.spilled.store(false, Ordering::Release);
            self.pid.store(
                worker.process_id().ok_or("worker_pid_unavailable")?,
                Ordering::Release,
            );
            state.worker = Some(worker);
            state.records.clear();
        }
        Ok(())
    }

    /// Establish device ownership before an installed gateway accepts traffic.
    /// This performs discovery only; no model or user content is loaded.
    pub async fn initialize(&self) -> Result<()> {
        let mut lease = self.reservations.acquire(self.scope()).await?;
        let mut state = self.state.lock().await;
        lease.dispatched()?;
        if let Err(error) = self.spawn_locked(&mut state, false).await {
            lease.complete();
            return Err(error);
        }
        let result = state.worker.as_mut().unwrap().ready().await;
        if result.is_err() {
            state.worker.as_mut().unwrap().stop().await?;
            state.worker = None;
            self.pid.store(0, Ordering::Release);
        }
        lease.complete();
        result
    }

    pub async fn prepare(self: &Arc<Self>, request: LoadRequest) -> Result<Job> {
        self.prepare_inner(request, false).await
    }

    /// Shared-device preparation may only use a profile learned before the
    /// image was retained. An isolated probe while image weights are resident
    /// would both risk CPU spill and mistake those allocations for a baseline.
    pub async fn prepare_with_resident_image(
        self: &Arc<Self>,
        request: LoadRequest,
    ) -> Result<Job> {
        self.prepare_inner(request, true).await
    }

    pub async fn resident_image_eligible(&self, digest: &str, context: u32) -> bool {
        let state = self.state.lock().await;
        state.profiles.contains_key(&(digest.to_owned(), context))
    }

    async fn prepare_inner(
        self: &Arc<Self>,
        request: LoadRequest,
        image_resident: bool,
    ) -> Result<Job> {
        if request.model.is_empty()
            || request.model.len() > 512
            || request.model.chars().any(char::is_control)
            || request.digest.len() != 64
            || !request.digest.bytes().all(|b| b.is_ascii_hexdigit())
            || !(512..=1_048_576).contains(&request.context)
            || (request.resident_bytes == 0 && request.peak_bytes != 0)
            || request.peak_bytes < request.resident_bytes
        {
            return Err("managed_load_request_invalid");
        }
        let mut lease = self.reservations.acquire(self.scope()).await?;
        let mut state = self.state.clone().lock_owned().await;
        // Recheck under the actual job lock; ordering is advisory. Do not
        // dispatch, spawn, calibrate or probe an unprofiled shared-device load.
        if image_resident
            && !state
                .profiles
                .contains_key(&(request.digest.clone(), request.context))
        {
            lease.complete();
            return Err("image_resident_needs_eviction");
        }
        // Startup itself allocates driver resources, so even cancellation here
        // requires supervisor reconciliation before this scope is reused.
        lease.dispatched()?;
        for attempt in 0..2 {
            let attempt_span = Span::new(
                Stage::ManagedPrepare,
                state.worker.as_ref().and_then(Worker::process_id),
                Some(self.config.device.pci_address()),
            );
            if let Err(error) = self.spawn_locked(&mut state, image_resident).await {
                attempt_span.finish(EventOutcome::Failed);
                lease.complete();
                return Err(error);
            }
            let result = self
                .prepare_locked(&mut state, &request, image_resident)
                .await;
            attempt_span.result(&result);
            match result {
                Ok(address) => {
                    return Ok(Job {
                        address,
                        lease,
                        owner: self.clone(),
                        state,
                    });
                }
                Err(error) => {
                    if image_resident {
                        // This device's unloaded baseline still contains the
                        // image. Reap our failed LLM worker, but neither learn
                        // a bad combination nor retry an isolated load here.
                        state.worker.as_mut().unwrap().stop().await?;
                        state.worker = None;
                        self.pid.store(0, Ordering::Release);
                        state.records.clear();
                        lease.complete();
                        return Err("image_resident_needs_eviction");
                    }
                    let previous_residents = state.records.len();
                    let resident_workloads = state
                        .records
                        .values()
                        .map(|record| ResidentWorkload {
                            model_digest: record.workload.model_digest.clone(),
                            context: record.context,
                        })
                        .collect();
                    // Capture evidence while the failed runner still exists.
                    // No unrelated GPU or process is stopped for this check.
                    let before_cleanup = self.memory_sample().await;
                    state.worker.as_mut().unwrap().stop().await?;
                    state.worker = None;
                    self.pid.store(0, Ordering::Release);
                    state.records.clear();
                    let after_cleanup = self.unloaded_samples().await;
                    let retry = self.history.lock().unwrap().record(Failure {
                        model_digest: request.digest.clone(),
                        context: request.context,
                        kind: FailureKind::from_code(error),
                        previous_residents,
                        resident_workloads,
                        before_cleanup,
                        after_cleanup,
                        outcome: Outcome::BaselineUnavailable,
                        isolated_retry: attempt == 0,
                    });
                    if !retry {
                        lease.complete();
                        return Err(error);
                    }
                    // The owned runtime has been reaped; the next attempt
                    // starts empty and rechecks live capacity. User inference
                    // has not been sent, so this does not replay user output.
                }
            }
        }
        unreachable!("the second failed attempt cannot retry")
    }

    pub fn learning(&self) -> History {
        self.history.lock().unwrap().clone()
    }

    async fn memory_sample(&self) -> Option<MemorySample> {
        let gpu = crate::resources::hardware()
            .await
            .ok()?
            .into_iter()
            .find(|g| g.id == self.device_id())?;
        if !gpu.errors.is_empty() {
            return None;
        }
        let memory = gpu.memory?;
        MemorySample::new(memory.total_bytes, memory.free_bytes?)
    }

    async fn unloaded_samples(&self) -> Vec<Option<MemorySample>> {
        let baseline = self.history.lock().unwrap().provisional_unloaded_baseline;
        crate::learning::settle(|| self.memory_sample(), baseline).await
    }

    async fn prepare_locked(
        &self,
        state: &mut State,
        request: &LoadRequest,
        image_resident: bool,
    ) -> Result<SocketAddr> {
        // The state already owns the process: cancellation during discovery or
        // loading cannot lose the handle needed to stop and reap it.
        state.worker.as_mut().unwrap().ready().await?;
        let mut request = request.clone();
        if request.peak_bytes == 0 || image_resident {
            if let Some(&(resident, peak)) = state
                .profiles
                .get(&(request.digest.clone(), request.context))
            {
                Span::event(
                    Stage::ManagedProfile,
                    EventOutcome::Cached,
                    state.worker.as_ref().and_then(Worker::process_id),
                    Some(self.config.device.pci_address()),
                );
                request.resident_bytes = resident;
                request.peak_bytes = peak;
            } else {
                if image_resident {
                    return Err("image_resident_needs_eviction");
                }
                Span::event(
                    Stage::ManagedProfile,
                    EventOutcome::IsolatedProbe,
                    state.worker.as_ref().and_then(Worker::process_id),
                    Some(self.config.device.pci_address()),
                );
                // First use is an isolated load probe, never a file-size guess.
                let snapshot = self.snapshot(state).await?;
                for resident in snapshot.residents {
                    state.worker.as_mut().unwrap().unload(&resident.id).await?;
                    self.wait_absent(state, &resident.id).await?;
                }
                let snapshot = self.snapshot(state).await?;
                let free = snapshot.devices[0]
                    .free_bytes
                    .ok_or("managed_memory_unknown")?;
                request.peak_bytes = free
                    .checked_sub(self.reserve)
                    // Discovery/driver allocations can move between samples.
                    // Do not make an isolated probe require every free byte.
                    .and_then(|n| n.checked_sub(256 * 1024 * 1024))
                    .filter(|n| *n > 256 * 1024 * 1024)
                    .ok_or("managed_capacity_unavailable")?;
                request.resident_bytes = 1;
            }
        } else {
            Span::event(
                Stage::ManagedProfile,
                EventOutcome::Supplied,
                state.worker.as_ref().and_then(Worker::process_id),
                Some(self.config.device.pci_address()),
            );
        }
        // Fingerprints are only in-process here; persistent learned profiles
        // need pinned runtime/driver/artifact fingerprints before reuse.
        let workload = Workload {
            model_digest: request.digest.clone(),
            runtime_fingerprint: self.id.clone(),
            settings_fingerprint: format!("context:{};parallel:1;default-options", request.context),
        };
        let candidate = Candidate {
            worker: self.id.clone(),
            workload: workload.clone(),
            device_control_verified: true,
            memory: vec![Requirement {
                device: self.device_id(),
                resident_bytes: request.resident_bytes,
                peak_bytes: request.peak_bytes,
            }],
        };
        let mut snapshot = self.snapshot(state).await?;
        let free_before = snapshot.devices[0]
            .free_bytes
            .ok_or("managed_memory_unknown")?;
        // Respect the finite backend ceiling independently of VRAM capacity.
        if snapshot.residents.len() >= self.config.max_loaded_models as usize
            && !snapshot.residents.iter().any(|r| r.workload == workload)
        {
            let old = snapshot
                .residents
                .iter()
                .min_by_key(|r| r.last_used)
                .ok_or("managed_inventory_invalid")?
                .id
                .clone();
            state.worker.as_mut().unwrap().unload(&old).await?;
            self.wait_absent(state, &old).await?;
            snapshot = self.snapshot(state).await?;
        }
        let first = placement::plan(
            &snapshot,
            std::slice::from_ref(&candidate),
            Instant::now(),
            Duration::from_secs(3),
        );
        let plan = match first {
            Decision::Ready(plan) => plan,
            Decision::EvictAndRecheck(plan) => {
                for id in &plan.evict {
                    state.worker.as_mut().unwrap().unload(id).await?;
                    self.wait_absent(state, id).await?;
                }
                // Neither an unload acknowledgment nor a missing /api/ps row
                // establishes actual VRAM release. Wait for a ready plan.
                tokio::time::timeout(Duration::from_secs(10), async {
                    loop {
                        let snapshot = self.snapshot(state).await?;
                        if let Decision::Ready(plan) = placement::plan(
                            &snapshot,
                            std::slice::from_ref(&candidate),
                            Instant::now(),
                            Duration::from_secs(3),
                        ) {
                            return Ok::<_, &'static str>(plan);
                        }
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                })
                .await
                .map_err(|_| "managed_memory_release_timeout")??
            }
            Decision::Unavailable(_) => return Err("managed_capacity_unavailable"),
        };
        Span::event(
            Stage::ManagedPlacement,
            if plan.reuse.is_some() {
                EventOutcome::Reuse
            } else {
                EventOutcome::Preload
            },
            state.worker.as_ref().and_then(Worker::process_id),
            Some(self.config.device.pci_address()),
        );
        if plan.reuse.is_none() {
            state
                .worker
                .as_mut()
                .unwrap()
                .load_supervised(&request.model, &request.digest, request.context, self.spill.load(Ordering::Acquire))
                .await?;
        }
        let running = state.worker.as_mut().unwrap().running().await?;
        let loaded = running
            .models
            .iter()
            .find(|m| {
                m.digest.as_deref() == Some(&request.digest)
                    && m.context_length == Some(u64::from(request.context))
            })
            .ok_or("managed_load_identity_mismatch")?;
        let spilled = loaded.residency != crate::resources::ReportedResidency::GpuReported;
        if spilled && !self.spill.load(Ordering::Acquire) {
            return Err("managed_cpu_spill_detected");
        }
        if spilled {
            self.spilled.store(true, Ordering::Release);
        }
        if loaded
            .vram_bytes
            .is_none_or(|bytes| bytes > request.peak_bytes)
        {
            return Err("managed_peak_estimate_exceeded");
        }
        let sample = crate::resources::snapshot(self.config.address).await;
        let free = sample
            .gpus
            .iter()
            .find(|g| g.id == self.device_id())
            .and_then(|g| g.memory.as_ref())
            .and_then(|m| m.free_bytes)
            .ok_or("managed_memory_unknown")?;
        if free < self.reserve {
            return Err("managed_memory_headroom_exhausted");
        }
        state.sequence = state
            .sequence
            .checked_add(1)
            .ok_or("managed_sequence_exhausted")?;
        let sequence = state.sequence;
        state.records.insert(
            loaded.name.clone(),
            Record {
                workload,
                context: request.context,
                last_used: sequence,
                spilled,
            },
        );
        let resident_bytes = loaded.vram_bytes.ok_or("managed_memory_unknown")?;
        // Load-footprint observation, not a measured inference peak. Additional
        // workspace allowance is separate from the device headroom reserve.
        // These observations stay in RAM until versioned profiling is ready.
        let observed = resident_bytes.max(free_before.saturating_sub(free));
        let peak = observed
            .checked_add(768 * 1024 * 1024)
            .ok_or("managed_peak_invalid")?;
        state
            .profiles
            .entry((request.digest.clone(), request.context))
            .and_modify(|p| {
                p.0 = p.0.max(resident_bytes);
                p.1 = p.1.max(peak);
            })
            .or_insert((resident_bytes, peak));
        Ok(self.config.address)
    }

    async fn wait_absent(&self, state: &mut State, name: &str) -> Result<()> {
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let running = state.worker.as_mut().unwrap().running().await?;
                if !running.models.iter().any(|m| m.name == name) {
                    state.records.remove(name);
                    return Ok(());
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        })
        .await
        .map_err(|_| "managed_unload_timeout")?
    }

    async fn snapshot(&self, state: &mut State) -> Result<Snapshot> {
        let sampled_at = Instant::now();
        let running = state.worker.as_mut().unwrap().running().await?;
        let hardware = crate::resources::snapshot(self.config.address).await;
        let gpu = hardware
            .gpus
            .into_iter()
            .find(|g| g.id == self.device_id())
            .ok_or("managed_device_missing")?;
        let memory = gpu.memory.ok_or("managed_memory_unknown")?;
        if !gpu.errors.is_empty() {
            return Err("managed_memory_unknown");
        }
        let mut residents = Vec::new();
        state
            .records
            .retain(|name, _| running.models.iter().any(|m| &m.name == name));
        for model in running.models {
            let record = state
                .records
                .get(&model.name)
                .ok_or("managed_unknown_resident")?;
            if model.digest.as_deref() != Some(&record.workload.model_digest)
                || model.context_length != Some(u64::from(record.context))
                || (model.residency != crate::resources::ReportedResidency::GpuReported && !record.spilled)
            {
                return Err("managed_residency_changed");
            }
            residents.push(Resident {
                id: model.name,
                worker: self.id.clone(),
                workload: record.workload.clone(),
                allocations: [(
                    self.device_id(),
                    model.vram_bytes.ok_or("managed_memory_unknown")?,
                )]
                .into(),
                managed: true,
                placement_verified: true,
                idle: true,
                last_used: record.last_used,
            });
        }
        Ok(Snapshot {
            sampled_at,
            devices: vec![Device {
                id: self.device_id(),
                total_bytes: memory.total_bytes,
                free_bytes: memory.free_bytes,
                reserve_bytes: self.reserve,
            }],
            residents,
            busy_devices: Default::default(),
            busy_workers: Default::default(),
        })
    }

    /// Stops only this owned worker after all jobs release their reservation.
    /// The reservation completes only after the process group is proven empty.
    /// Whether its Ollama process is running (it may hold models on its GPU).
    pub fn running(&self) -> bool {
        self.pid.load(Ordering::Acquire) != 0
    }
    pub async fn stop(&self) -> Result<()> {
        let mut lease = self.reservations.acquire(self.scope()).await?;
        let mut state = self.state.lock().await;
        lease.dispatched()?;
        if let Some(worker) = &mut state.worker {
            worker.stop().await?;
        }
        state.worker = None;
        self.pid.store(0, Ordering::Release);
        state.records.clear();
        lease.complete();
        Ok(())
    }

    pub async fn preference(&self, digest: &str, context: u32) -> u8 {
        let state = self.state.lock().await;
        if state.records.values().any(|r| {
            r.workload.model_digest == digest
                && r.workload.settings_fingerprint
                    == format!("context:{context};parallel:1;default-options")
        }) {
            0
        } else if state.profiles.contains_key(&(digest.to_owned(), context)) {
            1
        } else if state.records.is_empty() {
            2
        } else {
            // An isolated first-use probe would evict this worker's residents.
            // Prefer an empty alternate device before disturbing warm models.
            3
        }
    }

    /// Metadata remains available during a long streamed job. Verify the
    /// listener against the captured owned PID instead of taking the job lock.
    pub async fn running_json(&self) -> Result<serde_json::Value> {
        let pid = self.pid.load(Ordering::Acquire);
        if pid == 0 {
            return Ok(serde_json::json!({"models":[]}));
        }
        crate::systemd::owns_listener(pid, self.config.address)?;
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(2))
            .build()
            .map_err(|_| "worker_client_failed")?;
        let mut response = client
            .get(format!("http://{}/api/ps", self.config.address))
            .send()
            .await
            .map_err(|_| "worker_metadata_unavailable")?;
        if !response.status().is_success() {
            return Err("worker_metadata_unavailable");
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| "worker_metadata_unavailable")?
        {
            if bytes.len() + chunk.len() > 2 * 1024 * 1024 {
                return Err("worker_response_too_large");
            }
            bytes.extend_from_slice(&chunk);
        }
        crate::resources::parse_residency(&bytes)?;
        serde_json::from_slice(&bytes).map_err(|_| "worker_metadata_invalid")
    }
}

pub struct Job {
    address: SocketAddr,
    lease: Reservation,
    owner: Arc<ManagedWorker>,
    // Prevents runtime state changes until upstream execution has ended.
    state: OwnedMutexGuard<State>,
}
impl Job {
    pub fn address(&self) -> SocketAddr {
        self.address
    }
    pub fn complete(self) {
        let Self {
            mut lease, state, ..
        } = self;
        lease.complete();
        drop(state);
    }
    /// A managed request that cannot prove upstream completion stops the owned
    /// worker group before its scope is released. An unproven group keeps the
    /// scope quarantined, so no device is reused while a runner may survive.
    pub async fn abort(self) -> Result<()> {
        let Self {
            address: _,
            mut lease,
            owner,
            mut state,
        } = self;
        let span = Span::new(
            Stage::ManagedAbort,
            state.worker.as_ref().and_then(Worker::process_id),
            Some(owner.config.device.pci_address()),
        );
        let result = async {
            if let Some(worker) = &mut state.worker {
                worker.stop().await?;
            }
            state.worker = None;
            owner.pid.store(0, Ordering::Release);
            state.records.clear();
            lease.complete();
            drop(state);
            Ok(())
        }
        .await;
        span.result(&result);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::DeviceSelection;

    fn config() -> WorkerConfig {
        WorkerConfig {
            executable: "/usr/local/bin/ollama".into(),
            models: "/models".into(),
            home: "/worker-home".into(),
            address: "127.0.0.1:19101".parse().unwrap(),
            device: DeviceSelection::Cuda {
                uuid: "GPU-59ee3c71-80be-a06f-8d84-4a2d172d589c".into(),
                pci_address: "0000:04:00.0".into(),
            },
            max_loaded_models: 8,
            context_length: 4096,
        }
    }

    #[tokio::test]
    async fn resident_image_refuses_first_use_without_spawning_or_learning() {
        let reservations = Reservations::new(4, Duration::from_secs(1));
        let mut config = config();
        // If the protected path attempted to spawn, it would fail with a
        // worker error rather than the eviction signal. No GPU is touched.
        config.executable = "/kuno-test-missing-ollama".into();
        let worker =
            ManagedWorker::new(config, "test-worker".into(), 1, reservations.clone()).unwrap();
        let digest = "a".repeat(64);
        let history_before = serde_json::to_value(worker.learning()).unwrap();
        assert!(!worker.resident_image_eligible(&digest, 4096).await);
        let request = LoadRequest {
            model: "synthetic".into(),
            digest: digest.clone(),
            context: 4096,
            resident_bytes: 0,
            peak_bytes: 0,
        };
        assert!(matches!(
            worker.prepare_with_resident_image(request.clone()).await,
            Err("image_resident_needs_eviction")
        ));
        assert!(worker.state.lock().await.worker.is_none());
        assert_eq!(worker.pid.load(Ordering::Acquire), 0);
        assert_eq!(
            serde_json::to_value(worker.learning()).unwrap(),
            history_before
        );
        assert!(!reservations.recovery_required());
        assert!(reservations.quarantined().is_empty());

        // Image admission stopped the previous LLM process, but its exact
        // same-backend profile remains usable in RAM. Different context/model
        // workloads must still trigger eviction rather than an isolated probe.
        worker
            .state
            .lock()
            .await
            .profiles
            .insert((digest.clone(), 4096), (1024 * 1024, 2 * 1024 * 1024));
        assert!(worker.resident_image_eligible(&digest, 4096).await);
        assert!(!worker.resident_image_eligible(&digest, 8192).await);
        assert!(!worker.resident_image_eligible(&"b".repeat(64), 4096).await);
        let mut request = request;
        request.context = 8192;
        assert!(matches!(
            worker.prepare_with_resident_image(request).await,
            Err("image_resident_needs_eviction")
        ));
        assert!(!reservations.recovery_required());
        assert_eq!(
            serde_json::to_value(worker.learning()).unwrap(),
            history_before
        );
    }

    #[tokio::test]
    async fn resident_image_failed_known_load_reaps_without_calibration_or_retry() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempfile::tempdir().unwrap();
        let executable = directory.path().join("failed-ollama");
        std::fs::write(
            &executable,
            "#!/bin/sh\necho x >> \"$HOME/spawns\"\nexit 1\n",
        )
        .unwrap();
        std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut config = config();
        config.executable = executable;
        config.models = directory.path().into();
        config.home = directory.path().into();
        config.address = port.local_addr().unwrap();
        drop(port);
        let reservations = Reservations::new(4, Duration::from_secs(1));
        let worker =
            ManagedWorker::new(config, "test-worker".into(), 1, reservations.clone()).unwrap();
        let digest = "a".repeat(64);
        worker
            .state
            .lock()
            .await
            .profiles
            .insert((digest.clone(), 4096), (1024 * 1024, 2 * 1024 * 1024));
        worker.history.lock().unwrap().provisional_unloaded_baseline =
            MemorySample::new(32 * 1024 * 1024 * 1024, 31 * 1024 * 1024 * 1024);
        let history_before = serde_json::to_value(worker.learning()).unwrap();
        assert!(matches!(
            worker
                .prepare_with_resident_image(LoadRequest {
                    model: "synthetic".into(),
                    digest: digest.clone(),
                    context: 4096,
                    resident_bytes: 0,
                    peak_bytes: 0,
                })
                .await,
            Err("image_resident_needs_eviction")
        ));
        assert_eq!(
            std::fs::read_to_string(directory.path().join("spawns")).unwrap(),
            "x\n"
        );
        assert!(worker.state.lock().await.worker.is_none());
        assert_eq!(worker.pid.load(Ordering::Acquire), 0);
        assert_eq!(
            serde_json::to_value(worker.learning()).unwrap(),
            history_before
        );
        assert!(worker.resident_image_eligible(&digest, 4096).await);
        assert!(!reservations.recovery_required());
        assert!(reservations.quarantined().is_empty());
    }

    #[tokio::test]
    async fn proven_abort_releases_the_scope_without_content() {
        let reservations = Reservations::new(4, Duration::from_secs(1));
        let worker =
            ManagedWorker::new(config(), "test-worker".into(), 1, reservations.clone()).unwrap();
        let mut lease = reservations.acquire(worker.scope()).await.unwrap();
        lease.dispatched().unwrap();
        let state = worker.state.clone().lock_owned().await;
        let job = Job {
            address: "127.0.0.1:19101".parse().unwrap(),
            lease,
            owner: worker,
            state,
        };
        job.abort().await.unwrap();
        assert!(!reservations.recovery_required());
        assert!(reservations.quarantined().is_empty());
    }
}
