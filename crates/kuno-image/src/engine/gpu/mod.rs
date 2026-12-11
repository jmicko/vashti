//! Vulkan compute for the Rust engine: one device, storage buffers, compute kernels and
//! batched dispatch. Kernels are GLSL in `shaders/`, checked in as SPIR-V next to their
//! source (see `shaders::tests`).
pub mod native;
pub mod shaders;

use std::{
    collections::HashMap,
    ffi::CStr,
    sync::Arc,
};

use ash::vk;

/// Which adapter to open.
pub enum Select {
    /// The first discrete adapter of a PCI vendor (0x8086 Intel, 0x10de NVIDIA).
    Vendor(u32),
    /// The adapter at a PCI address such as `0000:04:00.0`.
    Pci(String),
}
/// One cooperative matrix shape: `[m][k] x [k][n] + [m][n]` with A/B, C and result types.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a: vk::ComponentTypeKHR,
    pub c: vk::ComponentTypeKHR,
    pub result: vk::ComponentTypeKHR,
}
/// `VkPhysicalDeviceCooperativeMatrix2FeaturesNV` (newer than the `ash` in use).
#[repr(C)]
struct Matrix2Features {
    s_type: vk::StructureType,
    p_next: *mut std::ffi::c_void,
    workgroup_scope: vk::Bool32,
    flexible_dimensions: vk::Bool32,
    reductions: vk::Bool32,
    conversions: vk::Bool32,
    per_element_operations: vk::Bool32,
    tensor_addressing: vk::Bool32,
    block_loads: vk::Bool32,
}
const MATRIX2_FEATURES: vk::StructureType = vk::StructureType::from_raw(1_000_593_000);

struct Core {
    _entry: ash::Entry,
    instance: ash::Instance,
    physical: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    descriptors: vk::DescriptorPool,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// Whether kernels can ask for 16-bit subnormals to be kept (float controls), which
    /// every kernel using 16-bit floats then does: the default is the driver's choice, and
    /// Mesa 26.3 changed it to flushing.
    preserve16: bool,
    name: String,
    /// The device's vendor id and the matrix shapes its cooperative matrices support.
    vendor: u32,
    shapes: Vec<Shape>,
    /// The subgroup sizes a kernel may require.
    subgroups: (u32, u32),
    /// Whether `VK_NV_cooperative_matrix2` is enabled with workgroup-scope matrices of
    /// flexible sizes, reductions, conversions and per-element operations.
    matrix2: bool,
    /// Command and descriptor pools and the queue are used by one thread at a time.
    turn: std::sync::Mutex<()>,
    /// Descriptor sets kept for reuse (taken after `turn` when both are held).
    sets: std::sync::Mutex<SetCache>,
    /// A dedicated copy queue (its family, queue and command pool, used by one thread at a
    /// time), on GPUs other than Intel's that have one: copies there run beside compute.
    /// Buffers are then shared by both families (`families`).
    transfer: Option<(u32, vk::Queue, vk::CommandPool, std::sync::Mutex<()>)>,
    /// A second compute queue (`Gpu::open_side`: its family, queue and command pool, used
    /// under `turn`), so streaming copies run beside the main queue's work; the two order
    /// each other with `Timeline`s.
    side: Option<(u32, vk::Queue, vk::CommandPool)>,
    families: Vec<u32>,
    /// Compiled kernels kept for reuse (`seed_pipeline_cache`, `pipeline_cache_data`): code
    /// only. Null until seeded.
    pipeline_cache: std::sync::Mutex<vk::PipelineCache>,
    /// Unsignaled fences for reuse: creating one costs about 250 us on NVIDIA's driver,
    /// far more than the submission it guards.
    fences: std::sync::Mutex<Vec<vk::Fence>>,
    /// Machine-code kernels (`native`), on Kuno's Mesa for Intel. Buffers then have device
    /// addresses.
    native: Option<native::Native>,
}
static NEXT_BUFFER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
/// KUNO_GPU_FRESH_SETS: a new descriptor set for every step of every pass (as before the
/// cache; for comparisons).
static FRESH_SETS: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var_os("KUNO_GPU_FRESH_SETS").is_some());
/// Bindings of the sets `SetCache` keeps (kernels with more get a set per pass).
const KEPT_BINDINGS: usize = 8;
/// What `SetCache` may hold of the descriptor pool (8192 sets, 65536 descriptors), leaving
/// the rest for passes' own sets.
const KEPT_SETS: usize = 4096;
const KEPT_DESCRIPTORS: usize = 1 << 15;
/// A set's key: its binding count and buffers. Every kernel's layout is that many storage
/// buffers, so a set serves any kernel with the same count (identically defined layouts).
type SetKey = (u8, [u64; KEPT_BINDINGS]);
/// Descriptor sets written once and bound by every later pass over the same buffers (most
/// passes repeat each token): allocating and writing sets per pass cost 2-5 ms a token.
/// A set goes when one of its buffers is dropped (no pass can still use it then).
#[derive(Default)]
struct SetCache {
    sets: HashMap<SetKey, vk::DescriptorSet>,
    kept: std::collections::HashSet<vk::DescriptorSet>,
    by_buffer: HashMap<u64, Vec<SetKey>>,
    /// Sets of dropped buffers, freed under `turn`.
    retired: Vec<vk::DescriptorSet>,
    descriptors: usize,
}
impl SetCache {
    fn forget(&mut self, buffer: u64) {
        for key in self.by_buffer.remove(&buffer).unwrap_or_default() {
            let Some(set) = self.sets.remove(&key) else { continue };
            self.kept.remove(&set);
            self.retired.push(set);
            self.descriptors -= usize::from(key.0);
            for other in &key.1[..usize::from(key.0)] {
                if *other != buffer
                    && let Some(list) = self.by_buffer.get_mut(other)
                {
                    list.retain(|k| *k != key);
                }
            }
        }
    }
}
impl Core {
    /// Frees a pass's sets except the kept ones. Called under `turn`.
    ///
    /// # Safety
    /// No pending submission uses the sets.
    unsafe fn release_sets(&self, sets: &[vk::DescriptorSet]) {
        if sets.is_empty() {
            return;
        }
        let own: Vec<vk::DescriptorSet> = match self.sets.lock() {
            Ok(cache) => sets
                .iter()
                .filter(|s| **s != vk::DescriptorSet::null() && !cache.kept.contains(s))
                .copied()
                .collect(),
            Err(_) => return,
        };
        if !own.is_empty() {
            // SAFETY: the caller's contract; the pool is used under `turn`.
            let _ = unsafe { self.device.free_descriptor_sets(self.descriptors, &own) };
        }
    }
    /// An unsignaled fence, from the pool when it has one.
    fn fence(&self) -> ash::prelude::VkResult<vk::Fence> {
        if let Some(fence) = self.fences.lock().ok().and_then(|mut f| f.pop()) {
            return Ok(fence);
        }
        // SAFETY: the device is alive; `recycle` returns the fence to the pool.
        unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
    }
    /// Returns a fence no submission still uses to the pool, unsignaled.
    fn recycle(&self, fence: vk::Fence) {
        // SAFETY: no pending submission uses the fence (the caller waited for it, or its
        // submission failed).
        unsafe {
            if self.device.reset_fences(&[fence]).is_ok()
                && let Ok(mut pool) = self.fences.lock()
            {
                pool.push(fence);
                return;
            }
            self.device.destroy_fence(fence, None);
        }
    }
}
impl Drop for Core {
    fn drop(&mut self) {
        // SAFETY: every object that borrows the device holds an `Arc<Core>`, so nothing
        // created from these handles is still alive.
        unsafe {
            let _ = self.device.device_wait_idle();
            if let Ok(fences) = self.fences.get_mut() {
                for fence in fences.drain(..) {
                    self.device.destroy_fence(fence, None);
                }
            }
            if let Some((_, _, pool, _)) = &self.transfer {
                self.device.destroy_command_pool(*pool, None);
            }
            if let Some((_, _, pool)) = &self.side {
                self.device.destroy_command_pool(*pool, None);
            }
            if let Ok(cache) = self.pipeline_cache.get_mut()
                && *cache != vk::PipelineCache::null()
            {
                self.device.destroy_pipeline_cache(*cache, None);
            }
            self.device.destroy_descriptor_pool(self.descriptors, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
#[derive(Clone)]
pub struct Gpu {
    core: Arc<Core>,
}
pub struct Buffer {
    core: Arc<Core>,
    /// Unique for the process's lifetime (handles can be reused; `SetCache` keys on this).
    id: u64,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    bytes: u64,
    /// The device address, when the device runs machine-code kernels (else 0).
    address: u64,
}
/// A buffer's contents in host memory (`Gpu::staged`): no video memory is held.
/// A copy started by `Gpu::copy_staged_begin`.
pub struct Copying {
    pending: Option<(Arc<Core>, vk::CommandBuffer, vk::Fence)>,
}
impl Copying {
    /// Waits for the copy.
    pub fn wait(mut self) -> Result<(), &'static str> {
        self.finish()
    }
    fn finish(&mut self) -> Result<(), &'static str> {
        let Some((core, commands, fence)) = self.pending.take() else {
            return Ok(());
        };
        let Some((_, _, pool, turn)) = &core.transfer else {
            return Err("gpu_failed");
        };
        // SAFETY: the fence and command buffer were made for this copy; after the wait the
        // device no longer uses them.
        unsafe {
            let waited = core.device.wait_for_fences(&[fence], true, u64::MAX);
            if waited.is_err() {
                let _ = core.device.device_wait_idle();
            }
            if waited.is_ok() {
                core.recycle(fence);
            } else {
                core.device.destroy_fence(fence, None);
            }
            let _turn = turn.lock();
            core.device.free_command_buffers(*pool, &[commands]);
            waited.map_err(|_| "gpu_failed")
        }
    }
}
impl Drop for Copying {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}
/// Driver-overhead measurement, for benchmarks (off unless `Gpu::timing_start`): host time
/// spent preparing, recording and submitting passes, host time blocked waiting for them,
/// and each pass's device start and end.
pub mod timing {
    use ash::vk;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    pub(super) static ON: AtomicBool = AtomicBool::new(false);
    pub(super) static HOST_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static WAIT_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static SETS_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) static PASSES: AtomicU64 = AtomicU64::new(0);
    pub(super) static STEPS: AtomicU64 = AtomicU64::new(0);
    pub(super) const SLOTS: u32 = 1 << 15;
    pub(super) struct Stamps {
        pub device: vk::Device,
        pub pool: vk::QueryPool,
        pub next: u32,
        pub period: f64,
        pub spans: Vec<(u64, u64)>,
    }
    pub(super) static STAMPS: Mutex<Option<Stamps>> = Mutex::new(None);

    /// What was measured since the last `take`.
    #[derive(Debug, Default)]
    pub struct Report {
        pub passes: u64,
        pub steps: u64,
        pub host_ns: u64,
        /// Of `host_ns`: allocating and writing descriptor sets.
        pub sets_ns: u64,
        pub wait_ns: u64,
        /// Device time each pass ran (start, end), in ns of the device clock.
        pub spans: Vec<(f64, f64)>,
    }
    impl Report {
        /// Nanoseconds the device was running at least one pass.
        pub fn busy_ns(&self) -> f64 {
            let mut spans = self.spans.clone();
            spans.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (mut busy, mut end) = (0.0, f64::MIN);
            for (s, e) in spans {
                if s >= end {
                    busy += e - s;
                    end = e;
                } else if e > end {
                    busy += e - end;
                    end = e;
                }
            }
            busy
        }
    }
    pub(super) fn on() -> bool {
        ON.load(Ordering::Relaxed)
    }
    pub(super) fn add(counter: &AtomicU64, since: std::time::Instant) {
        counter.fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    /// The counters and spans so far, resetting them.
    pub fn take() -> Report {
        let spans = STAMPS
            .lock()
            .ok()
            .and_then(|mut s| s.as_mut().map(|s| (std::mem::take(&mut s.spans), s.period)))
            .map(|(spans, period)| {
                spans
                    .into_iter()
                    .map(|(a, b)| (a as f64 * period, b as f64 * period))
                    .collect()
            })
            .unwrap_or_default();
        Report {
            passes: PASSES.swap(0, Ordering::Relaxed),
            steps: STEPS.swap(0, Ordering::Relaxed),
            host_ns: HOST_NS.swap(0, Ordering::Relaxed),
            wait_ns: WAIT_NS.swap(0, Ordering::Relaxed),
            sets_ns: SETS_NS.swap(0, Ordering::Relaxed),
            spans,
        }
    }
}
/// Starts a pass's device timing: two queries, reset and the first written. None when not
/// timing this device.
///
/// # Safety
/// `commands` is being recorded on `device`.
unsafe fn stamp_begin(device: &ash::Device, commands: vk::CommandBuffer, steps: usize) -> Option<u32> {
    if !timing::on() {
        return None;
    }
    timing::PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    timing::STEPS.fetch_add(steps as u64, std::sync::atomic::Ordering::Relaxed);
    let mut stamps = timing::STAMPS.lock().ok()?;
    let s = stamps.as_mut().filter(|s| s.device == device.handle())?;
    let slot = s.next;
    s.next = (s.next + 2) % timing::SLOTS;
    // SAFETY: the caller's contract; the pool belongs to this device.
    unsafe {
        device.cmd_reset_query_pool(commands, s.pool, slot, 2);
        device.cmd_write_timestamp(commands, vk::PipelineStageFlags::TOP_OF_PIPE, s.pool, slot);
    }
    Some(slot)
}
/// # Safety
/// As `stamp_begin`, with its slot.
unsafe fn stamp_end(device: &ash::Device, commands: vk::CommandBuffer, slot: Option<u32>) {
    let Some(slot) = slot else { return };
    let Ok(stamps) = timing::STAMPS.lock() else { return };
    if let Some(s) = stamps.as_ref() {
        // SAFETY: the caller's contract.
        unsafe {
            device.cmd_write_timestamp(commands, vk::PipelineStageFlags::BOTTOM_OF_PIPE, s.pool, slot + 1)
        };
    }
}
/// Reads a finished pass's two timestamps into the spans.
fn stamp_read(device: &ash::Device, slot: Option<u32>) {
    let Some(slot) = slot else { return };
    let Ok(mut stamps) = timing::STAMPS.lock() else { return };
    let Some(s) = stamps.as_mut() else { return };
    let mut ticks = [0u64; 2];
    // SAFETY: the pass has completed, so both queries are written.
    let read = unsafe {
        device.get_query_pool_results(s.pool, slot, &mut ticks, vk::QueryResultFlags::TYPE_64)
    };
    if read.is_ok() {
        s.spans.push((ticks[0], ticks[1]));
    }
}
/// A pass started by `Gpu::pass_begin`, which the device may still be running.
pub struct Passing {
    pending: Option<(
        Arc<Core>,
        vk::CommandBuffer,
        vk::Fence,
        Vec<vk::DescriptorSet>,
    )>,
    /// The command pool its buffer came from (the side queue's, or the main one).
    pool: Option<vk::CommandPool>,
    /// Its timing queries, when measuring (`timing`).
    stamp: Option<u32>,
}
/// A timeline semaphore (`Gpu::timeline`): passes wait for and signal its values.
pub struct Timeline {
    core: Arc<Core>,
    semaphore: vk::Semaphore,
}
impl Timeline {
    /// Sets it to `value` from the host (passes waiting for it start).
    pub fn signal(&self, value: u64) -> Result<(), &'static str> {
        // SAFETY: the semaphore is alive; signalling a timeline from the host is allowed.
        unsafe {
            check(
                self.core.device.signal_semaphore(
                    &vk::SemaphoreSignalInfo::default()
                        .semaphore(self.semaphore)
                        .value(value),
                ),
                "gpu_failed",
            )
        }
    }
    /// Its current value.
    pub fn value(&self) -> Result<u64, &'static str> {
        // SAFETY: the semaphore is alive.
        unsafe {
            check(
                self.core.device.get_semaphore_counter_value(self.semaphore),
                "gpu_failed",
            )
        }
    }
}
impl Drop for Timeline {
    fn drop(&mut self) {
        // SAFETY: the owner drops it only after the passes using it completed (every
        // `Passing` waits on drop); the device waits idle first in any case.
        unsafe {
            let _ = self.core.device.device_wait_idle();
            self.core.device.destroy_semaphore(self.semaphore, None);
        }
    }
}
impl Passing {
    /// Waits for the pass.
    pub fn wait(mut self) -> Result<(), &'static str> {
        self.finish()
    }
    fn finish(&mut self) -> Result<(), &'static str> {
        let Some((core, commands, fence, sets)) = self.pending.take() else {
            return Ok(());
        };
        // SAFETY: the fence, command buffer and sets were made for this pass; after the
        // wait the device no longer uses them. The pools are used under `turn`.
        unsafe {
            let since = std::time::Instant::now();
            let waited = core.device.wait_for_fences(&[fence], true, u64::MAX);
            if timing::on() {
                timing::add(&timing::WAIT_NS, since);
            }
            if waited.is_err() {
                let _ = core.device.device_wait_idle();
            }
            if waited.is_ok() {
                stamp_read(&core.device, self.stamp.take());
                core.recycle(fence);
            } else {
                core.device.destroy_fence(fence, None);
            }
            let _turn = core.turn.lock();
            core.device
                .free_command_buffers(self.pool.unwrap_or(core.pool), &[commands]);
            core.release_sets(&sets);
            waited.map_err(|_| "gpu_failed")
        }
    }
}
impl Drop for Passing {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

pub struct Staged {
    stage: Option<Buffer>,
}
impl Staged {
    pub fn bytes(&self) -> u64 {
        self.stage.as_ref().map_or(0, |stage| stage.bytes)
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        // Its kept descriptor sets are never bound again (freed by the next pass, under `turn`).
        if let Ok(mut cache) = self.core.sets.lock() {
            cache.forget(self.id);
        }
        // SAFETY: the buffer is unused once its last user dropped; passes wait before return.
        unsafe {
            self.core.device.destroy_buffer(self.buffer, None);
            self.core.device.free_memory(self.memory, None);
        }
    }
}
/// Host-visible memory kept mapped for reading results back and sending inputs.
/// A mapped host-visible storage buffer (`Gpu::mapped`).
pub struct Mapped {
    buffer: Buffer,
    at: *mut u8,
}
impl Mapped {
    /// The buffer, for binding in a pass.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }
    /// The mapping's bytes, for host code that reads it directly.
    ///
    /// # Safety
    ///
    /// No pass that writes the buffer may run while the slice is in use.
    pub unsafe fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping covers the buffer and lives as long as it; the caller excludes
        // concurrent device writes.
        unsafe { std::slice::from_raw_parts(self.at, self.buffer.bytes as usize) }
    }
    /// The mapping's bytes, for host code that fills it directly.
    ///
    /// # Safety
    ///
    /// No pass may use the buffer while the slice is in use, and no other slice of it may be
    /// alive.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn bytes_mut(&self) -> &mut [u8] {
        // SAFETY: as above, and the caller guarantees exclusive use.
        unsafe { std::slice::from_raw_parts_mut(self.at, self.buffer.bytes as usize) }
    }
}
// SAFETY: the pointer is the buffer's own mapping, valid until it is dropped, and only
// touched through `Gpu::write_mapped`/`read_mapped`, which hold the device turn.
unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}
pub struct Readback {
    stage: Buffer,
    at: *mut u8,
}
// SAFETY: the pointer is the buffer's own mapping, valid until the buffer is dropped, and
// only used through `Gpu::read_floats`, `floats_with` and `write_floats`, which hold the
// device turn while the device copies into or out of it.
unsafe impl Send for Readback {}
unsafe impl Sync for Readback {}
impl Buffer {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}
pub struct Kernel {
    core: Arc<Core>,
    /// A machine-code kernel (`Gpu::native`), bound instead of `pipeline`; its arguments are
    /// its buffers' addresses.
    shader: vk::ShaderEXT,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    bindings: usize,
    constants: usize,
}
impl Drop for Kernel {
    fn drop(&mut self) {
        // SAFETY: as for `Buffer`.
        unsafe {
            let d = &self.core.device;
            if let Some(native) = &self.core.native
                && self.shader != vk::ShaderEXT::null()
            {
                native.loader.destroy_shader(self.shader, None);
            }
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_shader_module(self.module, None);
        }
    }
}
fn check<T>(result: Result<T, vk::Result>, code: &'static str) -> Result<T, &'static str> {
    result.map_err(|_| code)
}
impl Gpu {
    pub fn open(select: Select) -> Result<Self, &'static str> {
        Self::open_with(select, false, false)
    }
    /// `open`, with the device's dedicated copy queue on Intel too (elsewhere `open` takes
    /// it already): `copy_regions_begin` then copies beside compute on the copy engine.
    pub fn open_copy(select: Select) -> Result<Self, &'static str> {
        Self::open_with(select, false, true)
    }
    /// Kernels made from now on use a pipeline cache seeded with `data` (an earlier
    /// `pipeline_cache_data`, or empty): compiled code the driver reuses when it matches this
    /// device and driver, else ignores.
    pub fn seed_pipeline_cache(&self, data: &[u8]) -> Result<(), &'static str> {
        let core = &self.core;
        let mut slot = core.pipeline_cache.lock().map_err(|_| "gpu_failed")?;
        // SAFETY: the cache is made here and replaces the old one only after no kernel is being
        // made with it (the lock is held); the driver validates the data's header.
        unsafe {
            let made = core
                .device
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(data), None)
                .or_else(|_| core.device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None))
                .map_err(|_| "gpu_failed")?;
            if *slot != vk::PipelineCache::null() {
                core.device.destroy_pipeline_cache(*slot, None);
            }
            *slot = made;
        }
        Ok(())
    }
    /// The pipeline cache's contents (compiled kernels), for a later `seed_pipeline_cache`.
    pub fn pipeline_cache_data(&self) -> Result<Vec<u8>, &'static str> {
        let core = &self.core;
        let slot = core.pipeline_cache.lock().map_err(|_| "gpu_failed")?;
        if *slot == vk::PipelineCache::null() {
            return Ok(Vec::new());
        }
        // SAFETY: the cache is alive while the lock is held.
        unsafe { core.device.get_pipeline_cache_data(*slot).map_err(|_| "gpu_failed") }
    }
    /// Whether copies run on a dedicated copy queue (beside compute).
    pub fn has_copy_queue(&self) -> bool {
        self.core.transfer.is_some()
    }
    /// `open`, with a second compute queue when the device has one in another family
    /// (`pass_sync`); the device's buffers are then shared by both families.
    pub fn open_side(select: Select) -> Result<Self, &'static str> {
        Self::open_with(select, true, false)
    }
    fn open_with(select: Select, want_side: bool, want_copy: bool) -> Result<Self, &'static str> {
        // SAFETY: plain Vulkan setup; every handle is destroyed in `Core::drop`, and the
        // feature structures outlive the calls that read them.
        unsafe {
            let entry = ash::Entry::load().map_err(|_| "gpu_unavailable")?;
            let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
            let instance = check(
                entry.create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app),
                    None,
                ),
                "gpu_unavailable",
            )?;
            let physical = check(instance.enumerate_physical_devices(), "gpu_unavailable")?
                .into_iter()
                .find(|device| match &select {
                    Select::Vendor(vendor) => {
                        let p = instance.get_physical_device_properties(*device);
                        p.vendor_id == *vendor
                            && p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
                    }
                    Select::Pci(address) => {
                        let mut bus = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
                        let mut properties =
                            vk::PhysicalDeviceProperties2::default().push_next(&mut bus);
                        instance.get_physical_device_properties2(*device, &mut properties);
                        // Software adapters leave the structure zeroed; they are never wanted.
                        properties.properties.device_type != vk::PhysicalDeviceType::CPU
                            && format!(
                                "{:04x}:{:02x}:{:02x}.{:x}",
                                bus.pci_domain, bus.pci_bus, bus.pci_device, bus.pci_function
                            ) == address.to_ascii_lowercase()
                    }
                });
            let Some(physical) = physical else {
                instance.destroy_instance(None);
                return Err("gpu_unavailable");
            };
            let properties = instance.get_physical_device_properties(physical);
            let name = CStr::from_bytes_until_nul(std::slice::from_raw_parts(
                properties.device_name.as_ptr().cast::<u8>(),
                properties.device_name.len(),
            ))
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
            let family = instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .ok_or("gpu_unavailable")? as u32;
            let copy_family = (want_copy || properties.vendor_id != 0x8086)
                .then(|| {
                    instance
                        .get_physical_device_queue_family_properties(physical)
                        .iter()
                        .position(|q| {
                            q.queue_flags.contains(vk::QueueFlags::TRANSFER)
                                && !q
                                    .queue_flags
                                    .intersects(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS)
                        })
                        .map(|f| f as u32)
                })
                .flatten();
            let side_family = want_side
                .then(|| {
                    instance
                        .get_physical_device_queue_family_properties(physical)
                        .iter()
                        .enumerate()
                        .position(|(i, q)| {
                            i as u32 != family
                                && Some(i as u32) != copy_family
                                && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                        })
                        .map(|f| f as u32)
                })
                .flatten();
            let mut queues = vec![
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family)
                    .queue_priorities(&[1.0]),
            ];
            if let Some(side) = side_family {
                queues.push(
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(side)
                        .queue_priorities(&[1.0]),
                );
            }
            if let Some(copy) = copy_family {
                queues.push(
                    vk::DeviceQueueCreateInfo::default()
                        .queue_family_index(copy)
                        .queue_priorities(&[1.0]),
                );
            }
            let available = instance
                .enumerate_device_extension_properties(physical)
                .unwrap_or_default();
            let has = |name: &CStr| {
                available
                    .iter()
                    .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
            };
            let mut extensions = vec![c"VK_KHR_cooperative_matrix".as_ptr()];
            // Machine-code kernels: Kuno's Mesa (with the large-register patch) on Intel.
            let native_ok = properties.vendor_id == 0x8086
                && has(c"VK_EXT_shader_object")
                && std::env::var_os("KUNO_NO_NATIVE").is_none()
                && {
                    let mut driver = vk::PhysicalDeviceDriverProperties::default();
                    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
                    instance.get_physical_device_properties2(physical, &mut p2);
                    driver
                        .driver_info_as_c_str()
                        .is_ok_and(|i| i.to_string_lossy().contains(native::LARGE_GRF))
                };
            if native_ok {
                extensions.push(c"VK_EXT_shader_object".as_ptr());
            }
            // Reductions, conversions and per-element operations on cooperative matrices
            // (NVIDIA), for attention that keeps its scores in registers.
            let mut matrix2 = Matrix2Features {
                s_type: MATRIX2_FEATURES,
                p_next: std::ptr::null_mut(),
                workgroup_scope: 0,
                flexible_dimensions: 0,
                reductions: 0,
                conversions: 0,
                per_element_operations: 0,
                tensor_addressing: 0,
                block_loads: 0,
            };
            let matrix2_ok = has(c"VK_NV_cooperative_matrix2") && {
                let mut query = vk::PhysicalDeviceFeatures2 {
                    p_next: (&mut matrix2 as *mut Matrix2Features).cast(),
                    ..Default::default()
                };
                instance.get_physical_device_features2(physical, &mut query);
                matrix2.workgroup_scope != 0
                    && matrix2.flexible_dimensions != 0
                    && matrix2.reductions != 0
                    && matrix2.conversions != 0
                    && matrix2.per_element_operations != 0
            };
            // Everything the device has is enabled.
            matrix2.p_next = std::ptr::null_mut();
            if std::env::var_os("KUNO_GPU_DEBUG").is_some() {
                eprintln!(
                    "matrix2: workgroup {} flexible {} reductions {} conversions {} per-element {} tensor {} block {}",
                    matrix2.workgroup_scope,
                    matrix2.flexible_dimensions,
                    matrix2.reductions,
                    matrix2.conversions,
                    matrix2.per_element_operations,
                    matrix2.tensor_addressing,
                    matrix2.block_loads
                );
            }
            if matrix2_ok {
                extensions.push(c"VK_NV_cooperative_matrix2".as_ptr());
            }
            let mut v11 = vk::PhysicalDeviceVulkan11Features::default()
                .storage_buffer16_bit_access(true)
                .uniform_and_storage_buffer16_bit_access(true);
            let mut v12 = vk::PhysicalDeviceVulkan12Features::default()
                .shader_float16(true)
                .shader_int8(true)
                .timeline_semaphore(true)
                .vulkan_memory_model(true)
                .buffer_device_address(native_ok);
            let mut shader_object =
                vk::PhysicalDeviceShaderObjectFeaturesEXT::default().shader_object(true);
            let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
                .subgroup_size_control(true)
                .compute_full_subgroups(true);
            let mut matrix =
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            if matrix2_ok {
                // `push_next` below appends the chain that starts at `matrix`.
                matrix.p_next = (&mut matrix2 as *mut Matrix2Features).cast();
            }
            let preserve16 = {
                let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p12);
                instance.get_physical_device_properties2(physical, &mut p2);
                p12.shader_denorm_preserve_float16 == vk::TRUE
            };
            let features = vk::PhysicalDeviceFeatures::default().shader_float64(true);
            let mut info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&extensions)
                .enabled_features(&features)
                .push_next(&mut v11)
                .push_next(&mut v12)
                .push_next(&mut v13)
                .push_next(&mut matrix);
            if native_ok {
                info = info.push_next(&mut shader_object);
            }
            let created = instance.create_device(physical, &info, None);
            let device = match created {
                Ok(device) => device,
                Err(_) => {
                    instance.destroy_instance(None);
                    return Err("gpu_unsupported");
                }
            };
            let queue = device.get_device_queue(family, 0);
            let transfer = match copy_family {
                Some(copy) => Some((
                    copy,
                    device.get_device_queue(copy, 0),
                    device
                        .create_command_pool(
                            &vk::CommandPoolCreateInfo::default()
                                .queue_family_index(copy)
                                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                            None,
                        )
                        .map_err(|_| "gpu_unavailable")?,
                    std::sync::Mutex::new(()),
                )),
                None => None,
            };
            let mut families = match copy_family {
                Some(copy) => vec![family, copy],
                None => vec![family],
            };
            let side = match side_family {
                Some(f) => {
                    families.push(f);
                    Some((
                        f,
                        device.get_device_queue(f, 0),
                        device
                            .create_command_pool(
                                &vk::CommandPoolCreateInfo::default()
                                    .queue_family_index(f)
                                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                                None,
                            )
                            .map_err(|_| "gpu_unavailable")?,
                    ))
                }
                None => None,
            };
            let pool = device
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(|_| "gpu_unavailable")?;
            let sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1 << 16)];
            let descriptors = device
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1 << 13)
                        .pool_sizes(&sizes)
                        .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET),
                    None,
                )
                .map_err(|_| "gpu_unavailable")?;
            let memory = instance.get_physical_device_memory_properties(physical);
            let mut v13p = vk::PhysicalDeviceVulkan13Properties::default();
            let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut v13p);
            instance.get_physical_device_properties2(physical, &mut all);
            let subgroups = (v13p.min_subgroup_size, v13p.max_subgroup_size);
            let shapes = ash::khr::cooperative_matrix::Instance::new(&entry, &instance)
                .get_physical_device_cooperative_matrix_properties(physical)
                .unwrap_or_default()
                .into_iter()
                .filter(|p| p.scope == vk::ScopeKHR::SUBGROUP)
                .map(|p| Shape {
                    m: p.m_size,
                    n: p.n_size,
                    k: p.k_size,
                    a: p.a_type,
                    c: p.c_type,
                    result: p.result_type,
                })
                .collect();
            let native = if native_ok {
                let made = native::Native::new(&instance, &device);
                if std::env::var_os("KUNO_GPU_DEBUG").is_some() {
                    eprintln!("native kernels: {:?}", made.as_ref().err());
                }
                made.ok()
            } else {
                None
            };
            Ok(Self {
                core: Arc::new(Core {
                    _entry: entry,
                    instance,
                    physical,
                    device,
                    queue,
                    pool,
                    descriptors,
                    memory,
                    preserve16,
                    name,
                    vendor: properties.vendor_id,
                    shapes,
                    subgroups,
                    matrix2: matrix2_ok,
                    transfer,
                    side,
                    families,
                    turn: std::sync::Mutex::new(()),
                    sets: std::sync::Mutex::new(SetCache::default()),
                    fences: std::sync::Mutex::new(Vec::new()),
                    pipeline_cache: std::sync::Mutex::new(vk::PipelineCache::null()),
                    native,
                }),
            })
        }
    }
    fn allocate(
        &self,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        wanted: vk::MemoryPropertyFlags,
    ) -> Result<Buffer, &'static str> {
        let core = &self.core;
        // SAFETY: the buffer and its memory are owned by the returned `Buffer`.
        unsafe {
            let usage = if core.native.is_some() {
                usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            } else {
                usage
            };
            let mut info = vk::BufferCreateInfo::default()
                .size(bytes.max(4))
                .usage(usage);
            if core.families.len() > 1 {
                info = info
                    .sharing_mode(vk::SharingMode::CONCURRENT)
                    .queue_family_indices(&core.families);
            }
            let buffer = check(core.device.create_buffer(&info, None), "gpu_memory")?;
            let need = core.device.get_buffer_memory_requirements(buffer);
            let pick = |flags: vk::MemoryPropertyFlags| {
                (0..core.memory.memory_type_count).find(|i| {
                    need.memory_type_bits & (1 << i) != 0
                        && core.memory.memory_types[*i as usize]
                            .property_flags
                            .contains(flags)
                })
            };
            let index = pick(wanted);
            let memory = index.and_then(|index| {
                let mut info = vk::MemoryAllocateInfo::default()
                    .allocation_size(need.size)
                    .memory_type_index(index);
                let mut addressed = vk::MemoryAllocateFlagsInfo::default()
                    .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
                if core.native.is_some() {
                    info = info.push_next(&mut addressed);
                }
                core.device.allocate_memory(&info, None).ok()
            });
            let Some(memory) = memory else {
                core.device.destroy_buffer(buffer, None);
                return Err("gpu_memory");
            };
            let out = Buffer {
                core: core.clone(),
                id: NEXT_BUFFER.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                buffer,
                memory,
                bytes,
                address: 0,
            };
            let mut out = out;
            check(
                core.device.bind_buffer_memory(buffer, memory, 0),
                "gpu_memory",
            )?;
            if core.native.is_some() {
                out.address = core
                    .device
                    .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
            }
            Ok(out)
        }
    }
    /// Copies `bytes` bytes from byte `from_offset` of `from` to byte `offset` of `to`.
    pub fn copy(
        &self,
        from: &Buffer,
        from_offset: u64,
        bytes: u64,
        to: &Buffer,
        offset: u64,
    ) -> Result<(), &'static str> {
        if from_offset + bytes > from.bytes || offset + bytes > to.bytes {
            return Err("gpu_range");
        }
        let region = [vk::BufferCopy::default()
            .src_offset(from_offset)
            .dst_offset(offset)
            .size(bytes)];
        self.run(|device, commands| unsafe {
            // SAFETY: the ranges were checked against both buffers above.
            device.cmd_copy_buffer(commands, from.buffer, to.buffer, &region);
        })
    }
    /// Every byte of `buffers` set to zero (on the compute queue, waited for).
    pub fn zero(&self, buffers: &[&Buffer]) -> Result<(), &'static str> {
        self.run(|device, commands| unsafe {
            for b in buffers {
                // SAFETY: the fill covers each whole buffer, which outlives the wait.
                device.cmd_fill_buffer(commands, b.buffer, 0, vk::WHOLE_SIZE, 0);
            }
        })
    }
    /// `copy_regions_begin`'s copies (from, to, regions of source offset, destination offset,
    /// bytes) on the compute queue, waited for. Data later passes read must come this way:
    /// waiting for a copy-engine copy's fence does not make its writes visible to them
    /// (the compute side may keep stale cached lines of the destination).
    pub fn copy_regions(&self, copies: &[(&Buffer, &Buffer, &[(u64, u64, u64)])]) -> Result<(), &'static str> {
        for (from, to, regions) in copies {
            if regions.iter().any(|&(a, b, n)| a + n > from.bytes || b + n > to.bytes) {
                return Err("gpu_range");
            }
        }
        self.run(|device, commands| unsafe {
            for (from, to, regions) in copies {
                if regions.is_empty() {
                    continue;
                }
                let r: Vec<vk::BufferCopy> = regions.iter().map(|&(a, b, n)| vk::BufferCopy::default().src_offset(a).dst_offset(b).size(n)).collect();
                // SAFETY: every range was checked against both buffers above.
                device.cmd_copy_buffer(commands, from.buffer, to.buffer, &r);
            }
        })
    }
    /// Starts copying host contents made by `staged` to byte `offset` of `to` on the copy
    /// queue, beside whatever compute runs; `Copying::wait` (or dropping it) waits for it.
    /// Without a copy queue the copy is done before this returns.
    pub fn copy_staged_begin(
        &self,
        from: &Staged,
        to: &Buffer,
        offset: u64,
    ) -> Result<Copying, &'static str> {
        match &from.stage {
            Some(stage) => self.copy_begin(stage, to, offset),
            None => Ok(Copying { pending: None }),
        }
    }
    /// `copy_staged_begin` for a whole buffer (host memory made by `host_buffer`, say).
    pub fn copy_begin(
        &self,
        stage: &Buffer,
        to: &Buffer,
        offset: u64,
    ) -> Result<Copying, &'static str> {
        let core = &self.core;
        let Some((_, queue, pool, turn)) = &core.transfer else {
            self.copy(stage, 0, stage.bytes, to, offset)?;
            return Ok(Copying { pending: None });
        };
        if offset + stage.bytes > to.bytes {
            return Err("gpu_range");
        }
        let _turn = turn.lock().map_err(|_| "gpu_failed")?;
        // SAFETY: the command buffer and fence live in the returned `Copying`, which waits
        // for the device before freeing them; the caller keeps both buffers alive until then.
        unsafe {
            let commands = check(
                core.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(*pool)
                        .command_buffer_count(1),
                ),
                "gpu_failed",
            )?[0];
            let started = (|| {
                core.device.begin_command_buffer(
                    commands,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                core.device.cmd_copy_buffer(
                    commands,
                    stage.buffer,
                    to.buffer,
                    &[vk::BufferCopy::default()
                        .dst_offset(offset)
                        .size(stage.bytes)],
                );
                core.device.end_command_buffer(commands)?;
                let fence = core.fence()?;
                if let Err(e) = core.device.queue_submit(
                    *queue,
                    &[vk::SubmitInfo::default().command_buffers(&[commands])],
                    fence,
                ) {
                    core.recycle(fence);
                    return Err(e);
                }
                Ok(fence)
            })();
            match started {
                Ok(fence) => Ok(Copying {
                    pending: Some((core.clone(), commands, fence)),
                }),
                Err(_) => {
                    core.device.free_command_buffers(*pool, &[commands]);
                    Err("gpu_failed")
                }
            }
        }
    }
    /// Starts copies on the copy queue (beside compute): per entry, regions (from offset, to
    /// offset, bytes) of one buffer into another, after `waits` and signalling `signals`
    /// (timelines shared with compute passes). Without a copy queue: `gpu_unsupported`.
    ///
    /// # Safety
    /// The buffers stay alive and unused by anything unordered with this copy until it is
    /// waited for; the waits are signalled eventually.
    pub unsafe fn copy_regions_begin(
        &self,
        copies: &[(&Buffer, &Buffer, &[(u64, u64, u64)])],
        waits: &[(&Timeline, u64)],
        signals: &[(&Timeline, u64)],
    ) -> Result<Copying, &'static str> {
        let core = &self.core;
        let Some((_, queue, pool, turn)) = &core.transfer else {
            return Err("gpu_unsupported");
        };
        for (from, to, regions) in copies {
            if regions.iter().any(|&(a, b, n)| a + n > from.bytes || b + n > to.bytes) {
                return Err("gpu_range");
            }
        }
        let wait_sems: Vec<vk::Semaphore> = waits.iter().map(|w| w.0.semaphore).collect();
        let wait_values: Vec<u64> = waits.iter().map(|w| w.1).collect();
        let wait_stages = vec![vk::PipelineStageFlags::TRANSFER; waits.len()];
        let signal_sems: Vec<vk::Semaphore> = signals.iter().map(|w| w.0.semaphore).collect();
        let signal_values: Vec<u64> = signals.iter().map(|w| w.1).collect();
        let _turn = turn.lock().map_err(|_| "gpu_failed")?;
        // SAFETY: as `copy_begin`; the ranges were checked above, the caller keeps the
        // buffers and semaphores alive.
        unsafe {
            let commands = check(
                core.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(*pool)
                        .command_buffer_count(1),
                ),
                "gpu_failed",
            )?[0];
            let started = (|| {
                core.device.begin_command_buffer(
                    commands,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                for (from, to, regions) in copies {
                    if regions.is_empty() {
                        continue;
                    }
                    let r: Vec<vk::BufferCopy> = regions
                        .iter()
                        .map(|&(a, b, n)| vk::BufferCopy::default().src_offset(a).dst_offset(b).size(n))
                        .collect();
                    core.device.cmd_copy_buffer(commands, from.buffer, to.buffer, &r);
                }
                core.device.end_command_buffer(commands)?;
                let fence = core.fence()?;
                let one = [commands];
                let mut values = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&wait_values)
                    .signal_semaphore_values(&signal_values);
                let info = vk::SubmitInfo::default()
                    .command_buffers(&one)
                    .wait_semaphores(&wait_sems)
                    .wait_dst_stage_mask(&wait_stages)
                    .signal_semaphores(&signal_sems)
                    .push_next(&mut values);
                if let Err(e) = core.device.queue_submit(*queue, &[info], fence) {
                    core.recycle(fence);
                    return Err(e);
                }
                Ok(fence)
            })();
            match started {
                Ok(fence) => Ok(Copying {
                    pending: Some((core.clone(), commands, fence)),
                }),
                Err(_) => {
                    core.device.free_command_buffers(*pool, &[commands]);
                    Err("gpu_failed")
                }
            }
        }
    }
    /// A zero-filled storage buffer in device memory.
    pub fn buffer(&self, bytes: u64) -> Result<Buffer, &'static str> {
        let buffer = self.allocate(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        self.run(|device, commands| unsafe {
            // SAFETY: the fill covers the whole buffer just created.
            device.cmd_fill_buffer(commands, buffer.buffer, 0, vk::WHOLE_SIZE, 0);
        })?;
        Ok(buffer)
    }
    /// A storage buffer whose contents `fill` writes straight into mapped staging memory
    /// (zeroed first is not guaranteed: `fill` must write every byte).
    pub fn filled(
        &self,
        bytes: u64,
        fill: impl FnOnce(&mut [u8]) -> Result<(), &'static str>,
    ) -> Result<Buffer, &'static str> {
        self.place(&self.staged(bytes, fill)?)
    }
    /// Contents written by `fill` into host memory that stays allocated, for `place`.
    pub fn staged(
        &self,
        bytes: u64,
        fill: impl FnOnce(&mut [u8]) -> Result<(), &'static str>,
    ) -> Result<Staged, &'static str> {
        if bytes == 0 {
            return Ok(Staged { stage: None });
        }
        let stage = self.staging(bytes)?;
        // SAFETY: the mapping covers `bytes` bytes and is unmapped before any copy.
        unsafe {
            let device = &self.core.device;
            let at = check(
                device.map_memory(stage.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()),
                "gpu_memory",
            )?;
            let filled = fill(std::slice::from_raw_parts_mut(
                at.cast::<u8>(),
                bytes as usize,
            ));
            device.unmap_memory(stage.memory);
            filled?;
        }
        Ok(Staged { stage: Some(stage) })
    }
    /// A storage buffer on the device holding a copy of `staged`.
    pub fn place(&self, staged: &Staged) -> Result<Buffer, &'static str> {
        let bytes = staged.bytes();
        let buffer = self.allocate(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )?;
        let Some(stage) = &staged.stage else {
            return Ok(buffer);
        };
        self.verified_copy(stage, bytes, &buffer, 0)?;
        Ok(buffer)
    }
    /// Whether uploads (`place`, `upload`; not `copy_staged`) are read back and compared (`KUNO_GPU_VERIFY_UPLOADS` = 1 or 0; by
    /// default on NVIDIA's GPUs: on the RTX 3060 test host, driver 595.99, staged copies
    /// sometimes arrived with whole 64 KiB pages wrong, with no error reported, and every
    /// result from those weights was off).
    pub fn verifies_uploads(&self) -> bool {
        match std::env::var("KUNO_GPU_VERIFY_UPLOADS").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => self.core.vendor == 0x10de,
        }
    }
    /// Copies the first `bytes` bytes of the host staging buffer `stage` to byte `offset` of
    /// `to`; when uploads are verified, reads them back and compares, copying again on a
    /// mismatch (three tries, then `gpu_upload_corrupt`).
    fn verified_copy(&self, stage: &Buffer, bytes: u64, to: &Buffer, offset: u64) -> Result<(), &'static str> {
        let region = [vk::BufferCopy::default().dst_offset(offset).size(bytes)];
        let copy = || {
            self.run(|device, commands| unsafe {
                // SAFETY: the callers checked the range against both buffers.
                device.cmd_copy_buffer(commands, stage.buffer, to.buffer, &region);
            })
        };
        copy()?;
        if bytes == 0 || !self.verifies_uploads() {
            return Ok(());
        }
        const PIECE: u64 = 16 << 20;
        let through = self.readback(PIECE.min(bytes).next_multiple_of(4))?;
        // SAFETY: the staging buffer is host-visible and holds at least `bytes` bytes; the
        // device only reads it, and only during the copies here.
        let want = unsafe {
            let at = check(
                self.core.device.map_memory(stage.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()),
                "gpu_memory",
            )?;
            std::slice::from_raw_parts(at.cast::<u8>(), bytes as usize)
        };
        let result = (|| {
            for _ in 0..3 {
                let mut same = true;
                let mut start = 0;
                while start < bytes && same {
                    let n = PIECE.min(bytes - start);
                    let words = n.div_ceil(4);
                    // A tail shorter than a word is compared through the word holding it
                    // only when it lies inside the buffer; else bytewise from the stage.
                    if offset + start + words * 4 > to.bytes {
                        break;
                    }
                    let region = [vk::BufferCopy::default().src_offset(offset + start).size(words * 4)];
                    {
                        let _turn = self.core.turn.lock().map_err(|_| "gpu_failed")?;
                        self.run_locked(|device, commands| unsafe {
                            // SAFETY: the range lies inside `to` and the readback area.
                            device.cmd_copy_buffer(commands, to.buffer, through.stage.buffer, &region);
                        })?;
                    }
                    // SAFETY: the readback mapping holds `n` bytes just written by the copy.
                    let got = unsafe { std::slice::from_raw_parts(through.at, n as usize) };
                    same = got == &want[start as usize..(start + n) as usize];
                    start += n;
                }
                if same {
                    return Ok(());
                }
                copy()?;
            }
            Err("gpu_upload_corrupt")
        })();
        // SAFETY: mapped above; `want` is not used past here.
        unsafe { self.core.device.unmap_memory(stage.memory) };
        result
    }
    /// A reusable host-side landing area for reading results back.
    pub fn readback(&self, bytes: u64) -> Result<Readback, &'static str> {
        let stage = self.staging_to_read(bytes)?;
        // SAFETY: the mapping lives as long as the staging buffer, which `Readback` owns.
        let at = unsafe {
            check(
                self.core.device.map_memory(
                    stage.memory,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                ),
                "gpu_memory",
            )?
        };
        Ok(Readback {
            stage,
            at: at.cast::<u8>(),
        })
    }
    /// Copies `to.len()` f32 values starting at byte `offset` of `from` into `to`.
    pub fn read_floats(
        &self,
        from: &Buffer,
        offset: u64,
        through: &Readback,
        to: &mut [f32],
    ) -> Result<(), &'static str> {
        let bytes = std::mem::size_of_val(to) as u64;
        if offset + bytes > from.bytes || bytes > through.stage.bytes {
            return Err("gpu_range");
        }
        if bytes == 0 {
            return Ok(());
        }
        let region = [vk::BufferCopy::default().src_offset(offset).size(bytes)];
        self.run(|device, commands| unsafe {
            // SAFETY: the range was checked against both buffers above.
            device.cmd_copy_buffer(commands, from.buffer, through.stage.buffer, &region);
        })?;
        // SAFETY: the mapping holds at least `bytes` bytes; f32 has no invalid bit patterns.
        unsafe {
            std::ptr::copy_nonoverlapping(through.at, to.as_mut_ptr().cast::<u8>(), bytes as usize);
        }
        Ok(())
    }
    /// Copies `count` floats at byte `offset` of `from` into `through` and hands them to
    /// `read` in place.
    pub fn floats_with<T>(
        &self,
        from: &Buffer,
        offset: u64,
        through: &Readback,
        count: usize,
        read: impl FnOnce(&[f32]) -> T,
    ) -> Result<T, &'static str> {
        let bytes = count as u64 * 4;
        if offset + bytes > from.bytes || bytes > through.stage.bytes {
            return Err("gpu_range");
        }
        let _turn = self.core.turn.lock().map_err(|_| "gpu_failed")?;
        if bytes > 0 {
            let region = [vk::BufferCopy::default().src_offset(offset).size(bytes)];
            self.run_locked(|device, commands| unsafe {
                // SAFETY: the range was checked against both buffers above.
                device.cmd_copy_buffer(commands, from.buffer, through.stage.buffer, &region);
            })?;
        }
        // SAFETY: the mapping is page-aligned and holds at least `count` floats; the turn
        // keeps the device from writing it while `read` runs.
        Ok(read(unsafe {
            std::slice::from_raw_parts(through.at.cast::<f32>(), count)
        }))
    }
    /// Writes `data` at byte `offset` of `to` through the reusable staging area `through`.
    pub fn write_floats(
        &self,
        to: &Buffer,
        offset: u64,
        through: &Readback,
        data: &[f32],
    ) -> Result<(), &'static str> {
        let bytes = std::mem::size_of_val(data) as u64;
        if offset + bytes > to.bytes || bytes > through.stage.bytes {
            return Err("gpu_range");
        }
        if bytes == 0 {
            return Ok(());
        }
        let _turn = self.core.turn.lock().map_err(|_| "gpu_failed")?;
        // SAFETY: the mapping holds at least `bytes` bytes and the turn is held.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), through.at, bytes as usize);
        }
        let region = [vk::BufferCopy::default().dst_offset(offset).size(bytes)];
        self.run_locked(|device, commands| unsafe {
            // SAFETY: the range was checked against both buffers above.
            device.cmd_copy_buffer(commands, through.stage.buffer, to.buffer, &region);
        })
    }
    /// Copies host contents made by `staged` to byte `offset` of `to`.
    pub fn copy_staged(&self, from: &Staged, to: &Buffer, offset: u64) -> Result<(), &'static str> {
        let Some(stage) = &from.stage else {
            return Ok(());
        };
        // Not verified: this streams layers kept on the host (each use copies them again, so
        // a bad copy spoils one result, not every later one) and reading them back would
        // cost as much as the copy.
        self.copy(stage, 0, stage.bytes, to, offset)
    }
    /// A zero-filled storage buffer in host memory that kernels read and write over the bus
    /// (data kept for a while but used rarely, when device memory is short).
    pub fn host_buffer(&self, bytes: u64) -> Result<Buffer, &'static str> {
        let buffer = self.allocate(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        self.run(|device, commands| unsafe {
            // SAFETY: the fill covers the whole buffer just created.
            device.cmd_fill_buffer(commands, buffer.buffer, 0, vk::WHOLE_SIZE, 0);
        })?;
        Ok(buffer)
    }
    /// Device memory this process can still allocate by the driver's budget
    /// (`VK_EXT_memory_budget`), or `None` where it is not reported.
    pub fn free_memory(&self) -> Option<u64> {
        let core = &self.core;
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut all = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // SAFETY: plain query into structures owned here.
        unsafe {
            core.instance
                .get_physical_device_memory_properties2(core.physical, &mut all);
        }
        let heaps = &core.memory.memory_heaps[..core.memory.memory_heap_count as usize];
        let free: u64 = heaps
            .iter()
            .enumerate()
            .filter(|(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|(i, _)| budget.heap_budget[i].saturating_sub(budget.heap_usage[i]))
            .sum();
        (free > 0).then_some(free)
    }
    fn staging(&self, bytes: u64) -> Result<Buffer, &'static str> {
        // Verified uploads read the stage back on the host: cached memory where offered.
        if self.verifies_uploads() {
            return self.staging_to_read(bytes);
        }
        self.allocate(
            bytes,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
    }
    /// Staging the host reads from: cached host memory where the device offers it (the
    /// default write-combined memory reads at a few hundred MB/s), else `staging`.
    fn staging_to_read(&self, bytes: u64) -> Result<Buffer, &'static str> {
        self.allocate(
            bytes,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        )
        .or_else(|_| {
            self.allocate(
                bytes,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
        })
    }
    /// A host-visible storage buffer kept mapped: kernels read and write it in place (over
    /// the bus), and the host through `Mapped` between passes, with no copy submissions.
    /// For small per-step inputs and outputs.
    pub fn mapped(&self, bytes: u64) -> Result<Mapped, &'static str> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        // Cached where offered: the host reads these back (logits) as well as writing them.
        let buffer = self
            .allocate(
                bytes,
                usage,
                coherent | vk::MemoryPropertyFlags::HOST_CACHED,
            )
            .or_else(|_| self.allocate(bytes, usage, coherent))?;
        // SAFETY: the mapping lives as long as the buffer, which `Mapped` owns.
        let at = unsafe {
            check(
                self.core.device.map_memory(
                    buffer.memory,
                    0,
                    vk::WHOLE_SIZE,
                    vk::MemoryMapFlags::empty(),
                ),
                "gpu_memory",
            )?
        };
        // SAFETY: the mapping covers the buffer, which was just created and is unused.
        unsafe { std::ptr::write_bytes(at.cast::<u8>(), 0, bytes as usize) };
        Ok(Mapped {
            buffer,
            at: at.cast::<u8>(),
        })
    }
    /// Writes `data` at byte `offset` of a mapped buffer (no pass may be using it).
    pub fn write_mapped(&self, to: &Mapped, offset: u64, data: &[f32]) -> Result<(), &'static str> {
        let bytes = std::mem::size_of_val(data) as u64;
        if offset + bytes > to.buffer.bytes {
            return Err("gpu_range");
        }
        let _turn = self.core.turn.lock().map_err(|_| "gpu_failed")?;
        // SAFETY: in range, and the turn keeps passes from running meanwhile.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr().cast::<u8>(),
                to.at.add(offset as usize),
                bytes as usize,
            );
        }
        Ok(())
    }
    /// Reads `to.len()` floats at byte `offset` of a mapped buffer.
    pub fn read_mapped(
        &self,
        from: &Mapped,
        offset: u64,
        to: &mut [f32],
    ) -> Result<(), &'static str> {
        let bytes = std::mem::size_of_val(to) as u64;
        if offset + bytes > from.buffer.bytes {
            return Err("gpu_range");
        }
        let _turn = self.core.turn.lock().map_err(|_| "gpu_failed")?;
        // SAFETY: in range; f32 has no invalid bit patterns; the turn keeps passes out.
        unsafe {
            std::ptr::copy_nonoverlapping(
                from.at.add(offset as usize),
                to.as_mut_ptr().cast::<u8>(),
                bytes as usize,
            );
        }
        Ok(())
    }
    /// Records commands with `record`, submits them and waits for completion.
    fn run(
        &self,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), &'static str> {
        let _turn = self.core.turn.lock().map_err(|_| "gpu_failed")?;
        self.run_locked(record)
    }
    /// `run` for callers that already hold the turn.
    fn run_locked(
        &self,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), &'static str> {
        self.run_locked_from(None, record)
    }
    /// `run_locked`, counting host time from `host` (when timing) to the submission.
    fn run_locked_from(
        &self,
        host: Option<std::time::Instant>,
        record: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), &'static str> {
        let core = &self.core;
        // SAFETY: the command buffer is recorded, submitted and freed here, and the wait
        // keeps every referenced object alive until the device is done with it.
        unsafe {
            let commands = check(
                core.device.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(core.pool)
                        .command_buffer_count(1),
                ),
                "gpu_failed",
            )?;
            let result = (|| {
                core.device.begin_command_buffer(
                    commands[0],
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                let stamp = stamp_begin(&core.device, commands[0], 0);
                record(&core.device, commands[0]);
                stamp_end(&core.device, commands[0], stamp);
                core.device.end_command_buffer(commands[0])?;
                let fence = core.fence()?;
                let submitted = core.device.queue_submit(
                    core.queue,
                    &[vk::SubmitInfo::default().command_buffers(&commands)],
                    fence,
                );
                if let Some(since) = host {
                    timing::add(&timing::HOST_NS, since);
                }
                let since = std::time::Instant::now();
                let waited =
                    submitted.and_then(|()| core.device.wait_for_fences(&[fence], true, u64::MAX));
                if timing::on() {
                    timing::add(&timing::WAIT_NS, since);
                }
                if waited.is_err() {
                    let _ = core.device.device_wait_idle();
                    core.device.destroy_fence(fence, None);
                } else {
                    stamp_read(&core.device, stamp);
                    core.recycle(fence);
                }
                waited
            })();
            core.device.free_command_buffers(core.pool, &commands);
            check(result, "gpu_failed")
        }
    }
    /// Writes `data` at byte `offset` of `to`.
    pub fn upload(&self, to: &Buffer, offset: u64, data: &[u8]) -> Result<(), &'static str> {
        if offset + data.len() as u64 > to.bytes {
            return Err("gpu_range");
        }
        if data.is_empty() {
            return Ok(());
        }
        let stage = self.staging(data.len() as u64)?;
        // SAFETY: the mapping covers `data.len()` bytes of the staging buffer.
        unsafe {
            let device = &self.core.device;
            let at = check(
                device.map_memory(stage.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()),
                "gpu_memory",
            )?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), at.cast::<u8>(), data.len());
            device.unmap_memory(stage.memory);
        }
        self.verified_copy(&stage, data.len() as u64, to, offset)
    }
    /// Reads `bytes` bytes at byte `offset` of `from`.
    pub fn download(
        &self,
        from: &Buffer,
        offset: u64,
        bytes: usize,
    ) -> Result<Vec<u8>, &'static str> {
        if offset + bytes as u64 > from.bytes {
            return Err("gpu_range");
        }
        let mut out = vec![0u8; bytes];
        if bytes == 0 {
            return Ok(out);
        }
        let stage = self.staging_to_read(bytes as u64)?;
        let region = [vk::BufferCopy::default()
            .src_offset(offset)
            .size(bytes as u64)];
        self.run(|device, commands| unsafe {
            // SAFETY: the range was checked against both buffers above.
            device.cmd_copy_buffer(commands, from.buffer, stage.buffer, &region);
        })?;
        // SAFETY: the mapping covers `bytes` bytes of the staging buffer.
        unsafe {
            let device = &self.core.device;
            let at = check(
                device.map_memory(stage.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()),
                "gpu_memory",
            )?;
            std::ptr::copy_nonoverlapping(at.cast::<u8>(), out.as_mut_ptr(), bytes);
            device.unmap_memory(stage.memory);
        }
        Ok(out)
    }
    /// Builds a compute kernel from SPIR-V. `bindings` storage buffers at set 0, bindings
    /// `0..bindings`, and `constants` push-constant words. `subgroup` pins the subgroup size.
    pub fn kernel(
        &self,
        spirv: &[u8],
        bindings: usize,
        constants: usize,
        subgroup: Option<u32>,
    ) -> Result<Kernel, &'static str> {
        self.kernel_spec(spirv, bindings, constants, subgroup, &[])
    }
    /// `kernel` with specialization constants: `spec[i]` for constant_id i (32-bit each).
    pub fn kernel_spec(
        &self,
        spirv: &[u8],
        bindings: usize,
        constants: usize,
        subgroup: Option<u32>,
        spec: &[u32],
    ) -> Result<Kernel, &'static str> {
        let core = &self.core;
        let mut words: Vec<u32> = spirv
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        if core.preserve16 {
            preserve_half_subnormals(&mut words);
        }
        // SAFETY: the kernel owns every object created here; on failure the partly built
        // kernel is dropped, and destroying null handles is allowed.
        unsafe {
            let d = &core.device;
            let mut kernel = Kernel {
                core: core.clone(),
                shader: vk::ShaderEXT::null(),
                module: vk::ShaderModule::null(),
                set_layout: vk::DescriptorSetLayout::null(),
                layout: vk::PipelineLayout::null(),
                pipeline: vk::Pipeline::null(),
                bindings,
                constants,
            };
            kernel.module = check(
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None),
                "gpu_kernel",
            )?;
            let slots: Vec<_> = (0..bindings as u32)
                .map(|binding| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(binding)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            kernel.set_layout = check(
                d.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&slots),
                    None,
                ),
                "gpu_kernel",
            )?;
            let sets = [kernel.set_layout];
            let ranges = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(constants as u32 * 4)];
            let mut layout = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets);
            if constants > 0 {
                layout = layout.push_constant_ranges(&ranges);
            }
            kernel.layout = check(d.create_pipeline_layout(&layout, None), "gpu_kernel")?;
            let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(subgroup.unwrap_or(0));
            let entries: Vec<vk::SpecializationMapEntry> = (0..spec.len() as u32)
                .map(|i| {
                    vk::SpecializationMapEntry::default()
                        .constant_id(i)
                        .offset(i * 4)
                        .size(4)
                })
                .collect();
            let spec_bytes = bytes_of(spec);
            let spec_info = vk::SpecializationInfo::default()
                .map_entries(&entries)
                .data(spec_bytes);
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(kernel.module)
                .name(c"main");
            if !spec.is_empty() {
                stage = stage.specialization_info(&spec_info);
            }
            if subgroup.is_some() {
                stage = stage
                    .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                    .push_next(&mut size);
            }
            let cache = self.core.pipeline_cache.lock().map(|c| *c).unwrap_or(vk::PipelineCache::null());
            let pipelines = d
                .create_compute_pipelines(
                    cache,
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(kernel.layout)],
                    None,
                )
                .map_err(|_| "gpu_kernel")?;
            kernel.pipeline = pipelines[0];
            Ok(kernel)
        }
    }
    /// Whether machine-code kernels run here (`native`).
    pub fn has_native(&self) -> bool {
        self.core.native.is_some()
    }
    /// A machine-code kernel (`engine::xe2`): `code` for Xe2 with 256 registers, run by
    /// `threads` 16-lane threads per group, taking `pointers` buffers (at most four) whose
    /// addresses arrive in register 1. A `Step` runs it like any kernel.
    pub fn native(&self, code: &[u8], pointers: usize, threads: u32) -> Result<Kernel, &'static str> {
        let core = &self.core;
        let native = core.native.as_ref().ok_or("gpu_unsupported")?;
        if pointers > 4 || threads == 0 {
            return Err("gpu_kernel");
        }
        // SAFETY: the kernel owns the layout and the shader; on failure the partly built
        // kernel is dropped, and destroying null handles is allowed.
        unsafe {
            let mut kernel = Kernel {
                core: core.clone(),
                shader: vk::ShaderEXT::null(),
                module: vk::ShaderModule::null(),
                set_layout: vk::DescriptorSetLayout::null(),
                layout: vk::PipelineLayout::null(),
                pipeline: vk::Pipeline::null(),
                bindings: pointers,
                constants: 0,
            };
            let ranges = native::push_ranges();
            kernel.layout = check(
                core.device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges),
                    None,
                ),
                "gpu_kernel",
            )?;
            kernel.shader = native.shader(code, threads)?;
            Ok(kernel)
        }
    }
    /// Runs a batch of dispatches in order in one submission and waits for it.
    pub fn pass(&self, steps: &[Step]) -> Result<(), &'static str> {
        self.pass_with(steps, &[])
    }
    /// `pass`, where `independent[i]` true lets step `i + 1` start without waiting for step
    /// `i` (the caller guarantees it neither reads what step `i` writes nor writes what it
    /// reads or writes). Missing entries mean a barrier, as in `pass`.
    pub fn pass_with(&self, steps: &[Step], independent: &[bool]) -> Result<(), &'static str> {
        let core = &self.core;
        let host = timing::on().then(std::time::Instant::now);
        let _turn = core.turn.lock().map_err(|_| "gpu_failed")?;
        let mut sets = Vec::with_capacity(steps.len());
        let result = self.sets_for(steps, &mut sets).and_then(|()| {
            self.run_locked_from(host, |device, commands| {
                if timing::on() {
                    timing::STEPS.fetch_add(steps.len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                // SAFETY: the sets were made for these steps, whose buffers are alive.
                unsafe { record_steps(device, commands, steps, &sets, independent, false) }
            })
        });
        if !sets.is_empty() {
            // SAFETY: the pass has finished (or never started), so the sets are unused.
            unsafe { core.release_sets(&sets) };
        }
        result
    }
    /// `pass_with`, timed on the device: per step, the nanoseconds from the end of the step
    /// before it (or the start) to its own end. Steps that overlap share their time. For
    /// benchmarks.
    pub fn pass_profiled(
        &self,
        steps: &[Step],
        independent: &[bool],
    ) -> Result<Vec<f64>, &'static str> {
        let core = &self.core;
        let _turn = core.turn.lock().map_err(|_| "gpu_failed")?;
        // SAFETY: plain queries of the device this core owns.
        let period = unsafe {
            core.instance
                .get_physical_device_properties(core.physical)
                .limits
                .timestamp_period
        };
        let count = steps.len() as u32 + 1;
        // SAFETY: the pool is destroyed below, after the pass has completed.
        let pool = unsafe {
            core.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(count),
                None,
            )
        }
        .map_err(|_| "gpu_failed")?;
        let mut sets = Vec::with_capacity(steps.len());
        let result = self.sets_for(steps, &mut sets).and_then(|()| {
            self.run_locked(|device, commands| {
                // SAFETY: the sets were made for these steps, whose buffers are alive.
                unsafe {
                    record_steps_timed(
                        device,
                        commands,
                        steps,
                        &sets,
                        independent,
                        false,
                        Some(pool),
                    )
                }
            })
        });
        let mut ticks = vec![0u64; count as usize];
        let read = result.and_then(|()| {
            // SAFETY: the pass has completed, so every query is written.
            unsafe {
                core.device.get_query_pool_results(
                    pool,
                    0,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            }
            .map_err(|_| "gpu_failed")
        });
        // SAFETY: the pass has finished (or never started), so the sets and pool are unused.
        unsafe {
            core.release_sets(&sets);
            core.device.destroy_query_pool(pool, None);
        }
        read?;
        Ok(ticks
            .windows(2)
            .map(|w| w[1].saturating_sub(w[0]) as f64 * f64::from(period))
            .collect())
    }
    /// Starts measuring driver overhead on this device (`timing`); for benchmarks.
    pub fn timing_start(&self) -> Result<(), &'static str> {
        let core = &self.core;
        // SAFETY: plain queries of the device this core owns; the pool lives until exit.
        let (period, pool) = unsafe {
            let period = core.instance.get_physical_device_properties(core.physical).limits.timestamp_period;
            let pool = core.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(timing::SLOTS),
                None,
            );
            (period, check(pool, "gpu_failed")?)
        };
        *timing::STAMPS.lock().map_err(|_| "gpu_failed")? = Some(timing::Stamps {
            device: core.device.handle(),
            pool,
            next: 0,
            period: f64::from(period),
            spans: Vec::new(),
        });
        timing::ON.store(true, std::sync::atomic::Ordering::Relaxed);
        let _ = timing::take();
        Ok(())
    }
    /// Whether `open_side` found a second compute queue.
    pub fn has_side(&self) -> bool {
        self.core.side.is_some()
    }
    /// A timeline semaphore starting at 0.
    pub fn timeline(&self) -> Result<Timeline, &'static str> {
        let mut kind = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        // SAFETY: the semaphore is owned by the returned `Timeline`.
        let semaphore = unsafe {
            self.core.device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut kind),
                None,
            )
        };
        Ok(Timeline {
            core: self.core.clone(),
            semaphore: check(semaphore, "gpu_failed")?,
        })
    }
    /// `pass_begin` on the main queue (or the side queue, `side`), starting once every
    /// `waits` timeline reaches its value and setting each `signals` timeline to its value
    /// when done.
    ///
    /// # Safety
    ///
    /// As `pass_begin`; also the timelines outlive the pass.
    pub unsafe fn pass_sync(
        &self,
        side: bool,
        steps: &[Step],
        independent: &[bool],
        waits: &[(&Timeline, u64)],
        signals: &[(&Timeline, u64)],
    ) -> Result<Passing, &'static str> {
        let core = &self.core;
        let (queue, pool) = match (side, &core.side) {
            (false, _) => (core.queue, core.pool),
            (true, Some((_, q, p))) => (*q, *p),
            (true, None) => return Err("gpu_unsupported"),
        };
        let host = timing::on().then(std::time::Instant::now);
        let _turn = core.turn.lock().map_err(|_| "gpu_failed")?;
        let mut sets = Vec::with_capacity(steps.len());
        let free = |sets: &[vk::DescriptorSet]| {
            if !sets.is_empty() {
                // SAFETY: nothing was submitted with these sets.
                unsafe { core.release_sets(sets) };
            }
        };
        if let Err(e) = self.sets_for(steps, &mut sets) {
            free(&sets);
            return Err(e);
        }
        let wait_sems: Vec<vk::Semaphore> = waits.iter().map(|w| w.0.semaphore).collect();
        let wait_values: Vec<u64> = waits.iter().map(|w| w.1).collect();
        let wait_stages = vec![vk::PipelineStageFlags::COMPUTE_SHADER; waits.len()];
        let signal_sems: Vec<vk::Semaphore> = signals.iter().map(|w| w.0.semaphore).collect();
        let signal_values: Vec<u64> = signals.iter().map(|w| w.1).collect();
        // SAFETY: as `pass_begin`; the semaphores are alive (the caller's contract).
        unsafe {
            let commands = match core.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            ) {
                Ok(c) => c[0],
                Err(_) => {
                    free(&sets);
                    return Err("gpu_failed");
                }
            };
            let submitted = (|| {
                core.device.begin_command_buffer(
                    commands,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                let stamp = stamp_begin(&core.device, commands, steps.len());
                record_steps(&core.device, commands, steps, &sets, independent, true);
                stamp_end(&core.device, commands, stamp);
                core.device.end_command_buffer(commands)?;
                let fence = core.fence()?;
                let one = [commands];
                let mut values = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&wait_values)
                    .signal_semaphore_values(&signal_values);
                let info = vk::SubmitInfo::default()
                    .command_buffers(&one)
                    .wait_semaphores(&wait_sems)
                    .wait_dst_stage_mask(&wait_stages)
                    .signal_semaphores(&signal_sems)
                    .push_next(&mut values);
                if let Err(e) = core.device.queue_submit(queue, &[info], fence) {
                    core.recycle(fence);
                    return Err(e);
                }
                if let Some(since) = host {
                    timing::add(&timing::HOST_NS, since);
                }
                Ok((fence, stamp))
            })();
            match submitted {
                Ok((fence, stamp)) => Ok(Passing {
                    pending: Some((core.clone(), commands, fence, sets)),
                    pool: Some(pool),
                    stamp,
                }),
                Err(_) => {
                    core.device.free_command_buffers(pool, &[commands]);
                    free(&sets);
                    Err("gpu_failed")
                }
            }
        }
    }
    /// `pass_with` without waiting for the device: the pass is submitted and `Passing`
    /// waits for it (`wait`, or when dropped). Passes run in submission order, each after
    /// the writes of those before it; writes the host makes to mapped buffers before this
    /// call are seen by the pass.
    ///
    /// # Safety
    ///
    /// Every buffer the steps bind must stay alive until the returned `Passing` has been
    /// waited for or dropped.
    pub unsafe fn pass_begin(
        &self,
        steps: &[Step],
        independent: &[bool],
    ) -> Result<Passing, &'static str> {
        let core = &self.core;
        let host = timing::on().then(std::time::Instant::now);
        let _turn = core.turn.lock().map_err(|_| "gpu_failed")?;
        let mut sets = Vec::with_capacity(steps.len());
        let free = |sets: &[vk::DescriptorSet]| {
            if !sets.is_empty() {
                // SAFETY: nothing was submitted with these sets.
                unsafe { core.release_sets(sets) };
            }
        };
        if let Err(e) = self.sets_for(steps, &mut sets) {
            free(&sets);
            return Err(e);
        }
        // SAFETY: the command buffer is recorded and submitted here; `Passing` waits for it
        // before freeing it, the fence and the sets.
        unsafe {
            let commands = match core.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(core.pool)
                    .command_buffer_count(1),
            ) {
                Ok(c) => c[0],
                Err(_) => {
                    free(&sets);
                    return Err("gpu_failed");
                }
            };
            let submitted = (|| {
                core.device.begin_command_buffer(
                    commands,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
                let stamp = stamp_begin(&core.device, commands, steps.len());
                record_steps(&core.device, commands, steps, &sets, independent, true);
                stamp_end(&core.device, commands, stamp);
                core.device.end_command_buffer(commands)?;
                let fence = core.fence()?;
                let one = [commands];
                if let Err(e) = core.device.queue_submit(
                    core.queue,
                    &[vk::SubmitInfo::default().command_buffers(&one)],
                    fence,
                ) {
                    core.recycle(fence);
                    return Err(e);
                }
                if let Some(since) = host {
                    timing::add(&timing::HOST_NS, since);
                }
                Ok((fence, stamp))
            })();
            match submitted {
                Ok((fence, stamp)) => Ok(Passing {
                    pending: Some((core.clone(), commands, fence, sets)),
                    pool: None,
                    stamp,
                }),
                Err(_) => {
                    core.device.free_command_buffers(core.pool, &[commands]);
                    free(&sets);
                    Err("gpu_failed")
                }
            }
        }
    }
    /// Descriptor sets for `steps`, pushed onto `sets` (the caller frees them, also on
    /// failure). Called under `turn`.
    fn sets_for(
        &self,
        steps: &[Step],
        sets: &mut Vec<vk::DescriptorSet>,
    ) -> Result<(), &'static str> {
        let since = timing::on().then(std::time::Instant::now);
        let result = self.sets_for_untimed(steps, sets);
        if let Some(since) = since {
            timing::add(&timing::SETS_NS, since);
        }
        result
    }
    fn sets_for_untimed(
        &self,
        steps: &[Step],
        sets: &mut Vec<vk::DescriptorSet>,
    ) -> Result<(), &'static str> {
        let core = &self.core;
        let mut cache = core.sets.lock().map_err(|_| "gpu_failed")?;
        if !cache.retired.is_empty() {
            // SAFETY: under `turn`; no pass binds a dropped buffer's sets.
            let _ = unsafe { core.device.free_descriptor_sets(core.descriptors, &cache.retired) };
            cache.retired.clear();
        }
        let keep = !*FRESH_SETS;
        for step in steps {
            if step.buffers.len() != step.kernel.bindings
                || step.constants.len() != step.kernel.constants
            {
                return Err("gpu_kernel");
            }
            if step.kernel.shader != vk::ShaderEXT::null() {
                sets.push(vk::DescriptorSet::null());
                continue;
            }
            let n = step.buffers.len();
            let key = (keep && (1..=KEPT_BINDINGS).contains(&n)).then(|| {
                let mut ids = [0u64; KEPT_BINDINGS];
                for (id, buffer) in ids.iter_mut().zip(step.buffers) {
                    *id = buffer.id;
                }
                (n as u8, ids)
            });
            if let Some(key) = key
                && let Some(&set) = cache.sets.get(&key)
            {
                sets.push(set);
                continue;
            }
            let layouts = [step.kernel.set_layout];
            // SAFETY: the caller frees the sets once the device is done with them.
            let set = unsafe {
                core.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(core.descriptors)
                        .set_layouts(&layouts),
                )
            }
            .map_err(|_| "gpu_failed")?[0];
            sets.push(set);
            let infos: Vec<_> = step
                .buffers
                .iter()
                .map(|buffer| {
                    [vk::DescriptorBufferInfo::default()
                        .buffer(buffer.buffer)
                        .range(vk::WHOLE_SIZE)]
                })
                .collect();
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(binding, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            // SAFETY: the set and every buffer are alive.
            unsafe { core.device.update_descriptor_sets(&writes, &[]) };
            if let Some(key) = key
                && cache.sets.len() < KEPT_SETS
                && cache.descriptors + n <= KEPT_DESCRIPTORS
            {
                cache.sets.insert(key, set);
                cache.kept.insert(set);
                cache.descriptors += n;
                for id in &key.1[..n] {
                    let list = cache.by_buffer.entry(*id).or_default();
                    if !list.contains(&key) {
                        list.push(key);
                    }
                }
            }
        }
        Ok(())
    }
    /// The adapter name, for logs and test output.
    pub fn name(&self) -> &str {
        &self.core.name
    }
    /// Whether the device multiplies `m x k` by `k x n` signed bytes into 32-bit sums.
    fn has_int8(&self, m: u32, n: u32) -> bool {
        self.core.shapes.iter().any(|s| {
            (s.m, s.n, s.k) == (m, n, 32)
                && s.a == vk::ComponentTypeKHR::SINT8
                && s.result == vk::ComponentTypeKHR::SINT32
        })
    }
    /// The integer product (`gemm8`) in the form this device's matrices and subgroups take;
    /// all forms share buffers, constants and tiling.
    pub fn gemm8(&self) -> Result<Kernel, &'static str> {
        if self.has_int8(8, 16) {
            self.kernel(shaders::GEMM8, 3, 5, Some(16))
        } else if self.has_int8(16, 16) {
            self.kernel(shaders::GEMM8_NV, 3, 5, Some(32))
        } else {
            Err("gpu_unsupported")
        }
    }
    /// Whether kernels can run on 16-lane subgroups (Intel); elsewhere kernels written for
    /// them take their 32-lane forms.
    pub fn narrow(&self) -> bool {
        let (min, max) = self.core.subgroups;
        min <= 16 && 16 <= max
    }
    /// The subgroup size to require of a kernel that works at any size: 16 where the device
    /// has it (the numbers checked on Intel), else its widest.
    pub fn subgroup(&self) -> Option<u32> {
        Some(if self.narrow() {
            16
        } else {
            self.core.subgroups.1
        })
    }
    /// The half-precision product (`gemm16`, f32 sums) in this device's form, as `gemm8`.
    pub fn gemm16(&self) -> Result<Kernel, &'static str> {
        let half = |m: u32| {
            self.core.shapes.iter().any(|s| {
                (s.m, s.n, s.k) == (m, 16, 16)
                    && s.a == vk::ComponentTypeKHR::FLOAT16
                    && s.result == vk::ComponentTypeKHR::FLOAT32
            })
        };
        if half(8) {
            self.kernel(shaders::GEMM16, 3, 5, Some(16))
        } else if half(16) {
            self.kernel(shaders::GEMM16_NV, 3, 5, Some(32))
        } else {
            Err("gpu_unsupported")
        }
    }
    /// Whether the device multiplies 16 x 16 x 16 half-precision matrices with f32 sums at
    /// subgroup scope (`fattend16`, `gemm16nv`).
    pub fn has_half16(&self) -> bool {
        self.core.shapes.iter().any(|s| {
            (s.m, s.n, s.k) == (16, 16, 16)
                && s.a == vk::ComponentTypeKHR::FLOAT16
                && s.result == vk::ComponentTypeKHR::FLOAT32
        })
    }
    /// Whether the device multiplies 8 x 16 by 16 x 16 half-precision matrices with f32 sums
    /// at subgroup scope (Intel Xe2, at 16-lane subgroups).
    pub fn has_half8(&self) -> bool {
        self.core.shapes.iter().any(|s| {
            (s.m, s.n, s.k) == (8, 16, 16)
                && s.a == vk::ComponentTypeKHR::FLOAT16
                && s.result == vk::ComponentTypeKHR::FLOAT32
        })
    }
    /// Whether `VK_NV_cooperative_matrix2` kernels can run (`FATTEND16_NV`).
    pub fn matrix2(&self) -> bool {
        self.core.matrix2
    }
    /// The PCI vendor id (0x8086 Intel, 0x10de NVIDIA, 0x1002 AMD).
    pub fn vendor(&self) -> u32 {
        self.core.vendor
    }
    /// The cooperative matrix shapes the device multiplies at subgroup scope.
    pub fn shapes(&self) -> &[Shape] {
        &self.core.shapes
    }
}
/// One dispatch: a kernel, its buffers in binding order, its push constants and the number
/// of workgroups on each axis.
pub struct Step<'a> {
    pub kernel: &'a Kernel,
    pub buffers: &'a [&'a Buffer],
    pub constants: &'a [u32],
    pub groups: [u32; 3],
}
/// Records `steps` with their `sets`, each followed by a compute barrier unless
/// `independent` says otherwise, and a final barrier making the writes visible to the host;
/// `after_earlier` first waits for the writes of earlier submissions.
///
/// # Safety
///
/// `commands` is being recorded; the sets were made for these steps and their buffers.
unsafe fn record_steps(
    device: &ash::Device,
    commands: vk::CommandBuffer,
    steps: &[Step],
    sets: &[vk::DescriptorSet],
    independent: &[bool],
    after_earlier: bool,
) {
    // SAFETY: the caller's contract.
    unsafe {
        record_steps_timed(
            device,
            commands,
            steps,
            sets,
            independent,
            after_earlier,
            None,
        )
    }
}
/// `record_steps`, with a timestamp before the first step and after each (in `times`,
/// which holds one more query than there are steps).
///
/// # Safety
///
/// As `record_steps`.
unsafe fn record_steps_timed(
    device: &ash::Device,
    commands: vk::CommandBuffer,
    steps: &[Step],
    sets: &[vk::DescriptorSet],
    independent: &[bool],
    after_earlier: bool,
    times: Option<vk::QueryPool>,
) {
    let compute = [vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(
            vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_READ,
        )];
    // SAFETY: plain commands into the buffer being recorded (the caller's contract).
    unsafe {
        if after_earlier {
            let earlier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &earlier,
                &[],
                &[],
            );
        }
        if let Some(pool) = times {
            device.cmd_reset_query_pool(commands, pool, 0, steps.len() as u32 + 1);
            device.cmd_write_timestamp(commands, vk::PipelineStageFlags::COMPUTE_SHADER, pool, 0);
        }
        for (index, (step, set)) in steps.iter().zip(sets).enumerate() {
            if step.kernel.shader != vk::ShaderEXT::null()
                && let Some(native) = &step.kernel.core.native
            {
                native.loader.cmd_bind_shaders(
                    commands,
                    &[vk::ShaderStageFlags::COMPUTE],
                    &[step.kernel.shader],
                );
                let mut addresses = [0u64; 4];
                for (a, buffer) in addresses.iter_mut().zip(step.buffers) {
                    *a = buffer.address;
                }
                device.cmd_push_constants(
                    commands,
                    step.kernel.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    bytes_of(&addresses),
                );
            } else {
            device.cmd_bind_pipeline(
                commands,
                vk::PipelineBindPoint::COMPUTE,
                step.kernel.pipeline,
            );
            device.cmd_bind_descriptor_sets(
                commands,
                vk::PipelineBindPoint::COMPUTE,
                step.kernel.layout,
                0,
                &[*set],
                &[],
            );
            if !step.constants.is_empty() {
                let bytes: Vec<u8> = step
                    .constants
                    .iter()
                    .flat_map(|c| c.to_le_bytes())
                    .collect();
                device.cmd_push_constants(
                    commands,
                    step.kernel.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &bytes,
                );
            }
            }
            device.cmd_dispatch(commands, step.groups[0], step.groups[1], step.groups[2]);
            if let Some(pool) = times {
                device.cmd_write_timestamp(
                    commands,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    pool,
                    index as u32 + 1,
                );
            }
            if independent.get(index).copied().unwrap_or(false) {
                continue;
            }
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &compute,
                &[],
                &[],
            );
        }
        // Make the pass's writes visible to the host: mapped buffers (`Gpu::mapped`) are
        // read right after the fence, which alone does not guarantee it.
        let host = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        device.cmd_pipeline_barrier(
            commands,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &host,
            &[],
            &[],
        );
    }
}
/// Views plain numbers as bytes for upload.
pub fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: only used with f32, u16 and u32, which have no padding.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}
pub fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

#[cfg(test)]
mod float_controls_tests {
    /// Every shipped kernel stays a valid module after `preserve_half_subnormals`, and those
    /// with 16-bit floats gain the mode (checked with spirv-val when it is installed).
    #[test]
    fn preserved_modules_validate() {
        let dirs = [
            concat!(env!("CARGO_MANIFEST_DIR"), "/src/engine/gpu/shaders"),
            concat!(env!("CARGO_MANIFEST_DIR"), "/../kuno-llm/shaders"),
        ];
        let validator = std::process::Command::new("spirv-val").arg("--version").output().is_ok();
        let out = std::env::temp_dir().join(format!("kuno-fc-{}", std::process::id()));
        std::fs::create_dir_all(&out).unwrap();
        let (mut changed, mut total) = (0, 0);
        let mut files = Vec::new();
        for dir in dirs {
            let mut stack = vec![std::path::PathBuf::from(dir)];
            while let Some(d) = stack.pop() {
                for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        stack.push(p);
                    } else if p.extension().is_some_and(|x| x == "spv") {
                        files.push(p);
                    }
                }
            }
        }
        for path in files {
            let bytes = std::fs::read(&path).unwrap();
            let mut words: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let before = words.len();
            super::preserve_half_subnormals(&mut words);
            total += 1;
            if words.len() == before {
                continue;
            }
            changed += 1;
            if validator {
                let file = out.join("m.spv");
                std::fs::write(&file, words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                let r = std::process::Command::new("spirv-val").args(["--target-env", "vulkan1.3"]).arg(&file).output().unwrap();
                assert!(r.status.success(), "{}: {}", path.display(), String::from_utf8_lossy(&r.stderr));
            }
        }
        let _ = std::fs::remove_dir_all(&out);
        println!("{changed} of {total} kernels gained DenormPreserve 16 (validated: {validator})");
        assert!(changed > 0);
    }
}

#[cfg(test)]
mod tests {
    /// `KUNO_GPU_VENDOR=<hex>` (default NVIDIA): prints the device's cooperative matrix shapes.
    #[test]
    #[ignore = "needs the GPU"]
    fn cooperative_shapes() {
        let vendor = std::env::var("KUNO_GPU_VENDOR")
            .map_or(0x10de, |v| u32::from_str_radix(&v, 16).unwrap());
        let gpu = Gpu::open(Select::Vendor(vendor)).unwrap();
        println!("{}", gpu.name());
        for s in gpu.shapes() {
            println!(
                "  {}x{}x{} a {:?} c {:?} -> {:?}",
                s.m, s.n, s.k, s.a, s.c, s.result
            );
        }
    }
    use super::{
        super::safetensors::{narrow, widen},
        *,
    };

    /// Fused attention (`fattend16`, NVIDIA-shaped matrices) against a plain softmax on the
    /// CPU: mild scores, sharp ones (which raise the reference), and a Qwen 2512-sized head
    /// set that is timed.
    #[test]
    #[ignore = "needs a GPU with 16 x 16 x 16 half-precision matrices (KUNO_GPU_VENDOR)"]
    fn fused_attention_matches_cpu() {
        let vendor = std::env::var("KUNO_GPU_VENDOR")
            .map_or(0x10de, |v| u32::from_str_radix(&v, 16).unwrap());
        let gpu = Gpu::open(Select::Vendor(vendor)).unwrap();
        println!("{}", gpu.name());
        let nv = std::env::var_os("KUNO_ATTEND_PLAIN").is_none() && gpu.matrix2();
        println!("cooperative matrix 2: {nv}");
        // KUNO_ATTEND_SPV=<file> KUNO_ATTEND_BLOCK=<queries>: another kernel (experiments).
        let custom = std::env::var("KUNO_ATTEND_SPV")
            .ok()
            .map(|f| std::fs::read(f).unwrap());
        let kernel = match &custom {
            Some(code) => gpu.kernel(code, 4, 7, None).unwrap(),
            None if nv => gpu.kernel(shaders::FATTEND16_NV, 4, 7, None).unwrap(),
            None => gpu.kernel(shaders::FATTEND16, 4, 7, Some(32)).unwrap(),
        };
        let block: usize = std::env::var("KUNO_ATTEND_BLOCK")
            .map_or(if nv { 64 } else { 32 }, |b| b.parse().unwrap());
        let scale = 1.0 / 128f32.sqrt();
        // Causal: query i sees keys 0..=i of its own `queries` and every key after them.
        for (heads, queries, keys, spread, checks, causal) in [
            (3usize, 100usize, 250usize, 1.0f32, 300usize, false),
            (2, 64, 200, 6.0, 128, false),
            (2, 90, 150, 3.0, 180, true),
            (24, 4078, 4078, 1.5, 48, false),
        ] {
            let (qp, kp) = (queries.next_multiple_of(64), keys.next_multiple_of(64));
            let make = |padded: usize, live: usize, seed: u64, spread: f32| -> Vec<f32> {
                let mut values = noise(heads * padded * 128, seed);
                for (i, v) in values.iter_mut().enumerate() {
                    *v = if (i / 128) % padded < live {
                        widen(narrow(*v * spread))
                    } else {
                        0.0
                    };
                }
                values
            };
            let (q, k, v) = (
                make(qp, queries, 1, spread),
                make(kp, keys, 2, spread),
                make(kp, keys, 3, 1.0),
            );
            let upload = |values: &[f32]| {
                let h = halves(values);
                let b = gpu.buffer((h.len() * 2) as u64).unwrap();
                gpu.upload(&b, 0, bytes_of(&h)).unwrap();
                b
            };
            let (bq, bk, bv) = (upload(&q), upload(&k), upload(&v));
            let out = gpu.buffer((qp * heads * 128 * 4) as u64).unwrap();
            let constants = [
                queries as u32,
                keys as u32,
                qp as u32,
                kp as u32,
                heads as u32,
                scale.to_bits(),
                u32::from(causal),
            ];
            let mut best = f64::MAX;
            for _ in 0..3 {
                let started = std::time::Instant::now();
                gpu.pass(&[Step {
                    kernel: &kernel,
                    buffers: &[&bq, &bk, &bv, &out],
                    constants: &constants,
                    groups: [(qp / block) as u32, heads as u32, 1],
                }])
                .unwrap();
                best = best.min(started.elapsed().as_secs_f64() * 1e3);
            }
            let got = floats(&gpu.download(&out, 0, out.bytes() as usize).unwrap());
            let (mut error, mut power) = (0f64, 0f64);
            for check in 0..checks {
                let (head, query) = ((check * 7) % heads, (check * 2731) % queries);
                let qr = &q[(head * qp + query) * 128..][..128];
                let logits: Vec<f64> = (0..keys)
                    .map(|key| {
                        if causal && key < queries && key > query {
                            return f64::NEG_INFINITY;
                        }
                        let kr = &k[(head * kp + key) * 128..][..128];
                        qr.iter()
                            .zip(kr)
                            .map(|(a, b)| f64::from(a * b))
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                let top = logits.iter().copied().fold(f64::MIN, f64::max);
                let weights: Vec<f64> = logits.iter().map(|l| (l - top).exp()).collect();
                let total: f64 = weights.iter().sum();
                for c in 0..128 {
                    let want: f64 = (0..keys)
                        .map(|key| weights[key] * f64::from(v[(head * kp + key) * 128 + c]))
                        .sum::<f64>()
                        / total;
                    let have = f64::from(got[query * heads * 128 + head * 128 + c]);
                    error += (have - want).powi(2);
                    power += want.powi(2);
                }
            }
            let db = 10.0 * (power / error.max(1e-30)).log10();
            let flops = 4.0 * (heads * queries * keys * 128) as f64;
            println!(
                "{heads} heads, {queries} queries x {keys} keys, spread {spread}, causal {causal}: {best:.2} ms ({:.1} TFLOPS), {db:.1} dB",
                flops / best / 1e9
            );
            assert!(db > 40.0);
        }
    }
    /// Fast attention (`fattend8nv`: int8 queries and keys with a scale per row) against an
    /// exact softmax of the unrounded inputs, beside the half-precision kernel, and timed.
    #[test]
    #[ignore = "needs a GPU with VK_NV_cooperative_matrix2"]
    fn fast_attention_matches_cpu() {
        let gpu = Gpu::open(Select::Vendor(0x10de)).unwrap();
        assert!(gpu.matrix2());
        let fast = gpu.kernel(shaders::FATTEND8_NV, 6, 7, None).unwrap();
        let plain = gpu.kernel(shaders::FATTEND16_NV, 4, 7, None).unwrap();
        let scale = 1.0 / 128f32.sqrt();
        for (heads, queries, keys, spread, causal) in [
            (2usize, 90usize, 150usize, 3.0f32, true),
            (3, 100, 250, 1.0, false),
            (24, 4078, 4078, 1.5, false),
        ] {
            let (qp, kp) = (queries.next_multiple_of(64), keys.next_multiple_of(64));
            let make = |padded: usize, live: usize, seed: u64, spread: f32| -> Vec<f32> {
                let mut values = noise(heads * padded * 128, seed);
                for (i, v) in values.iter_mut().enumerate() {
                    *v = if (i / 128) % padded < live {
                        widen(narrow(*v * spread))
                    } else {
                        0.0
                    };
                }
                values
            };
            let (q, k, v) = (
                make(qp, queries, 1, spread),
                make(kp, keys, 2, spread),
                make(kp, keys, 3, 1.0),
            );
            let quantize = |x: &[f32]| -> (Vec<u8>, Vec<f32>) {
                let mut bytes = vec![0u8; x.len()];
                let mut scales = Vec::with_capacity(x.len() / 128);
                for (row, out) in x.chunks_exact(128).zip(bytes.chunks_exact_mut(128)) {
                    let top = row.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30) / 127.0;
                    for (o, v) in out.iter_mut().zip(row) {
                        *o = (v / top).round_ties_even().clamp(-127.0, 127.0) as i8 as u8;
                    }
                    scales.push(top);
                }
                (bytes, scales)
            };
            let ((q8, qs), (k8, ks)) = (quantize(&q), quantize(&k));
            let up = |data: &[u8]| {
                let b = gpu.buffer(data.len() as u64).unwrap();
                gpu.upload(&b, 0, data).unwrap();
                b
            };
            let halves16 = |x: &[f32]| up(bytes_of(&halves(x)));
            let (bq, bk, bv) = (halves16(&q), halves16(&k), halves16(&v));
            let (bq8, bk8) = (up(&q8), up(&k8));
            let (bqs, bks) = (up(bytes_of(&qs)), up(bytes_of(&ks)));
            let out = gpu.buffer((qp * heads * 128 * 4) as u64).unwrap();
            let constants = [
                queries as u32,
                keys as u32,
                qp as u32,
                kp as u32,
                heads as u32,
                scale.to_bits(),
                u32::from(causal),
            ];
            let mut results = Vec::new();
            for (name, kernel, buffers) in [
                ("half", &plain, vec![&bq, &bk, &bv, &out]),
                ("int8", &fast, vec![&bq8, &bk8, &bv, &out, &bqs, &bks]),
            ] {
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let started = std::time::Instant::now();
                    gpu.pass(&[Step {
                        kernel,
                        buffers: &buffers,
                        constants: &constants,
                        groups: [(qp / 64) as u32, heads as u32, 1],
                    }])
                    .unwrap();
                    best = best.min(started.elapsed().as_secs_f64() * 1e3);
                }
                results.push((
                    name,
                    best,
                    floats(&gpu.download(&out, 0, out.bytes() as usize).unwrap()),
                ));
            }
            for (name, best, got) in &results {
                let (mut error, mut power) = (0f64, 0f64);
                for check in 0..64 {
                    let (head, query) = ((check * 7) % heads, (check * 2731) % queries);
                    let qr = &q[(head * qp + query) * 128..][..128];
                    let logits: Vec<f64> = (0..keys)
                        .map(|key| {
                            if causal && key < queries && key > query {
                                return f64::NEG_INFINITY;
                            }
                            let kr = &k[(head * kp + key) * 128..][..128];
                            qr.iter()
                                .zip(kr)
                                .map(|(a, b)| f64::from(a * b))
                                .sum::<f64>()
                                * f64::from(scale)
                        })
                        .collect();
                    let top = logits.iter().copied().fold(f64::MIN, f64::max);
                    let weights: Vec<f64> = logits.iter().map(|l| (l - top).exp()).collect();
                    let total: f64 = weights.iter().sum();
                    for c in 0..128 {
                        let want: f64 = (0..keys)
                            .map(|key| weights[key] * f64::from(v[(head * kp + key) * 128 + c]))
                            .sum::<f64>()
                            / total;
                        let have = f64::from(got[query * heads * 128 + head * 128 + c]);
                        error += (have - want).powi(2);
                        power += want.powi(2);
                    }
                }
                let db = 10.0 * (power / error.max(1e-30)).log10();
                println!(
                    "{heads} heads, {queries} x {keys}, causal {causal}, {name}: {best:.2} ms, {db:.1} dB"
                );
                assert!(db > 30.0);
            }
        }
    }

    /// `KUNO_GPU_VENDOR=<hex> [KUNO_GEMM8_SPV=<file>]`: the INT8 product at Qwen 2.1's step
    /// shapes (8448 tokens), all rows in one dispatch against blocks of rows.
    #[test]
    #[ignore = "needs a GPU"]
    fn gemm8_blocking_at_qwen_shapes() {
        let vendor = std::env::var("KUNO_GPU_VENDOR")
            .map_or(0x10de, |v| u32::from_str_radix(&v, 16).unwrap());
        let gpu = Gpu::open(Select::Vendor(vendor)).unwrap();
        let custom = std::env::var("KUNO_GEMM8_SPV")
            .ok()
            .map(|f| std::fs::read(f).unwrap());
        let kernel = match &custom {
            Some(code) => gpu.kernel(code, 3, 5, Some(32)).unwrap(),
            None => gpu.gemm8().unwrap(),
        };
        let tokens = 8448usize;
        for (rows, columns) in [
            (12288usize, 4096usize),
            (4096, 4096),
            (24576, 4096),
            (4096, 12288),
        ] {
            let a = gpu.buffer((tokens * columns) as u64).unwrap();
            let b = gpu.buffer((rows * columns) as u64).unwrap();
            let out = gpu.buffer((tokens * rows) as u64 * 4).unwrap();
            let buffers = [&a, &b, &out];
            for block in [8usize] {
                let tiles = rows / 256;
                let constants: Vec<[u32; 5]> = (0..tiles)
                    .step_by(block)
                    .map(|first| {
                        [
                            columns as u32,
                            0,
                            (first * 256 * columns) as u32,
                            (first * 256) as u32,
                            rows as u32,
                        ]
                    })
                    .collect();
                let steps: Vec<Step> = constants
                    .iter()
                    .enumerate()
                    .map(|(i, constants)| Step {
                        kernel: &kernel,
                        buffers: &buffers,
                        constants,
                        groups: [
                            block.min(tiles - i * block) as u32,
                            (tokens / 128) as u32,
                            1,
                        ],
                    })
                    .collect();
                gpu.pass(&steps).unwrap();
                let mut best = f64::MAX;
                for _ in 0..3 {
                    let started = std::time::Instant::now();
                    gpu.pass(&steps).unwrap();
                    best = best.min(started.elapsed().as_secs_f64());
                }
                let ops = 2.0 * (tokens * rows * columns) as f64;
                println!(
                    "{rows}x{columns}, blocks of {block} tiles: {:.2} ms, {:.1} TOPS",
                    best * 1e3,
                    ops / best / 1e12
                );
            }
        }
    }

    /// Deterministic values in -1..1.
    fn noise(count: usize, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }
    fn halves(values: &[f32]) -> Vec<u16> {
        values.iter().map(|v| narrow(*v)).collect()
    }
    /// Host-to-device copy rate of `place` by copy size.
    #[test]
    #[ignore = "needs the Intel GPU"]
    fn upload_rate() {
        let gpu = Gpu::open(Select::Vendor(0x8086)).unwrap();
        for mb in [64u64, 512, 2048] {
            let staged = gpu
                .staged(mb << 20, |to| {
                    to.fill(1);
                    Ok(())
                })
                .unwrap();
            for _ in 0..3 {
                let started = std::time::Instant::now();
                let placed = gpu.place(&staged).unwrap();
                let seconds = started.elapsed().as_secs_f64();
                println!("{mb} MB: {:.2} GB/s", (mb << 20) as f64 / seconds / 1e9);
                drop(placed);
            }
        }
    }
    /// Needs the Intel GPU: `cargo test --release -p kuno-image gpu -- --include-ignored`.
    #[test]
    #[ignore]
    fn gemm_matches_cpu_and_reports_speed() {
        let gpu = Gpu::open(Select::Vendor(0x8086)).unwrap();
        let kernel = gpu.kernel(shaders::GEMM, 3, 8, Some(16)).unwrap();
        let (batch, tokens, rows, columns) = (2usize, 256usize, 384usize, 96usize);
        let (input, weight) = (
            halves(&noise(batch * tokens * columns + 4, 1)),
            halves(&noise(batch * rows * columns + 8, 2)),
        );
        let (a, b) = (
            gpu.buffer(input.len() as u64 * 2).unwrap(),
            gpu.buffer(weight.len() as u64 * 2).unwrap(),
        );
        gpu.upload(&a, 0, bytes_of(&input)).unwrap();
        gpu.upload(&b, 0, bytes_of(&weight)).unwrap();
        let stride = rows + 5;
        let out = gpu
            .buffer((3 + batch * tokens * stride) as u64 * 4)
            .unwrap();
        gpu.pass(&[Step {
            kernel: &kernel,
            buffers: &[&a, &b, &out],
            constants: &[
                columns as u32,
                4,
                (tokens * columns) as u32,
                8,
                (rows * columns) as u32,
                3,
                (tokens * stride) as u32,
                stride as u32,
            ],
            groups: [(rows / 128) as u32, (tokens / 128) as u32, batch as u32],
        }])
        .unwrap();
        let got = floats(&gpu.download(&out, 0, out.bytes() as usize).unwrap());
        let mut worst = 0f64;
        for z in 0..batch {
            for t in 0..tokens {
                for r in 0..rows {
                    let want: f64 = (0..columns)
                        .map(|k| {
                            f64::from(widen(input[4 + (z * tokens + t) * columns + k]))
                                * f64::from(widen(weight[8 + (z * rows + r) * columns + k]))
                        })
                        .sum();
                    let have = f64::from(got[3 + (z * tokens + t) * stride + r]);
                    if (want - have).abs() > worst {
                        worst = (want - have).abs();
                        eprintln!("z{z} t{t} r{r} want {want} have {have}");
                    }
                }
            }
        }
        // Untouched gaps between rows stay zero.
        assert!(got[..3].iter().all(|v| *v == 0.0) && got[3 + rows] == 0.0);
        assert!(worst < 4e-6, "largest error {worst}");

        let (tokens, rows, columns) = (1920usize, 6144usize, 2048usize);
        let a = gpu.buffer((tokens * columns) as u64 * 2).unwrap();
        let b = gpu.buffer((rows * columns) as u64 * 2).unwrap();
        let out = gpu.buffer((tokens * rows) as u64 * 4).unwrap();
        gpu.upload(&a, 0, bytes_of(&halves(&noise(tokens * columns, 3))))
            .unwrap();
        gpu.upload(&b, 0, bytes_of(&halves(&noise(rows * columns, 4))))
            .unwrap();
        let constants = [columns as u32, 0, 0, 0, 0, 0, 0, rows as u32];
        let buffers = [&a, &b, &out];
        let step = || Step {
            kernel: &kernel,
            buffers: &buffers,
            constants: &constants,
            groups: [(rows / 128) as u32, (tokens / 128) as u32, 1],
        };
        gpu.pass(&[step()]).unwrap();
        let steps: Vec<Step> = (0..64).map(|_| step()).collect();
        gpu.pass(&steps).unwrap();
        let started = std::time::Instant::now();
        gpu.pass(&steps).unwrap();
        let seconds = started.elapsed().as_secs_f64() / steps.len() as f64;
        let flops = 2.0 * (tokens * rows * columns) as f64;
        println!(
            "{}: largest error {worst:.2e}; {tokens}x{rows}x{columns} in {:.2} ms, {:.1} TFLOPS",
            gpu.name(),
            seconds * 1e3,
            flops / seconds / 1e12
        );
    }
    /// The integer kernel is exact, so it is compared bit for bit, then timed at the shapes of
    /// the DiT's four linear layers.
    #[test]
    #[ignore = "needs the GPU (KUNO_GPU_VENDOR, default Intel)"]
    fn gemm8_is_exact_and_reports_speed() {
        let vendor = std::env::var("KUNO_GPU_VENDOR")
            .map_or(0x8086, |v| u32::from_str_radix(&v, 16).unwrap());
        let gpu = Gpu::open(Select::Vendor(vendor)).unwrap();
        println!("{}", gpu.name());
        let kernel = gpu.gemm8().unwrap();
        let bytes = |count: usize, seed: u64| -> Vec<i8> {
            noise(count, seed)
                .iter()
                .map(|v| (v * 90.0).clamp(-127.0, 127.0) as i8)
                .collect()
        };
        let (tokens, rows, columns) = (384usize, 512usize, 160usize);
        let (input, weight) = (
            bytes(tokens * columns + 16, 1),
            bytes(rows * columns + 32, 2),
        );
        let (a, b) = (
            gpu.buffer(input.len() as u64).unwrap(),
            gpu.buffer(weight.len() as u64).unwrap(),
        );
        gpu.upload(&a, 0, bytes_of(&input)).unwrap();
        gpu.upload(&b, 0, bytes_of(&weight)).unwrap();
        let stride = rows + 5;
        let out = gpu.buffer((3 + tokens * stride) as u64 * 4).unwrap();
        gpu.pass(&[Step {
            kernel: &kernel,
            buffers: &[&a, &b, &out],
            constants: &[columns as u32, 16, 32, 3, stride as u32],
            groups: [(rows / 256) as u32, (tokens / 128) as u32, 1],
        }])
        .unwrap();
        let got = gpu.download(&out, 0, out.bytes() as usize).unwrap();
        let got: Vec<i32> = got
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        for t in 0..tokens {
            for r in 0..rows {
                let want: i32 = (0..columns)
                    .map(|k| {
                        i32::from(input[16 + t * columns + k])
                            * i32::from(weight[32 + r * columns + k])
                    })
                    .sum();
                assert_eq!(got[3 + t * stride + r], want, "t{t} r{r}");
            }
        }
        // Untouched gaps between rows stay zero.
        assert!(got[..3].iter().all(|v| *v == 0) && got[3 + rows] == 0);

        // 4096 weight rows per dispatch keep the weight block cached while every token
        // passes over it; one dispatch for all rows is a quarter slower.
        const BLOCK: usize = 16;
        for (tokens, rows, columns) in [
            (8448usize, 21504usize, 5376usize),
            (8448, 28672, 5376),
            (8448, 5376, 14336),
            (8448, 5376, 7168),
        ] {
            let a = gpu.buffer((tokens * columns) as u64).unwrap();
            let b = gpu.buffer((rows * columns) as u64).unwrap();
            let out = gpu.buffer((tokens * rows) as u64 * 4).unwrap();
            gpu.upload(&a, 0, bytes_of(&bytes(tokens * columns, 3)))
                .unwrap();
            gpu.upload(&b, 0, bytes_of(&bytes(rows * columns, 4)))
                .unwrap();
            let buffers = [&a, &b, &out];
            let tiles = rows / 256;
            let constants: Vec<[u32; 5]> = (0..tiles)
                .step_by(BLOCK)
                .map(|first| {
                    [
                        columns as u32,
                        0,
                        (first * 256 * columns) as u32,
                        (first * 256) as u32,
                        rows as u32,
                    ]
                })
                .collect();
            let pass = || -> Vec<Step> {
                constants
                    .iter()
                    .enumerate()
                    .map(|(i, constants)| Step {
                        kernel: &kernel,
                        buffers: &buffers,
                        constants,
                        groups: [
                            BLOCK.min(tiles - i * BLOCK) as u32,
                            (tokens / 128) as u32,
                            1,
                        ],
                    })
                    .collect()
            };
            gpu.pass(&pass()).unwrap();
            let steps: Vec<Step> = (0..4).flat_map(|_| pass()).collect();
            let started = std::time::Instant::now();
            gpu.pass(&steps).unwrap();
            let seconds = started.elapsed().as_secs_f64() / 4.0;
            let ops = 2.0 * (tokens * rows * columns) as f64;
            println!(
                "{tokens}x{rows}x{columns} in {:.1} ms, {:.1} TOPS",
                seconds * 1e3,
                ops / seconds / 1e12
            );
        }
    }
}

/// Adds `OpExecutionMode DenormPreserve 16` (with its capability and extension) to a module
/// that uses 16-bit floats and states no 16-bit subnormal mode, so tiny half values are kept
/// on every driver instead of whatever its default is. Other modules are left alone.
pub(crate) fn preserve_half_subnormals(words: &mut Vec<u32>) {
    const CAPABILITY: u32 = 17;
    const EXTENSION: u32 = 10;
    const ENTRY_POINT: u32 = 15;
    const EXECUTION_MODE: u32 = 16;
    const TYPE_FLOAT: u32 = 22;
    const DENORM_PRESERVE: u32 = 4459;
    const DENORM_FLUSH: u32 = 4460;
    const DENORM_PRESERVE_CAPABILITY: u32 = 4464;
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return;
    }
    let (mut at, mut half, mut stated) = (5usize, false, false);
    let (mut last_capability, mut last_entry, mut entries) = (5usize, None, Vec::new());
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let op = words[at] & 0xffff;
        if count == 0 || at + count > words.len() {
            return;
        }
        match op {
            CAPABILITY => last_capability = at + count,
            ENTRY_POINT if count > 2 => {
                entries.push(words[at + 2]);
                last_entry = Some(at + count);
            }
            EXECUTION_MODE if count >= 4
                && matches!(words[at + 2], DENORM_PRESERVE | DENORM_FLUSH)
                && words[at + 3] == 16 => stated = true,
            TYPE_FLOAT if count >= 3 && words[at + 2] == 16 => half = true,
            _ => {}
        }
        at += count;
    }
    let Some(last_entry) = last_entry else { return };
    if !half || stated {
        return;
    }
    // Later positions first, so the earlier ones stay valid.
    let modes: Vec<u32> = entries
        .iter()
        .flat_map(|&id| [(4 << 16) | EXECUTION_MODE, id, DENORM_PRESERVE, 16])
        .collect();
    words.splice(last_entry..last_entry, modes);
    let mut name = b"SPV_KHR_float_controls".to_vec();
    name.resize(name.len() / 4 * 4 + 4, 0);
    let mut extension = vec![(((1 + name.len() / 4) as u32) << 16) | EXTENSION];
    extension.extend(name.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
    words.splice(last_capability..last_capability, extension);
    words.splice(last_capability..last_capability, [(2 << 16) | CAPABILITY, DENORM_PRESERVE_CAPABILITY]);
}
