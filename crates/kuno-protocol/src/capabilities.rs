//! Public discovery contains only built-in capabilities and fixed reason codes.
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Capabilities {
    pub service: String,
    pub discovery_version: u32,
    pub version: String,
    pub inference_auth: String,
    pub images: ImageCapabilities,
    /// Absent on Kuno versions without video. Clients treat absence as unsupported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub videos: Option<VideoCapabilities>,
    /// Absent on Kuno versions without speech. Clients treat absence as unsupported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio: Option<crate::AudioCapabilities>,
    /// Absent on Kuno versions without picture to SVG. Clients treat absence as unsupported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vectorize: Option<crate::VectorizeCapabilities>,
    /// Absent on Kuno versions without the scheduler's request fields. Clients treat absence
    /// as unsupported (the fields are then ignored by Kuno's Ollama-compatible routes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduling: Option<SchedulingCapabilities>,
}

/// The scheduler's request fields (docs/kuno-scheduler.md): accepted on `/api/chat`,
/// `/api/generate`, the OpenAI chat and completion routes, and vectorize.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SchedulingCapabilities {
    /// `keep_loaded: [model, ...]`: protected while the request runs and for the window after.
    pub keep_loaded: bool,
    /// `release: [model, ...]`: their windows end now; also `POST release_path {"models": [...]}`.
    pub release: bool,
    pub release_path: String,
    /// `priority: "low" | "normal" | "high"`.
    pub priority: bool,
    /// Seconds a model stays protected after a reply that ends in a tool call.
    pub tool_window_seconds: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImageCapabilities {
    pub api_version: u32,
    pub access: String,
    pub state: String,
    pub reason: Option<String>,
    pub generate_path: String,
    pub response_formats: Vec<String>,
    pub workflows: Vec<ImageWorkflowCapability>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImageWorkflowCapability {
    pub id: String,
    pub state: String,
    pub reason: Option<String>,
    pub reference_images_min: u32,
    pub reference_images_max: u32,
    pub attention: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VideoCapabilities {
    pub api_version: u32,
    pub access: String,
    pub state: String,
    pub reason: Option<String>,
    pub generate_path: String,
    pub response_formats: Vec<String>,
    pub workflows: Vec<VideoWorkflowCapability>,
}

fn advertised() -> String {
    "advertised".into()
}
fn unsupported() -> String {
    "unsupported".into()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VideoWorkflowCapability {
    pub id: String,
    pub state: String,
    pub reason: Option<String>,
    /// "required", "optional" or "unsupported".
    pub first_frame: String,
    /// "optional" or "unsupported". Absent from older Kuno (treat as unsupported).
    #[serde(default = "unsupported")]
    pub last_frame: String,
    /// Most reference images accepted; 0 when the workflow takes none.
    #[serde(default)]
    pub max_reference_images: u32,
    /// Sampling steps reported in progress events. 0 from older Kuno (8 was used).
    #[serde(default)]
    pub steps: u32,
    pub fps: u32,
    /// Tested frame counts, a default for clients; any `frame_base + k * frame_step` is
    /// accepted (see below).
    pub frames: Vec<u32>,
    /// Frame counts the model accepts: `frame_base + k * frame_step`, k >= 0. Absent from
    /// older Kuno (only `frames` was accepted).
    #[serde(default)]
    pub frame_base: u32,
    #[serde(default)]
    pub frame_step: u32,
    /// "memory" when Kuno sets no size or duration limit and a request that does not fit
    /// fails with `image_gpu_memory_unavailable` or `image_host_memory_unavailable`;
    /// "advertised" (older Kuno) when `frames`, `max_pixels` and the dimension bounds are
    /// enforced.
    #[serde(default = "advertised")]
    pub limits: String,
    /// The tested largest width x height, a default for clients.
    pub max_pixels: u32,
    pub dimension_multiple: u32,
    pub min_dimension: u32,
    pub max_dimension: u32,
    pub audio: bool,
    pub output_mime_type: String,
}
