//! GLM 5.3 Flash on Kuno's own engine (`kuno-llm`, architecture glm5-next): a native text
//! model beside the Ollama names, served by the resident language worker that is this
//! executable (`kuno llm-worker <models> <pci> <context>`, `llm`), entered before any other
//! thread exists, with core dumps off, no swap and no writable filesystem. It speaks the
//! native text pipe (`native_protocol`): the gateway renders the chat
//! (`native_chat::render_glm`), the worker tokenizes, decodes and streams text; it writes
//! nothing else, so content never reaches a log.
//!
//! The model needs most of the B70 and ~90 GB of RAM (its experts), so the gateway clears
//! the other models before it runs and stops it when another model runs or after five idle
//! minutes. Between requests the worker keeps the sequence's state (in device memory, as
//! any decode does) and a saved point at the end of the last prompt: a conversation's next
//! request, which repeats that prompt, reads only what is new.
use std::{path::PathBuf, time::Duration};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::native_protocol as wire;

pub const IDLE: Duration = Duration::from_secs(300);

fn default_context() -> u32 {
    // (GLM's caches are reserved whole: the default stays modest.)
    wire::DEFAULT_CONTEXT
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// The name clients use (`kuno-` prefixed, like the other native model).
    pub model: String,
    /// The directory of the GGUF shards (as the service sees it).
    pub models: PathBuf,
    pub pci_address: String,
    /// Positions the worker holds (requests may ask for fewer with num_ctx).
    #[serde(default = "default_context")]
    pub context: u32,
    /// The vision encoder (mmproj GGUF), for pictures; none: text only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj: Option<PathBuf>,
    /// Also offer `<model>-funky`: the same loaded model, not exact: an expert its CPU would
    /// compute is left out when its weight is below this share of the token's chosen
    /// weights (faster, somewhat different text). None: not offered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub funky: Option<f32>,
}

impl Config {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.model.starts_with("kuno-")
            || self.model.len() > 128
            || !self
                .model
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_.:".contains(&b))
            || !self.models.is_absolute()
            || self.pci_address.len() != 12
            || !(2048..=wire::MAX_CONTEXT).contains(&self.context)
            || self.mmproj.as_ref().is_some_and(|p| !p.is_absolute())
            || self.funky.is_some_and(|s| !(s > 0.0 && s <= 1.0) || self.model.len() > 122)
        {
            return Err("glm_configuration_invalid");
        }
        Ok(())
    }

    pub fn launch(&self) -> Result<crate::native_text::Launch, &'static str> {
        let mut args: Vec<std::ffi::OsString> = vec!["llm-worker".into(), self.models.clone().into(), self.pci_address.clone().into(), self.context.to_string().into()];
        if let Some(p) = &self.mmproj {
            args.push(p.clone().into());
        }
        Ok(crate::native_text::Launch { executable: std::env::current_exe().map_err(|_| "executable_unavailable")?, args })
    }

    /// The shards' total size and a digest of the pinned shard list (or of their names and
    /// sizes), for the catalog.
    fn artifact(&self) -> (u64, String) {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        let mut size = 0u64;
        let mut names: Vec<(String, u64)> = std::fs::read_dir(&self.models)
            .into_iter()
            .flatten()
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().into_owned();
                let len = e.metadata().ok()?.len();
                name.ends_with(".gguf").then_some((name, len))
            })
            .collect();
        names.sort();
        match std::fs::read(self.models.join("PINS.txt")) {
            Ok(pins) => hash.update(&pins),
            Err(_) => {
                for (name, len) in &names {
                    hash.update(name.as_bytes());
                    hash.update(len.to_le_bytes());
                }
            }
        }
        for (_, len) in &names {
            size += len;
        }
        let digest = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        (size, digest)
    }

    /// The funky name, when offered.
    pub fn funky_name(&self) -> Option<String> {
        self.funky.map(|_| format!("{}-funky", self.model))
    }

    /// The skip a request for `name` runs with (0: the exact model).
    pub fn skip_for(&self, name: &str) -> f32 {
        match self.funky {
            Some(s) if self.funky_name().as_deref() == Some(name) => s,
            _ => 0.0,
        }
    }

    /// The catalog entry of `name` (the model's or its funky name).
    pub fn metadata_as(&self, name: &str) -> Value {
        let mut v = self.metadata();
        v["name"] = name.into();
        v["model"] = name.into();
        v
    }

    pub fn metadata(&self) -> Value {
        let (size, digest) = self.artifact();
        json!({"name":self.model,"model":self.model,"size":size,"digest":digest,
            "modified_at":"2026-11-24T00:00:00Z",
            "details":{"format":"gguf","family":"glm5next","families":["glm5next"],
                "parameter_size":"320B","quantization_level":"IQ3_XXS"},
            "kuno_backend":"rust-vulkan"})
    }

    pub fn show(&self) -> Value {
        json!({"license":"See model artifact license",
            "parameters":format!("temperature 1\ntop_p 0.95\ntop_k 40\nnum_ctx {}\nnum_predict 1024", self.context),
            "template":"{{ .Prompt }}","capabilities":if self.mmproj.is_some() { json!(["completion","thinking","tools","continuation","vision"]) } else { json!(["completion","thinking","tools","continuation"]) },
            "details":self.metadata()["details"],
            "model_info":{"general.architecture":"glm5next","glm5next.context_length":self.context},
            "kuno_backend":"rust-vulkan"})
    }
}
