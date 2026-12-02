//! Models Kuno takes over from Ollama: named in the configuration (only those matching or
//! beating Ollama), found in Ollama's models directory (manifest -> model, template, params
//! blob) and served by Kuno's language worker with the model's own chat template.
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Ollama's models directory (manifests/, blobs/) as the service sees it.
    pub models_dir: PathBuf,
    /// The Ollama model names Kuno serves (e.g. "hf.co/bartowski/Llama-3.1-8B-Ultra-Instruct-GGUF:Q8_0").
    pub models: Vec<String>,
    pub pci_address: String,
    /// Positions each worker holds at most (and at most the model's trained context; its
    /// caches grow with the conversation).
    #[serde(default = "default_context")]
    pub context: u32,
}

fn default_context() -> u32 {
    crate::native_protocol::MAX_CONTEXT
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        if !self.models_dir.is_absolute() || self.pci_address.len() != 12 || self.models.len() > 64 || !(2048..=crate::native_protocol::MAX_CONTEXT).contains(&self.context) {
            return Err("ollama_takeover_configuration_invalid");
        }
        Ok(())
    }
}

/// One taken-over model.
pub struct Model {
    pub name: String,
    pub blob: PathBuf,
    pub template: crate::chat_template::ChatTemplate,
    /// Kuno's tool template for its family when its own has none (see `template_for`).
    pub tool_template: Option<crate::chat_template::ChatTemplate>,
    pub size: u64,
    pub digest: String,
    pub pci_address: String,
    pub context: u32,
}

/// Ollama's manifest path for a name: `[registry/][namespace/]model[:tag]`.
fn manifest_path(dir: &Path, name: &str) -> Result<PathBuf> {
    if name.is_empty() || name.len() > 256 || name.contains("..") || name.starts_with('/') || name.chars().any(|c| c.is_control() || c == '\\') {
        return Err("ollama_model_name_invalid");
    }
    let (path, tag) = match name.rsplit_once(':') {
        Some((p, t)) if !t.contains('/') => (p, t),
        _ => (name, "latest"),
    };
    let parts: Vec<&str> = path.split('/').collect();
    let full: Vec<&str> = match parts.len() {
        1 => vec!["registry.ollama.ai", "library", parts[0]],
        2 => vec!["registry.ollama.ai", parts[0], parts[1]],
        _ => parts,
    };
    let mut p = dir.join("manifests");
    for s in full {
        p.push(s);
    }
    p.push(tag);
    Ok(p)
}

fn blob(dir: &Path, digest: &str) -> Result<PathBuf> {
    let d = digest.strip_prefix("sha256:").ok_or("ollama_manifest_invalid")?;
    if d.len() != 64 || !d.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("ollama_manifest_invalid");
    }
    Ok(dir.join("blobs").join(format!("sha256-{d}")))
}

/// The GGUF's architecture, tokenizer and trained context (header keys only).
fn gguf_kind(path: &Path) -> Result<(String, String, Option<u32>)> {
    let file = kuno_text::GgufFile::open(path, kuno_text::GgufLimits::default()).map_err(|_| "ollama_model_unreadable")?;
    let text = |k: &str| match file.metadata().get(k) {
        Some(kuno_text::MetadataValue::String(s)) => s.clone(),
        _ => String::new(),
    };
    let arch = text("general.architecture");
    let trained = file.metadata().get(&format!("{arch}.context_length")).and_then(kuno_text::MetadataValue::as_u64).map(|v| v.min(u32::MAX as u64) as u32);
    Ok((arch, text("tokenizer.ggml.pre"), trained))
}

/// Whether Kuno's engine serves a model of this architecture and tokenizer.
fn served(arch: &str, pre: &str) -> bool {
    arch == "llama" && matches!(pre, "llama-bpe" | "tekken")
}

/// Loads the configured models (a model that is missing or unsupported is skipped, its name
/// with the reason returned beside: it stays Ollama's).
pub fn load(config: &Config) -> (Vec<Model>, Vec<(String, &'static str)>) {
    let mut models = Vec::new();
    let mut skipped = Vec::new();
    for name in &config.models {
        match load_one(config, name) {
            Ok(m) => models.push(m),
            Err(code) => skipped.push((name.clone(), code)),
        }
    }
    (models, skipped)
}

fn load_one(config: &Config, name: &str) -> Result<Model> {
    let dir = &config.models_dir;
    let manifest: Value = serde_json::from_slice(&std::fs::read(manifest_path(dir, name)?).map_err(|_| "ollama_model_missing")?).map_err(|_| "ollama_manifest_invalid")?;
    let layers = manifest.get("layers").and_then(Value::as_array).ok_or("ollama_manifest_invalid")?;
    let layer = |kind: &str| layers.iter().find(|l| l.get("mediaType").and_then(Value::as_str) == Some(kind));
    let model = layer("application/vnd.ollama.image.model").ok_or("ollama_manifest_invalid")?;
    let digest = model.get("digest").and_then(Value::as_str).ok_or("ollama_manifest_invalid")?;
    let path = blob(dir, digest)?;
    // Adapters, projectors (vision) or a system prompt layer: Ollama features Kuno lacks.
    if layers.iter().any(|l| {
        matches!(l.get("mediaType").and_then(Value::as_str), Some("application/vnd.ollama.image.adapter" | "application/vnd.ollama.image.projector" | "application/vnd.ollama.image.system" | "application/vnd.ollama.image.messages"))
    }) {
        return Err("ollama_model_feature_unsupported");
    }
    let (arch, pre, trained) = gguf_kind(&path)?;
    if !served(&arch, &pre) {
        return Err("ollama_model_architecture_unsupported");
    }
    // The model's own template (Ollama's manifest templates and parameters are not used:
    // Kuno renders what the model's authors ship, and runs without Ollama's files).
    let file = kuno_text::GgufFile::open(&path, kuno_text::GgufLimits::default()).map_err(|_| "ollama_model_unreadable")?;
    let template = crate::chat_template::ChatTemplate::from_gguf(&file)?.ok_or("chat_template_missing")?;
    // (Kuno's family tool template before the model's own: chosen for answer quality.)
    let tool_template = crate::chat_template::ChatTemplate::family_tools(&file)?;
    drop(file);
    Ok(Model {
        name: name.to_string(),
        size: model.get("size").and_then(Value::as_u64).unwrap_or(0),
        digest: digest.trim_start_matches("sha256:").to_string(),
        blob: path,
        template,
        tool_template,
        pci_address: config.pci_address.clone(),
        context: match trained {
            Some(t) if t >= 2048 => config.context.min(t),
            _ => config.context,
        },
    })
}

impl Model {
    /// The template for a request: with tools Kuno's for its family when there is one (the
    /// model's vocabulary has its tool tokens), else the model's own.
    pub fn template_for(&self, tools: bool) -> &crate::chat_template::ChatTemplate {
        match (&self.tool_template, tools) {
            (Some(t), true) => t,
            _ => &self.template,
        }
    }
    fn supports_tools(&self) -> bool {
        self.template.supports_tools() || self.tool_template.is_some()
    }
    pub fn launch(&self) -> Result<crate::native_text::Launch> {
        Ok(crate::native_text::Launch {
            executable: std::env::current_exe().map_err(|_| "executable_unavailable")?,
            args: vec!["llm-worker".into(), self.blob.clone().into(), self.pci_address.clone().into(), self.context.to_string().into()],
        })
    }
    /// The catalog entry (`/api/tags` form), as Ollama lists it.
    pub fn metadata(&self) -> Value {
        json!({"name": self.name, "model": self.name, "size": self.size, "digest": self.digest,
            "details": {"format": "gguf", "family": "llama", "families": ["llama"]}, "kuno_backend": "rust-intel"})
    }
    pub fn show(&self) -> Value {
        // (Kuno continues a trailing assistant reply for these models, as for its own.)
        let capabilities = if self.supports_tools() {
            json!(["completion", "tools", "continuation"])
        } else {
            json!(["completion", "continuation"])
        };
        json!({"parameters": "", "capabilities": capabilities,
            "details": self.metadata()["details"], "kuno_backend": "rust-intel"})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_map_to_ollama_manifest_paths() {
        let d = Path::new("/m");
        assert_eq!(manifest_path(d, "llama3").unwrap(), Path::new("/m/manifests/registry.ollama.ai/library/llama3/latest"));
        assert_eq!(manifest_path(d, "qwen2.5:32b").unwrap(), Path::new("/m/manifests/registry.ollama.ai/library/qwen2.5/32b"));
        assert_eq!(manifest_path(d, "hf.co/bartowski/X-GGUF:Q8_0").unwrap(), Path::new("/m/manifests/hf.co/bartowski/X-GGUF/Q8_0"));
        assert!(manifest_path(d, "../etc").is_err());
    }
}
