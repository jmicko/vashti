use serde::{Deserialize, Serialize};
use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    pub listen: SocketAddr,
    pub control_listen: SocketAddr,
    /// A literal local address avoids DNS changes, proxy environment variables,
    /// remote redirects, and arbitrary URL/path forwarding.
    pub upstream: SocketAddr,
    pub state_dir: PathBuf,
    /// Managed installs remain paused until the installer activates them. On
    /// subsequent boots this root-owned marker permits ordinary admission.
    pub activation_file: Option<PathBuf>,
    pub max_waiting: usize,
    pub queue_timeout_seconds: u64,
    /// Seconds a model stays protected after a reply that ends in a tool call (so the tool's
    /// answer finds it loaded); 0: no window.
    pub tool_window_seconds: u64,
    /// Seconds a reply Kuno forwards to Ollama may still run once a higher-priority request
    /// needs its GPU (it cannot be paused); then it ends with `kuno_preempted`.
    pub ollama_grace_seconds: u64,
    /// Zero disables the response-header deadline for long prompt processing.
    pub response_header_timeout_seconds: u64,
    /// Zero disables the response-body idle deadline for long inference.
    pub stream_idle_timeout_seconds: u64,
    pub managed: Option<crate::pool::PoolConfig>,
    pub image: Option<crate::image_runtime::ImageConfig>,
    /// Kuno's native text models (the first: its default). Written as one object while there
    /// is one, the form earlier versions read; a list for more.
    #[serde(with = "native_list")]
    pub native_text: Vec<crate::native_text::Config>,
    /// Speech (CPU). Without it, a ready audio collection in the image models directory
    /// is used.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioConfig>,
    /// GLM 5.3 Flash on Kuno's own engine (a native text model; needs the managed pool).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glm: Option<crate::glm::Config>,
    /// Models Kuno serves in Ollama's place (only those it matches or beats Ollama on; needs
    /// the managed pool).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ollama_takeover: Option<crate::ollama_models::Config>,
    /// Picture to SVG: a model for each vectorize workflow (Kuno's own engine; needs the
    /// managed pool).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vectorize: Option<crate::vectorize::Config>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioConfig {
    pub models: PathBuf,
    /// The GPU (PCI address such as `0000:04:00.0`) for the backbone and depth decoder;
    /// absent, or unusable at start (busy, too little memory), means the CPU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<String>,
}

/// A PCI address in the `dddd:bb:dd.f` form.
pub fn pci_address_valid(address: &str) -> bool {
    let b = address.as_bytes();
    b.len() == 12
        && b.iter().enumerate().all(|(i, c)| match i {
            4 | 7 => *c == b':',
            10 => *c == b'.',
            _ => c.is_ascii_hexdigit(),
        })
}

impl Default for Config {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:11433".parse().unwrap(),
            control_listen: "127.0.0.1:11432".parse().unwrap(),
            upstream: "127.0.0.1:11434".parse().unwrap(),
            state_dir: PathBuf::from("apps/kuno/data"),
            activation_file: None,
            max_waiting: 32,
            queue_timeout_seconds: 120,
            response_header_timeout_seconds: 0,
            stream_idle_timeout_seconds: 0,
            managed: None,
            image: None,
            native_text: Vec::new(),
            audio: None,
            glm: None,
            ollama_takeover: None,
            vectorize: None,
            tool_window_seconds: 5,
            ollama_grace_seconds: 10,
        }
    }
}

impl Config {
    pub fn read(path: &Path) -> Result<Self, &'static str> {
        let bytes = std::fs::read(path).map_err(|_| "configuration_read_failed")?;
        let config: Self = serde_json::from_slice(&bytes).map_err(|_| "configuration_invalid")?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.state_dir.as_os_str().is_empty() {
            return Err("state_directory_required");
        }
        if !self.upstream.ip().is_loopback() || !self.control_listen.ip().is_loopback() {
            return Err("upstream_and_control_must_be_loopback");
        }
        // Conservatively reject same-port setups even across address families.
        let ports = [
            self.listen.port(),
            self.control_listen.port(),
            self.upstream.port(),
        ];
        if ports.contains(&0)
            || ports[0] == ports[1]
            || ports[0] == ports[2]
            || ports[1] == ports[2]
        {
            return Err("ports_must_be_nonzero_and_distinct");
        }
        if let Some(audio) = &self.audio
            && (!audio.models.is_absolute()
                || audio
                    .models
                    .components()
                    .any(|c| c == std::path::Component::ParentDir)
                || audio.gpu.as_deref().is_some_and(|g| !pci_address_valid(g)))
        {
            return Err("audio_models_invalid");
        }
        if let Some(managed) = &self.managed {
            managed.validate(&ports)?;
        }
        for (i, native) in self.native_text.iter().enumerate() {
            native.validate()?;
            if self.managed.is_none() {
                return Err("native_text_requires_managed_pool");
            }
            if self.native_text[..i]
                .iter()
                .any(|n| n.model == native.model || n.settings == native.settings)
            {
                return Err("native_text_configuration_invalid");
            }
        }
        if let Some(glm) = &self.glm {
            glm.validate()?;
            if self.managed.is_none() {
                return Err("glm_requires_managed_pool");
            }
            if self.native_text.iter().any(|n| n.model == glm.model)
            {
                return Err("glm_configuration_invalid");
            }
        }
        if let Some(t) = &self.ollama_takeover {
            t.validate()?;
        }
        if let Some(vectorize) = &self.vectorize {
            vectorize.validate()?;
            if self.managed.is_none() {
                return Err("vectorize_requires_managed_pool");
            }
        }
        if let Some(image) = &self.image {
            image.validate()?;
            if self.managed.is_none() {
                return Err("image_requires_managed_pool");
            }
        }
        if self.max_waiting > 1024
            || self.queue_timeout_seconds == 0
            || [
                self.queue_timeout_seconds,
                self.response_header_timeout_seconds,
                self.stream_idle_timeout_seconds,
            ]
            .iter()
            .any(|&n| n > 86400)
        {
            return Err("invalid_admission_bounds");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inference_deadlines_default_to_disabled_but_explicit_values_survive_loading() {
        let new: Config = serde_json::from_str("{}").unwrap();
        assert_eq!(new.response_header_timeout_seconds, 0);
        assert_eq!(new.stream_idle_timeout_seconds, 0);
        new.validate().unwrap();
        let installed: Config = serde_json::from_str(
            r#"{"response_header_timeout_seconds":300,"stream_idle_timeout_seconds":600}"#,
        )
        .unwrap();
        installed.validate().unwrap();
        assert_eq!(installed.response_header_timeout_seconds, 300);
        assert_eq!(installed.stream_idle_timeout_seconds, 600);
    }

    #[test]
    fn only_inference_deadlines_allow_zero_and_all_timeouts_remain_bounded() {
        for (headers, idle) in [(0, 0), (0, 86400), (86400, 0), (86400, 86400)] {
            Config {
                response_header_timeout_seconds: headers,
                stream_idle_timeout_seconds: idle,
                ..Config::default()
            }
            .validate()
            .unwrap();
        }
        for config in [
            Config {
                queue_timeout_seconds: 0,
                ..Config::default()
            },
            Config {
                queue_timeout_seconds: 86401,
                ..Config::default()
            },
            Config {
                response_header_timeout_seconds: 86401,
                ..Config::default()
            },
            Config {
                stream_idle_timeout_seconds: 86401,
                ..Config::default()
            },
        ] {
            assert_eq!(config.validate(), Err("invalid_admission_bounds"));
        }
    }
}

/// `native_text`: absent or null (none), one object, or a list.
mod native_list {
    use crate::native_text::Config;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Form {
        One(Box<Config>),
        Many(Vec<Config>),
    }
    pub fn serialize<S: Serializer>(v: &[Config], s: S) -> Result<S::Ok, S::Error> {
        match v {
            [] => s.serialize_none(),
            [one] => one.serialize(s),
            many => many.serialize(s),
        }
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Config>, D::Error> {
        Ok(match Option::<Form>::deserialize(d)? {
            None => Vec::new(),
            Some(Form::One(c)) => vec![*c],
            Some(Form::Many(v)) => v,
        })
    }
}
