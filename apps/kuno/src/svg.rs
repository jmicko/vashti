//! Picture to SVG (Baidu's Unlimited-SVG, `POST /kuno/v1/images/vectorize`) on Kuno's own
//! engine: the resident language worker (`kuno llm-worker <model.gguf> <pci> <context>`,
//! `llm`) with the model `kuno svg-import` writes (its weights as published, its vision
//! encoder inside). The gateway sends the picture and the recipe's fixed prompt; the worker
//! prepares the picture as the recipe does, encodes it and streams the SVG as it is written.
//! Like the other native models it holds the B70 alone (the gateway clears the others first)
//! and is stopped when another model runs or after five idle minutes. Nothing is logged or
//! written: the picture and the SVG live only in the request's memory and the worker's.
use std::{path::PathBuf, time::Duration};

use serde::{Deserialize, Serialize};

pub const IDLE: Duration = Duration::from_secs(300);
/// The recipe's prompt (the image token widens to the picture's 1057 rows).
pub const PROMPT: &str = "<image> SVG:";
/// Positions the worker holds: the prompt's 1060 and the longest reply.
pub const CONTEXT: u32 = 32768;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// The GGUF `kuno svg-import` wrote (as the service sees it).
    pub model: PathBuf,
    pub pci_address: String,
}

impl Config {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.model.is_absolute() || self.pci_address.len() != 12 {
            return Err("vectorize_configuration_invalid");
        }
        Ok(())
    }

    pub fn launch(&self) -> Result<crate::native_text::Launch, &'static str> {
        let args: Vec<std::ffi::OsString> = vec!["llm-worker".into(), self.model.clone().into(), self.pci_address.clone().into(), CONTEXT.to_string().into()];
        Ok(crate::native_text::Launch { executable: std::env::current_exe().map_err(|_| "executable_unavailable")?, args })
    }

    /// Whether the model file is there (a GGUF).
    pub fn ready(&self) -> Result<(), &'static str> {
        let mut magic = [0u8; 4];
        std::fs::File::open(&self.model)
            .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut magic))
            .ok()
            .filter(|_| &magic == b"GGUF")
            .ok_or("vectorize_model_unavailable")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_worker_gets_the_model_device_and_context() {
        let c = Config { model: "/m/unlimited-svg.gguf".into(), pci_address: "0000:2d:00.0".into() };
        assert_eq!(c.validate(), Ok(()));
        let l = c.launch().unwrap();
        assert_eq!(l.args, ["llm-worker", "/m/unlimited-svg.gguf", "0000:2d:00.0", "32768"].map(std::ffi::OsString::from));
        assert!(Config { model: "m.gguf".into(), ..c.clone() }.validate().is_err());
        assert!(Config { pci_address: "2d:00.0".into(), ..c }.validate().is_err());
    }
}
