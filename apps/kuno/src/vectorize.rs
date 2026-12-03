//! Picture to SVG (`POST /kuno/v1/images/vectorize`) on Kuno's own engine. Each workflow is
//! one model with its recipe (`WORKFLOWS`); the configuration names the model file for each
//! workflow the host offers. The resident language worker (`kuno llm-worker <model.gguf>
//! <pci> <context>`, `llm`) loads the model (its vision encoder inside), prepares the picture
//! as the recipe does, encodes it and streams the SVG as it is written. Like the other native
//! models it holds the B70 alone (the gateway clears the others first) and is stopped when
//! another model runs or after five idle minutes. Nothing is logged or written: the picture
//! and the SVG live only in the request's memory and the worker's.
use std::{collections::BTreeMap, path::PathBuf, time::Duration};

use serde::{Deserialize, Serialize};

pub const IDLE: Duration = Duration::from_secs(300);

/// One vectorize workflow: a model and the recipe Kuno runs it with.
pub struct Workflow {
    pub id: &'static str,
    /// The fixed prompt (the image token widens to the picture's rows).
    pub prompt: &'static str,
    /// The model's square canvas (pixels): where the picture is placed.
    pub canvas: u32,
    /// Positions the worker holds (the prompt and the longest reply).
    pub context: u32,
    /// The reply's length limit and default (tokens).
    pub max_outputs: u32,
    pub default_outputs: u32,
    /// Where the picture lands on the canvas (`[x, y, width, height]`), from its header;
    /// errors for a picture the worker could not decode.
    pub content: fn(&[u8]) -> Result<[usize; 4], &'static str>,
}

fn unlimited_svg_content(picture: &[u8]) -> Result<[usize; 4], &'static str> {
    kuno_llm::svg_vision::picture_box(picture).map_err(|_| "vectorize_image_invalid")
}

/// Every workflow this Kuno can run (a host offers those it has a model for).
pub const WORKFLOWS: &[Workflow] = &[Workflow {
    // Baidu's Unlimited-SVG (`kuno svg-import` writes its model file): 1060 prompt tokens.
    id: kuno_protocol::UNLIMITED_SVG_WORKFLOW,
    prompt: "<image> SVG:",
    canvas: kuno_llm::svg_vision::SIDE as u32,
    context: 32768,
    max_outputs: 31_600,
    default_outputs: 30_000,
    content: unlimited_svg_content,
}];

pub fn workflow(id: &str) -> Option<&'static Workflow> {
    WORKFLOWS.iter().find(|w| w.id == id)
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Workflow id to its model.
    pub workflows: BTreeMap<String, Model>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    /// The model file (a GGUF; as the service sees it).
    pub model: PathBuf,
    pub pci_address: String,
}

impl Config {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.workflows.is_empty() {
            return Err("vectorize_configuration_invalid");
        }
        for (id, model) in &self.workflows {
            workflow(id).ok_or("unsupported_vectorize_workflow")?;
            model.validate()?;
        }
        Ok(())
    }

    /// The service-private directory a workflow's model directory is bound to (by position,
    /// as workflow ids hold `/`).
    pub fn mount(index: usize) -> String {
        format!("vectorize-{index}")
    }
}

impl Model {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.model.is_absolute() || self.model.file_name().is_none() || self.pci_address.len() != 12 {
            return Err("vectorize_configuration_invalid");
        }
        Ok(())
    }

    pub fn launch(&self, workflow: &Workflow) -> Result<crate::native_text::Launch, &'static str> {
        let args: Vec<std::ffi::OsString> = vec![
            "llm-worker".into(),
            self.model.clone().into(),
            self.pci_address.clone().into(),
            workflow.context.to_string().into(),
        ];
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

    fn model() -> Model {
        Model { model: "/m/unlimited-svg.gguf".into(), pci_address: "0000:2d:00.0".into() }
    }

    #[test]
    fn the_worker_gets_the_model_device_and_the_workflows_context() {
        let w = workflow("unlimited-svg/v1").unwrap();
        let l = model().launch(w).unwrap();
        assert_eq!(l.args, ["llm-worker", "/m/unlimited-svg.gguf", "0000:2d:00.0", "32768"].map(std::ffi::OsString::from));
    }

    #[test]
    fn only_known_workflows_with_valid_models_are_accepted() {
        let config = |id: &str, m: Model| Config { workflows: BTreeMap::from([(id.to_owned(), m)]) };
        assert_eq!(config("unlimited-svg/v1", model()).validate(), Ok(()));
        assert_eq!(config("other/v1", model()).validate(), Err("unsupported_vectorize_workflow"));
        assert!(config("unlimited-svg/v1", Model { model: "m.gguf".into(), ..model() }).validate().is_err());
        assert!(config("unlimited-svg/v1", Model { pci_address: "2d:00.0".into(), ..model() }).validate().is_err());
        assert!(Config::default().validate().is_err());
    }
}
