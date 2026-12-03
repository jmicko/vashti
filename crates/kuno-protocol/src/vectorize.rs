//! Picture to SVG (`POST /kuno/v1/images/vectorize`): Baidu's Unlimited-SVG on Kuno's own
//! engine. Kuno takes any sampling values the model can run; products choose their own
//! settings, limits and crops (Kuno reports where the picture sits on the model's canvas).
use serde::{Deserialize, Serialize};

pub const VECTORIZE_PATH: &str = "/kuno/v1/images/vectorize";
pub const UNLIMITED_SVG_WORKFLOW: &str = "unlimited-svg/v1";
/// The whole request (the picture as base64 within it).
pub const MAX_VECTORIZE_REQUEST_BYTES: usize = 48 * 1024 * 1024;
/// The picture's bytes at most (decoded), and its sides.
pub const MAX_VECTORIZE_IMAGE_BYTES: usize = 32 * 1024 * 1024;
pub const MAX_VECTORIZE_IMAGE_SIDE: u32 = 16384;
/// Tokens a reply may have at most (the context less the prompt's 1060), and by default
/// (Baidu's recipe).
pub const MAX_VECTORIZE_TOKENS: u32 = 31_600;
pub const DEFAULT_VECTORIZE_TOKENS: u32 = 30_000;
/// The model's canvas side (pixels): pictures are fitted into it, centered, padded with gray.
pub const VECTORIZE_CANVAS: u32 = 2048;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VectorizeRequest {
    pub workflow: String,
    /// PNG, JPEG, WebP, GIF or BMP, base64 (standard alphabet, padded).
    pub image: String,
    /// Decimal, 0..=9223372036854775807; absent: a fresh one (only sampling uses it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<String>,
    /// 0 (the default: Baidu's recipe) picks the most probable token each step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// (0, 1]; default 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// 0 (the default): no limit (the engine keeps the 64 most probable at most).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// [0, 1]; default 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    /// 1..=MAX_VECTORIZE_TOKENS; default DEFAULT_VECTORIZE_TOKENS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
}

impl VectorizeRequest {
    /// Checks everything but the picture (the gateway decodes it).
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.workflow != UNLIMITED_SVG_WORKFLOW {
            return Err("unsupported_vectorize_workflow");
        }
        if self.image.is_empty() || self.image.len() > MAX_VECTORIZE_REQUEST_BYTES {
            return Err("vectorize_image_invalid");
        }
        if let Some(seed) = &self.seed
            && (seed.is_empty() || seed.len() > 19 || !seed.bytes().all(|b| b.is_ascii_digit()) || seed.parse::<i64>().is_err())
        {
            return Err("vectorize_seed_invalid");
        }
        let in_range = |v: Option<f32>, lo: f32, hi: f32, open_lo: bool| v.is_none_or(|v| v.is_finite() && v <= hi && if open_lo { v > lo } else { v >= lo });
        if !in_range(self.temperature, 0.0, f32::MAX, false)
            || !in_range(self.top_p, 0.0, 1.0, true)
            || !in_range(self.min_p, 0.0, 1.0, false)
            || self.top_k.is_some_and(|k| k > i32::MAX as u32)
        {
            return Err("vectorize_sampling_invalid");
        }
        if self.max_tokens.is_some_and(|n| n == 0 || n > MAX_VECTORIZE_TOKENS) {
            return Err("vectorize_max_tokens_invalid");
        }
        Ok(())
    }
}

/// Where the picture sits on the canvas (canvas pixels): the SVG's drawing outside it is the
/// padding (the model draws it too, as gray). Its viewBox spans the canvas (Unlimited-SVG
/// writes `0 0 1024 1024`), so a client crops to `viewBox * content / canvas`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentBox {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// The `vectorize` section of `/kuno/v1/capabilities` (absent on Kuno without it).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VectorizeCapabilities {
    pub api_version: u32,
    pub access: String,
    /// `ready`, `unavailable` (with `reason`), or `disabled`.
    pub state: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub path: String,
    pub workflows: Vec<String>,
    pub canvas: u32,
    /// The reply's length limit (the request's `max_tokens` at most), and its default.
    pub max_outputs: u32,
    pub default_outputs: u32,
    pub max_request_bytes: usize,
    pub max_image_bytes: usize,
    pub max_image_side: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> VectorizeRequest {
        VectorizeRequest {
            workflow: UNLIMITED_SVG_WORKFLOW.into(),
            image: "iVBORw0KGgo=".into(),
            seed: None,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            max_tokens: None,
        }
    }

    #[test]
    fn any_runnable_sampling_is_accepted() {
        let mut r = request();
        assert_eq!(r.validate(), Ok(()));
        r.temperature = Some(7.5);
        r.top_p = Some(1.0);
        r.min_p = Some(0.0);
        r.top_k = Some(1);
        r.max_tokens = Some(MAX_VECTORIZE_TOKENS);
        r.seed = Some("9223372036854775807".into());
        assert_eq!(r.validate(), Ok(()));
    }

    #[test]
    fn values_the_model_cannot_run_are_refused() {
        for (f, code) in [
            (Box::new(|r: &mut VectorizeRequest| r.workflow = "x".into()) as Box<dyn Fn(&mut VectorizeRequest)>, "unsupported_vectorize_workflow"),
            (Box::new(|r: &mut VectorizeRequest| r.temperature = Some(-0.1)), "vectorize_sampling_invalid"),
            (Box::new(|r: &mut VectorizeRequest| r.temperature = Some(f32::NAN)), "vectorize_sampling_invalid"),
            (Box::new(|r: &mut VectorizeRequest| r.top_p = Some(0.0)), "vectorize_sampling_invalid"),
            (Box::new(|r: &mut VectorizeRequest| r.min_p = Some(1.5)), "vectorize_sampling_invalid"),
            (Box::new(|r: &mut VectorizeRequest| r.max_tokens = Some(0)), "vectorize_max_tokens_invalid"),
            (Box::new(|r: &mut VectorizeRequest| r.max_tokens = Some(MAX_VECTORIZE_TOKENS + 1)), "vectorize_max_tokens_invalid"),
            (Box::new(|r: &mut VectorizeRequest| r.seed = Some("9223372036854775808".into())), "vectorize_seed_invalid"),
            (Box::new(|r: &mut VectorizeRequest| r.seed = Some("-1".into())), "vectorize_seed_invalid"),
            (Box::new(|r: &mut VectorizeRequest| r.image = String::new()), "vectorize_image_invalid"),
        ] {
            let mut r = request();
            f(&mut r);
            assert_eq!(r.validate(), Err(code));
        }
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let v = serde_json::json!({"workflow": UNLIMITED_SVG_WORKFLOW, "image": "AA==", "steps": 4});
        assert!(serde_json::from_value::<VectorizeRequest>(v).is_err());
    }
}
