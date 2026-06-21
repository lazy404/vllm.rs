use serde::Deserialize;
use std::path::Path;

/// Parsed from `nla_meta.yaml` placed alongside the AV/AR checkpoint.
///
/// nla_meta.yaml example:
/// ```yaml
/// injection_token_id: 151666
/// eot_token_id: 151645
/// injection_scale: 150.0
/// mse_scale: 100.0
/// av_prompt_template: "<|im_start|>activation {}<|im_end|>"
/// extract_layer: 15
/// ```
#[derive(Debug, Clone, Deserialize)]
pub struct NlaConfig {
    /// Token id that marks the injection site in the AR prompt.
    pub injection_token_id: u32,
    /// End-of-text token id (for stripping AV output).
    pub eot_token_id: u32,
    /// L2-norm target for the injected activation vector.
    #[serde(default = "default_injection_scale")]
    pub injection_scale: f32,
    /// Scale applied to MSE in the critic loss (from nla_inference.py).
    #[serde(default = "default_mse_scale")]
    pub mse_scale: f32,
    /// Jinja2-style prompt template for the AV inference call.
    pub av_prompt_template: Option<String>,
    /// Which transformer layer to extract activations from (0-indexed).
    pub extract_layer: usize,
}

fn default_injection_scale() -> f32 {
    150.0
}
fn default_mse_scale() -> f32 {
    100.0
}

impl NlaConfig {
    pub fn from_yaml<P: AsRef<Path>>(path: P) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let cfg: Self = serde_yaml::from_str(&text)?;
        Ok(cfg)
    }
}
