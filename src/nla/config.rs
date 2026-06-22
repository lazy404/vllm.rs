use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
struct RawTokens {
    injection_token_id: u32,
    injection_char: Option<String>,
    injection_left_neighbor_id: Option<u32>,
    injection_right_neighbor_id: Option<u32>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawExtraction {
    #[serde(default = "default_injection_scale")]
    injection_scale: f32,
    #[serde(default = "default_mse_scale")]
    mse_scale: f32,
}

#[derive(Debug, Clone, Deserialize)]
struct RawPromptTemplates {
    av: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawNlaConfig {
    tokens: RawTokens,
    extraction: RawExtraction,
    extraction_layer_index: usize,
    prompt_templates: Option<RawPromptTemplates>,
}

fn default_injection_scale() -> f32 {
    150.0
}
fn default_mse_scale() -> f32 {
    100.0
}

#[derive(Debug, Clone)]
pub struct NlaConfig {
    pub injection_token_id: u32,
    pub injection_char: Option<String>,
    pub injection_left_neighbor_id: Option<u32>,
    pub injection_right_neighbor_id: Option<u32>,
    pub injection_scale: f32,
    pub mse_scale: f32,
    pub av_prompt_template: Option<String>,
    pub extract_layer: usize,
}

impl NlaConfig {
    pub fn from_yaml<P: AsRef<Path>>(path: P) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let raw: RawNlaConfig = serde_yaml::from_str(&text)?;
        Ok(Self {
            injection_token_id: raw.tokens.injection_token_id,
            injection_char: raw.tokens.injection_char,
            injection_left_neighbor_id: raw.tokens.injection_left_neighbor_id,
            injection_right_neighbor_id: raw.tokens.injection_right_neighbor_id,
            injection_scale: raw.extraction.injection_scale,
            mse_scale: raw.extraction.mse_scale,
            av_prompt_template: raw.prompt_templates.and_then(|t| t.av),
            extract_layer: raw.extraction_layer_index,
        })
    }
}
