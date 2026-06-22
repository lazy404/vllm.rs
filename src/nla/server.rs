use axum::{extract::State, Json};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::core::engine::{LLMEngine, RequestType};
use crate::nla::injection::{find_injection_pos, prepare_injected_embeds};
use crate::server::ServerData;

// ── Extract ───────────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct ExtractRequest {
    pub text: String,
    pub extract_layer: usize,
}

#[derive(Debug, Serialize)]
pub struct ExtractResponse {
    pub token_ids: Vec<u32>,
    /// Per-token hidden-state vectors [num_tokens][d_model].
    pub hidden_states: Vec<Vec<f32>>,
    pub num_tokens: usize,
    pub d_model: usize,
}

/// POST /nla/extract
pub async fn extract(
    State(data): State<Arc<ServerData>>,
    Json(req): Json<ExtractRequest>,
) -> axum::response::Response {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;

    let mut engine = data.engine.write();
    match engine.extract_nla_hidden(&req.text, req.extract_layer) {
        Ok((token_ids, hidden_states)) => {
            let num_tokens = token_ids.len();
            let d_model = hidden_states.first().map(|v| v.len()).unwrap_or(0);
            Json(ExtractResponse { token_ids, hidden_states, num_tokens, d_model }).into_response()
        }
        Err(e) => (StatusCode::INTERNAL_SERVER_ERROR, format!("NLA extract failed: {e:?}"))
            .into_response(),
    }
}

// ── Verbalize ─────────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
pub struct VerbalizeRequest {
    /// Raw activation vector [d_model] — will be L2-normalized to injection_scale.
    pub hidden_state: Vec<f32>,
    /// Override the injection_scale from nla_meta.yaml (optional).
    pub injection_scale: Option<f32>,
    /// Max tokens to generate.
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    /// Sampling temperature.
    #[serde(default = "default_temperature")]
    pub temperature: f32,
}

fn default_max_tokens() -> usize {
    200
}
fn default_temperature() -> f32 {
    1.0
}

#[derive(Debug, Serialize)]
pub struct VerbalizeResponse {
    pub text: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
}

/// POST /nla/verbalize
///
/// Inject a hidden-state vector into the AV model's prompt and generate text.
/// Requires `--nla-av-model` to be set when starting the server.
pub async fn verbalize(
    State(data): State<Arc<ServerData>>,
    Json(req): Json<VerbalizeRequest>,
) -> axum::response::Response {
    use axum::http::StatusCode;
    use axum::response::IntoResponse;

    let (av_engine, nla_cfg) = match (&data.nla_av_engine, &data.nla_config) {
        (Some(e), Some(c)) => (e, c),
        _ => {
            return (
                StatusCode::NOT_IMPLEMENTED,
                "AV model not loaded — start server with --nla-av-model <path>",
            )
                .into_response();
        }
    };

    let injection_scale = req.injection_scale.unwrap_or(nla_cfg.injection_scale);

    // ── Build the AV prompt ──────────────────────────────────────────────────
    let prompt_text = match &nla_cfg.av_prompt_template {
        Some(tmpl) => tmpl.replace("{}", "\u{f8ff}"), // use placeholder char temporarily
        None => format!("<|im_start|>user\nActivation: \u{f8ff}<|im_end|>\n<|im_start|>assistant\n"),
    };

    // Tokenize with the AV engine's tokenizer, apply chat template if needed.
    let token_ids: Vec<u32> = {
        let engine = av_engine.read();
        match engine.tokenizer.encode_fast(prompt_text.as_str(), true) {
            Ok(enc) => enc.get_ids().to_vec(),
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Tokenization failed: {e:?}"),
                )
                    .into_response();
            }
        }
    };

    let injection_pos = match find_injection_pos(&token_ids, nla_cfg.injection_token_id) {
        Some(p) => p,
        None => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!(
                    "Injection token id {} not found in AV prompt. \
                     Check av_prompt_template and injection_token_id in nla_meta.yaml.",
                    nla_cfg.injection_token_id
                ),
            )
                .into_response();
        }
    };

    // ── Build injected embeds ────────────────────────────────────────────────
    let base_embeds = {
        let engine = av_engine.read();
        match engine.embed_tokens_for_nla(&token_ids) {
            Ok(t) => t,
            Err(e) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, format!("embed_tokens failed: {e:?}"))
                    .into_response();
            }
        }
    };

    let injected = match prepare_injected_embeds(
        &base_embeds,
        &req.hidden_state,
        injection_pos,
        injection_scale,
    ) {
        Ok(t) => t,
        Err(e) => {
            return (StatusCode::INTERNAL_SERVER_ERROR, format!("injection failed: {e:?}"))
                .into_response();
        }
    };

    // ── Submit generation request ────────────────────────────────────────────
    use crate::utils::config::SamplingParams;
    let params = SamplingParams {
        max_tokens: Some(req.max_tokens),
        temperature: Some(req.temperature),
        ..SamplingParams::default()
    };

    let (seq_id, prompt_length, rx) = {
        let mut engine = av_engine.write();
        match engine.add_request_pretokenized(
            &params,
            &prompt_text,
            token_ids,
            RequestType::Completion,
            &None,
            -1,
        ) {
            Ok(triple) => triple,
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Failed to add request: {e:?}"),
                )
                    .into_response();
            }
        }
    };

    // Register injected embeds while we still control the sequence lifecycle.
    // The engine's background loop can't run prefill until it acquires its own
    // write lock — which happens after we release ours above.
    av_engine.read().register_nla_embeds_for_seq(seq_id, injected);

    // ── Collect output ───────────────────────────────────────────────────────
    let tokenizer = {
        let engine = av_engine.read();
        Arc::new(engine.tokenizer.clone())
    };

    match LLMEngine::collect_sync_results(vec![(seq_id, prompt_length, rx)], tokenizer, None).await
    {
        Ok(mut results) => {
            if let Some(out) = results.pop() {
                Json(VerbalizeResponse {
                    text: out.decode_output,
                    prompt_tokens: out.prompt_length,
                    generated_tokens: out.decoded_length,
                })
                .into_response()
            } else {
                (StatusCode::INTERNAL_SERVER_ERROR, "No output produced").into_response()
            }
        }
        Err(e) => {
            (StatusCode::INTERNAL_SERVER_ERROR, format!("Generation failed: {e:?}")).into_response()
        }
    }
}
