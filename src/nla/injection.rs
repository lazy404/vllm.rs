use anyhow::{bail, Result};
use candle_core::{DType, Tensor};

/// Normalize `vec` to have L2-norm == `target_norm`.
/// Returns a fresh Vec<f32>.
pub fn normalize_activation(vec: &[f32], target_norm: f32) -> Vec<f32> {
    let l2: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
    if l2 < 1e-9 {
        return vec.to_vec();
    }
    let scale = target_norm / l2;
    vec.iter().map(|x| x * scale).collect()
}

/// Build the full embedding tensor for an AR inference sequence, replacing the
/// row at `injection_pos` with a normalized activation vector.
///
/// `base_embeds`:  [seq_len, d_model]  — standard token embeddings for the
///                 already-tokenized AR prompt (float32).
/// `activation`:   [d_model] raw activation float32 values.
/// `injection_pos`: token index within this sequence where injection happens.
/// `injection_scale`: target L2-norm for the normalized activation.
///
/// Returns [seq_len, d_model] tensor in DType::F32 on the same device.
pub fn prepare_injected_embeds(
    base_embeds: &Tensor,
    activation: &[f32],
    injection_pos: usize,
    injection_scale: f32,
) -> Result<Tensor> {
    let (seq_len, d_model) = base_embeds.dims2()?;
    if injection_pos >= seq_len {
        bail!(
            "injection_pos {} >= seq_len {}",
            injection_pos,
            seq_len
        );
    }
    if activation.len() != d_model {
        bail!(
            "activation dim {} != d_model {}",
            activation.len(),
            d_model
        );
    }

    let device = base_embeds.device().clone();
    let mut flat = base_embeds
        .to_dtype(DType::F32)?
        .reshape((seq_len * d_model,))?
        .to_vec1::<f32>()?;

    let normed = normalize_activation(activation, injection_scale);
    let start = injection_pos * d_model;
    flat[start..start + d_model].copy_from_slice(&normed);

    let t = Tensor::from_vec(flat, (seq_len, d_model), &device)?;
    Ok(t)
}

/// Find the (first) position of `token_id` in `token_ids`.
/// Returns None if not found.
pub fn find_injection_pos(token_ids: &[u32], token_id: u32) -> Option<usize> {
    token_ids.iter().position(|&t| t == token_id)
}
