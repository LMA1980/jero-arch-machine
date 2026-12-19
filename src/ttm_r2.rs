//! Upstream `granite-tsfm` adaptive multi-level `TinyTimeMixerForPrediction` (`TTM-R2`)
//! hydration, sidecar `config.json` parsing, and forward execution.
//!
//! Handles checkpoints whose `SafeTensors` header contains only `{"format":"pt"}` using tensor
//! shape inference (`backbone.encoder.mlp_mixer_encoder.mixers.{lvl}.mixer_layers.{l}.*`,
//! `decoder.adapter`, `decoder.decoder_block.mixers.{l}.*`, `head.base_forecast_block`), plus
//! optional sidecar `HuggingFace` `config.json` hydration via [`apply_config_json`].

use jero_core::{K3Error, ModelMetadata, ModelWeights};

use crate::common::{
    bounds_err, checked_mul, layernorm_seq, mismatch_err, project_mat_seq, softmax_inplace,
    validate_finite_slice,
};
use crate::kernels_compat::{gelu_inplace_f32, layernorm_f32};
use crate::ttm::TtmRecipe;

const R2_PROBE_TENSOR: &str =
    "backbone.encoder.mlp_mixer_encoder.mixers.0.mixer_layers.0.patch_mixer.mlp.fc1.weight";
const R2_PATCHER_W: &str = "backbone.encoder.patcher.weight";
const R2_PATCHER_B: &str = "backbone.encoder.patcher.bias";
const R2_DECODER_ADAPTER_W: &str = "decoder.adapter.weight";
const R2_DECODER_ADAPTER_B: &str = "decoder.adapter.bias";
const R2_HEAD_W: &str = "head.base_forecast_block.weight";
const R2_HEAD_B: &str = "head.base_forecast_block.bias";

/// Returns `true` when `metadata` contains adaptive multi-level `TTM-R2` tensors.
#[must_use]
pub(crate) fn is_r2_metadata(metadata: &ModelMetadata) -> bool {
    metadata
        .tensors()
        .iter()
        .any(|d| d.name() == R2_PROBE_TENSOR)
}

/// Returns `true` when `weights` contains adaptive multi-level `TTM-R2` tensors.
#[must_use]
pub(crate) fn is_r2_weights(weights: &dyn ModelWeights) -> bool {
    weights.contains_tensor(R2_PROBE_TENSOR)
}

fn find_json_value<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let needle = format!("\"{key}\"");
    let mut search = json;
    while let Some(pos) = search.find(&needle) {
        let after_key = search[pos + needle.len()..].trim_start();
        if let Some(after_colon) = after_key.strip_prefix(':') {
            return Some(after_colon.trim_start());
        }
        search = &search[pos + needle.len()..];
    }
    None
}

fn parse_json_token(raw: &str) -> &str {
    let end = raw
        .find([',', '}', ']', '\n', '\r', ' ', '\t'])
        .unwrap_or(raw.len());
    &raw[..end]
}

fn json_usize(json: &str, key: &str) -> Option<usize> {
    let val = parse_json_token(find_json_value(json, key)?);
    val.parse::<usize>().ok().filter(|&v| v > 0)
}

fn json_usize_allow_zero(json: &str, key: &str) -> Option<usize> {
    let val = parse_json_token(find_json_value(json, key)?);
    val.parse::<usize>().ok()
}

fn json_f32(json: &str, key: &str) -> Option<f32> {
    let val = parse_json_token(find_json_value(json, key)?);
    val.parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
}

fn json_bool(json: &str, key: &str) -> Option<bool> {
    let val = parse_json_token(find_json_value(json, key)?);
    match val {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

fn json_str<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let rest = find_json_value(json, key)?.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(&rest[..end])
}

/// Applies `HuggingFace` sidecar `config.json` fields to a [`TtmRecipe`].
pub(crate) fn apply_config_json(recipe: &mut TtmRecipe, json: &str) {
    if let Some(v) = json_usize(json, "context_length") {
        recipe.context_length = v;
    }
    if let Some(v) = json_usize(json, "patch_length") {
        recipe.patch_length = v;
    }
    if let Some(v) = json_usize(json, "prediction_length") {
        recipe.forecast_length = v;
    }
    if let Some(v) = json_usize(json, "num_input_channels") {
        recipe.num_channels = v;
    }
    if let Some(v) = json_usize(json, "num_layers") {
        recipe.num_mixer_layers = v;
    }
    if let Some(v) = json_usize(json, "d_model") {
        recipe.d_model = v;
    }
    if let Some(v) = json_usize_allow_zero(json, "adaptive_patching_levels") {
        recipe.adaptive_patching_levels = v;
    }
    if let Some(v) = json_usize(json, "expansion_factor") {
        recipe.expansion_factor = v;
    }
    if let Some(v) = json_usize(json, "decoder_d_model") {
        recipe.decoder_d_model = v;
    }
    if let Some(v) = json_usize_allow_zero(json, "decoder_num_layers") {
        recipe.decoder_num_layers = v;
    }
    if let Some(v) = json_bool(json, "gated_attn") {
        recipe.gated_attn = v;
    }
    if let Some(v) = json_bool(json, "use_decoder") {
        recipe.use_decoder = v;
    }
    if let Some(eps) = json_f32(json, "norm_eps") {
        recipe.norm_eps = eps;
    }
    if let Some(s) = json_str(json, "scaling") {
        recipe.use_std_scaling = s == "std";
    }
    if recipe.d_model > 0 {
        let n_patches = recipe.num_patches().max(1);
        recipe.time_hidden_dim = n_patches.saturating_mul(recipe.expansion_factor.max(1));
        recipe.channel_hidden_dim = recipe
            .d_model
            .saturating_mul(recipe.expansion_factor.max(1));
    }
}

/// Infers adaptive `TTM-R2` geometry directly from tensor descriptors in `metadata` when no
/// sidecar `config.json` is provided (e.g., `SafeTensors` files with `{"format":"pt"}`).
pub(crate) fn hydrate_r2_from_metadata(recipe: &mut TtmRecipe, metadata: &ModelMetadata) {
    let find = |name: &str| metadata.tensors().iter().find(|d| d.name() == name);

    if let Some(patcher) = find(R2_PATCHER_W)
        && patcher.shape().len() == 2
    {
        // HF Linear weight shape is [out_features=d_model, in_features=patch_length].
        recipe.d_model = patcher.shape()[0].max(1);
        recipe.patch_length = patcher.shape()[1].max(1);
    }

    let mut max_level = 0_usize;
    let mut max_layer = 0_usize;
    let mut max_dec_layer = 0_usize;
    let mut has_dec_layer = false;
    for desc in metadata.tensors() {
        let name = desc.name();
        if let Some(rest) = name.strip_prefix("backbone.encoder.mlp_mixer_encoder.mixers.") {
            let mut parts = rest.split('.');
            if let Some(lvl) = parts.next().and_then(|s| s.parse::<usize>().ok()) {
                max_level = max_level.max(lvl);
                if parts.next() == Some("mixer_layers")
                    && let Some(l) = parts.next().and_then(|s| s.parse::<usize>().ok())
                {
                    max_layer = max_layer.max(l);
                }
            }
        } else if let Some(rest) = name.strip_prefix("decoder.decoder_block.mixers.")
            && let Some(l) = rest.split('.').next().and_then(|s| s.parse::<usize>().ok())
        {
            has_dec_layer = true;
            max_dec_layer = max_dec_layer.max(l);
        }
    }
    recipe.adaptive_patching_levels = max_level + 1;
    recipe.num_mixer_layers = max_layer + 1;
    recipe.gated_attn = find(
        "backbone.encoder.mlp_mixer_encoder.mixers.0.mixer_layers.0.feature_mixer.gating_block.attn_layer.weight",
    )
    .is_some();

    if let Some(fc1) = find(
        "backbone.encoder.mlp_mixer_encoder.mixers.0.mixer_layers.0.feature_mixer.mlp.fc1.weight",
    ) && fc1.shape().len() == 2
        && fc1.shape()[1] > 0
    {
        recipe.expansion_factor = (fc1.shape()[0] / fc1.shape()[1]).max(1);
    }

    if let Some(adapter) = find(R2_DECODER_ADAPTER_W)
        && adapter.shape().len() == 2
    {
        recipe.use_decoder = true;
        recipe.decoder_d_model = adapter.shape()[0].max(1);
        recipe.decoder_num_layers = if has_dec_layer { max_dec_layer + 1 } else { 0 };
    } else {
        recipe.use_decoder = false;
        recipe.decoder_d_model = recipe.d_model;
        recipe.decoder_num_layers = 0;
    }

    if let Some(head) = find(R2_HEAD_W)
        && head.shape().len() == 2
    {
        recipe.forecast_length = head.shape()[0].max(1);
        let flat_in = head.shape()[1];
        let eff_d = if recipe.use_decoder {
            recipe.decoder_d_model.max(1)
        } else {
            recipe.d_model.max(1)
        };
        if flat_in >= eff_d && flat_in % eff_d == 0 {
            let n_patches = flat_in / eff_d;
            recipe.context_length = n_patches.saturating_mul(recipe.patch_length);
        }
    }

    recipe.num_channels = 1;
    recipe.use_std_scaling = true;
    let n_patches = recipe.num_patches().max(1);
    recipe.time_hidden_dim = n_patches.saturating_mul(recipe.expansion_factor.max(1));
    recipe.channel_hidden_dim = recipe
        .d_model
        .saturating_mul(recipe.expansion_factor.max(1));
}

fn require_r2_1d(
    weights: &dyn ModelWeights,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, K3Error> {
    let view = weights.tensor(name)?;
    if view.num_elements() != expected_len {
        return Err(bounds_err(
            name,
            expected_len,
            view.num_elements(),
            format!(
                "TTM-R2 tensor '{name}' expected {expected_len} elements, got {}",
                view.num_elements()
            ),
        ));
    }
    crate::common::dequantize_all_finite(&view, name)
}

#[expect(
    clippy::too_many_arguments,
    reason = "applies HF linear weight+bias projection with explicit matrix dimensions"
)]
fn apply_linear_hf_rows(
    weights: &dyn ModelWeights,
    w_name: &str,
    b_name: &str,
    inp: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    out: &mut [f32],
) -> Result<(), K3Error> {
    let w_view = weights.tensor(w_name)?;
    let w_shape = w_view.shape();
    if w_shape.len() != 2 || w_shape[0] != out_dim || w_shape[1] != in_dim {
        return Err(bounds_err(
            w_name,
            out_dim.saturating_mul(in_dim),
            w_view.num_elements(),
            format!("TTM-R2 '{w_name}' expected shape [{out_dim}, {in_dim}], got {w_shape:?}"),
        ));
    }
    let bias = require_r2_1d(weights, b_name, out_dim)?;
    project_mat_seq(out, &w_view, inp, rows, out_dim, Some(&bias))
}

fn apply_gated_attn_rows(
    weights: &dyn ModelWeights,
    prefix: &str,
    buf: &mut [f32],
    rows: usize,
    dim: usize,
    gate_buf: &mut [f32],
) -> Result<(), K3Error> {
    let w_name = format!("{prefix}.gating_block.attn_layer.weight");
    let b_name = format!("{prefix}.gating_block.attn_layer.bias");
    apply_linear_hf_rows(weights, &w_name, &b_name, buf, rows, dim, dim, gate_buf)?;
    for r in 0..rows {
        let g_row = &mut gate_buf[r * dim..(r + 1) * dim];
        softmax_inplace(g_row)?;
        let dst = &mut buf[r * dim..(r + 1) * dim];
        for (x, &g) in dst.iter_mut().zip(g_row.iter()) {
            *x *= g;
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "executes one TinyTimeMixerLayer (patch_mixer + feature_mixer) for one channel"
)]
fn run_r2_mixer_layer(
    weights: &dyn ModelWeights,
    prefix: &str,
    hidden: &mut [f32],
    n_patches: usize,
    d_model: usize,
    expansion: usize,
    gated_attn: bool,
    norm_eps: f32,
) -> Result<(), K3Error> {
    let total = checked_mul("ttm_r2_hidden", n_patches, d_model)?;

    // 1. PatchMixerBlock: LayerNorm(d) -> transpose [d, p] -> MLP(p) -> gated_attn(p) -> transpose + residual.
    let pm_prefix = format!("{prefix}.patch_mixer");
    let pm_norm_weight = require_r2_1d(weights, &format!("{pm_prefix}.norm.norm.weight"), d_model)?;
    let pm_norm_bias = require_r2_1d(weights, &format!("{pm_prefix}.norm.norm.bias"), d_model)?;
    let mut normed = vec![0.0_f32; total];
    layernorm_seq(
        &mut normed,
        hidden,
        n_patches,
        d_model,
        &pm_norm_weight,
        &pm_norm_bias,
        norm_eps,
    )?;

    let mut transposed = vec![0.0_f32; total];
    for p in 0..n_patches {
        for d in 0..d_model {
            transposed[d * n_patches + p] = normed[p * d_model + d];
        }
    }
    let pm_hidden_dim = checked_mul("ttm_r2_pm_hid", n_patches, expansion)?;
    let mut pm_fc1_out = vec![0.0_f32; checked_mul("ttm_r2_pm_mid", d_model, pm_hidden_dim)?];
    apply_linear_hf_rows(
        weights,
        &format!("{pm_prefix}.mlp.fc1.weight"),
        &format!("{pm_prefix}.mlp.fc1.bias"),
        &transposed,
        d_model,
        n_patches,
        pm_hidden_dim,
        &mut pm_fc1_out,
    )?;
    gelu_inplace_f32(&mut pm_fc1_out)?;
    let mut pm_out_t = vec![0.0_f32; total];
    apply_linear_hf_rows(
        weights,
        &format!("{pm_prefix}.mlp.fc2.weight"),
        &format!("{pm_prefix}.mlp.fc2.bias"),
        &pm_fc1_out,
        d_model,
        pm_hidden_dim,
        n_patches,
        &mut pm_out_t,
    )?;
    if gated_attn {
        let mut gate_buf = vec![0.0_f32; total];
        apply_gated_attn_rows(
            weights,
            &pm_prefix,
            &mut pm_out_t,
            d_model,
            n_patches,
            &mut gate_buf,
        )?;
    }
    for p in 0..n_patches {
        for d in 0..d_model {
            hidden[p * d_model + d] += pm_out_t[d * n_patches + p];
        }
    }

    // 2. FeatureMixerBlock: LayerNorm(d) -> MLP(d) -> gated_attn(d) + residual.
    let fm_prefix = format!("{prefix}.feature_mixer");
    let fm_norm_weight = require_r2_1d(weights, &format!("{fm_prefix}.norm.norm.weight"), d_model)?;
    let fm_norm_bias = require_r2_1d(weights, &format!("{fm_prefix}.norm.norm.bias"), d_model)?;
    for p in 0..n_patches {
        let range = p * d_model..(p + 1) * d_model;
        layernorm_f32(
            &mut normed[range.clone()],
            &hidden[range],
            Some(&fm_norm_weight),
            Some(&fm_norm_bias),
            norm_eps,
        )?;
    }
    let fm_hidden_dim = checked_mul("ttm_r2_fm_hid", d_model, expansion)?;
    let mut fm_fc1_out = vec![0.0_f32; checked_mul("ttm_r2_fm_mid", n_patches, fm_hidden_dim)?];
    apply_linear_hf_rows(
        weights,
        &format!("{fm_prefix}.mlp.fc1.weight"),
        &format!("{fm_prefix}.mlp.fc1.bias"),
        &normed,
        n_patches,
        d_model,
        fm_hidden_dim,
        &mut fm_fc1_out,
    )?;
    gelu_inplace_f32(&mut fm_fc1_out)?;
    let mut fm_out = vec![0.0_f32; total];
    apply_linear_hf_rows(
        weights,
        &format!("{fm_prefix}.mlp.fc2.weight"),
        &format!("{fm_prefix}.mlp.fc2.bias"),
        &fm_fc1_out,
        n_patches,
        fm_hidden_dim,
        d_model,
        &mut fm_out,
    )?;
    if gated_attn {
        let mut gate_buf = vec![0.0_f32; total];
        apply_gated_attn_rows(
            weights,
            &fm_prefix,
            &mut fm_out,
            n_patches,
            d_model,
            &mut gate_buf,
        )?;
    }
    for (h, &delta) in hidden.iter_mut().zip(fm_out.iter()) {
        *h += delta;
    }
    Ok(())
}

/// Validates adaptive multi-level `TTM-R2` geometry and mandatory weight tensors.
pub(crate) fn validate_r2_weights(
    recipe: &TtmRecipe,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    let n_patches = recipe.num_patches();
    if recipe.adaptive_patching_levels == 0
        || recipe.d_model == 0
        || n_patches == 0
        || recipe.context_length % recipe.patch_length != 0
        || recipe.forecast_length == 0
        || recipe.num_mixer_layers == 0
        || recipe.expansion_factor == 0
    {
        return Err(mismatch_err(
            "ttm",
            format!(
                "invalid TTM-R2 geometry (ctx={}, patch={}, forecast={}, d_model={}, levels={}, layers={})",
                recipe.context_length,
                recipe.patch_length,
                recipe.forecast_length,
                recipe.d_model,
                recipe.adaptive_patching_levels,
                recipe.num_mixer_layers
            ),
        ));
    }
    let _ = weights.tensor(R2_PATCHER_W)?;
    let _ = weights.tensor(R2_PATCHER_B)?;
    let _ = weights.tensor(R2_HEAD_W)?;
    let _ = weights.tensor(R2_HEAD_B)?;
    if recipe.use_decoder {
        let _ = weights.tensor(R2_DECODER_ADAPTER_W)?;
        let _ = weights.tensor(R2_DECODER_ADAPTER_B)?;
    }
    for lvl in 0..recipe.adaptive_patching_levels {
        for layer in 0..recipe.num_mixer_layers {
            let probe = format!(
                "backbone.encoder.mlp_mixer_encoder.mixers.{lvl}.mixer_layers.{layer}.patch_mixer.norm.norm.weight"
            );
            let _ = weights.tensor(&probe)?;
        }
    }
    if recipe.use_decoder {
        for layer in 0..recipe.decoder_num_layers {
            let probe =
                format!("decoder.decoder_block.mixers.{layer}.patch_mixer.norm.norm.weight");
            let _ = weights.tensor(&probe)?;
        }
    }
    Ok(())
}

/// Runs upstream `TinyTimeMixerForPrediction` adaptive multi-level forward pass for
/// `features` shaped `[context_length, num_cols]` (channel-independent `common_channel` mode),
/// writing `[forecast_length, num_cols]` row-major forecasts into `logits_out`.
#[expect(
    clippy::too_many_lines,
    reason = "runs std scaling, patcher, adaptive encoder levels, decoder, head, and unscaling"
)]
pub(crate) fn forward_r2(
    recipe: &TtmRecipe,
    weights: &dyn ModelWeights,
    features: &[f32],
    num_rows: usize,
    num_cols: usize,
    logits_out: &mut [f32],
) -> Result<(), K3Error> {
    if num_rows != recipe.context_length || num_cols == 0 {
        return Err(bounds_err(
            "feature_input",
            recipe.context_length.saturating_mul(num_cols.max(1)),
            features.len(),
            format!(
                "TTM-R2 expected feature_dims=({}, >=1), got ({num_rows}, {num_cols})",
                recipe.context_length
            ),
        ));
    }
    let in_elems = checked_mul("ttm_r2_input", num_rows, num_cols)?;
    if features.len() != in_elems {
        return Err(bounds_err(
            "feature_input",
            in_elems,
            features.len(),
            format!(
                "TTM-R2 feature_input length {} != expected {in_elems}",
                features.len()
            ),
        ));
    }
    let out_elems = checked_mul("ttm_r2_output", recipe.forecast_length, num_cols)?;
    if logits_out.len() < out_elems {
        return Err(bounds_err(
            "logits",
            out_elems,
            logits_out.len(),
            format!(
                "TTM-R2 forecast output buffer too small: need {out_elems}, got {}",
                logits_out.len()
            ),
        ));
    }
    validate_finite_slice("feature_input", features)?;

    let n_patches = recipe.num_patches();
    let p_len = recipe.patch_length;
    let d_model = recipe.d_model;
    let levels = recipe.adaptive_patching_levels;

    let mut channel_series = vec![0.0_f32; num_rows];
    let mut enc_hidden = vec![0.0_f32; checked_mul("ttm_r2_enc", n_patches, d_model)?];

    for c in 0..num_cols {
        for r in 0..num_rows {
            channel_series[r] = features[r * num_cols + c];
        }
        let (loc, scale) = if recipe.use_std_scaling {
            #[expect(
                clippy::cast_precision_loss,
                reason = "context_length fits cleanly in f32"
            )]
            let denom = num_rows as f32;
            let mean = channel_series.iter().copied().sum::<f32>() / denom;
            let var = channel_series
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                / denom;
            let std = (var + recipe.norm_eps).sqrt();
            for v in &mut channel_series {
                *v = (*v - mean) / std;
            }
            (mean, std)
        } else {
            (0.0_f32, 1.0_f32)
        };

        apply_linear_hf_rows(
            weights,
            R2_PATCHER_W,
            R2_PATCHER_B,
            &channel_series,
            n_patches,
            p_len,
            d_model,
            &mut enc_hidden,
        )?;

        // Adaptive patching encoder levels: factor = 2^(levels - 1 - lvl) -> (4, 2, 1 for levels=3).
        for lvl in 0..levels {
            let shift = (levels - 1 - lvl).min(31);
            let mut factor = 1_usize << shift;
            if d_model / factor <= 4 || d_model % factor != 0 {
                factor = 1;
            }
            let curr_p = n_patches * factor;
            let curr_d = d_model / factor;
            for layer in 0..recipe.num_mixer_layers {
                let prefix =
                    format!("backbone.encoder.mlp_mixer_encoder.mixers.{lvl}.mixer_layers.{layer}");
                run_r2_mixer_layer(
                    weights,
                    &prefix,
                    &mut enc_hidden,
                    curr_p,
                    curr_d,
                    recipe.expansion_factor,
                    recipe.gated_attn,
                    recipe.norm_eps,
                )?;
            }
        }

        let (dec_hidden, eff_d) = if recipe.use_decoder {
            let d_dec = recipe.decoder_d_model;
            let mut dec = vec![0.0_f32; checked_mul("ttm_r2_dec", n_patches, d_dec)?];
            apply_linear_hf_rows(
                weights,
                R2_DECODER_ADAPTER_W,
                R2_DECODER_ADAPTER_B,
                &enc_hidden,
                n_patches,
                d_model,
                d_dec,
                &mut dec,
            )?;
            for layer in 0..recipe.decoder_num_layers {
                let prefix = format!("decoder.decoder_block.mixers.{layer}");
                run_r2_mixer_layer(
                    weights,
                    &prefix,
                    &mut dec,
                    n_patches,
                    d_dec,
                    recipe.expansion_factor,
                    recipe.gated_attn,
                    recipe.norm_eps,
                )?;
            }
            (dec, d_dec)
        } else {
            (enc_hidden.clone(), d_model)
        };

        let mut forecast_c = vec![0.0_f32; recipe.forecast_length];
        apply_linear_hf_rows(
            weights,
            R2_HEAD_W,
            R2_HEAD_B,
            &dec_hidden,
            1,
            n_patches * eff_d,
            recipe.forecast_length,
            &mut forecast_c,
        )?;
        for (t, &y_norm) in forecast_c.iter().enumerate() {
            logits_out[t * num_cols + c] = y_norm * scale + loc;
        }
    }

    validate_finite_slice("ttm_r2_forecast", &logits_out[..out_elems])?;
    Ok(())
}
