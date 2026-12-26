//! Compute kernel dispatch across `with-kernels` (`jero-kernels-rvv`) and portable scalar builds.

use jero_core::{K3Error, QuantType, TensorView};

#[cfg(feature = "with-kernels")]
pub(crate) use jero_kernels_rvv::{
    AxisMlpWeights, BaselineKernel, BiquadState, TabPfnAttentionAxis, TabPfnAttentionShape,
    VectorKernel, bandpass_biquad_coeffs, biquad_filterbank_f32, dequantize_token_row,
    edge_softmax_gat_f32, gelu_inplace_f32, gqa_causal_attention_f32, layernorm_f32,
    matmul_f32_rows_parallel, matmul_quant_parallel, notch_biquad_coeffs, spectral_mul_1d_f32,
    spectral_mul_2d_f32, spmm_csr_f32, stft_hann_f32, swiglu_f32, tabpfn_dual_axis_attention_f32,
    tokenize_continuous_features_f32, ttm_time_channel_mix_scratch_len,
    ttm_time_channel_mix_with_scratch_f32, vec_dot_bf16, vec_dot_f16, vec_dot_i2_s, vec_dot_iq4_nl,
    vec_dot_q2_k, vec_dot_q3_k, vec_dot_q4_0, vec_dot_q4_1, vec_dot_q5_0, vec_dot_q5_1,
    vec_dot_q5_k, vec_dot_q6_k, vec_dot_q8_0,
};

#[cfg(not(feature = "with-kernels"))]
use crate::common::{
    bounds_err, checked_mul, mismatch_err, softmax_inplace, validate_finite_slice,
};

/// Returns `true` if `quant` is supported by the active kernel configuration.
pub(crate) const fn is_supported_quant(quant: QuantType) -> bool {
    #[cfg(feature = "with-kernels")]
    {
        matches!(
            quant,
            QuantType::F32
                | QuantType::F16
                | QuantType::BF16
                | QuantType::Q4_0
                | QuantType::Q4_1
                | QuantType::Q5_0
                | QuantType::Q5_1
                | QuantType::Q2_K
                | QuantType::Q3_K
                | QuantType::Q4_K_M
                | QuantType::Q5_K
                | QuantType::Q6_K
                | QuantType::Q8_0
                | QuantType::IQ4_NL
        )
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        matches!(quant, QuantType::F32 | QuantType::F16 | QuantType::BF16)
    }
}

pub(crate) fn rmsnorm_standard(
    output: &mut [f32],
    input: &[f32],
    weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        BaselineKernel::new().rmsnorm(output, input, weight, eps)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        rmsnorm_scalar(output, input, weight, eps)
    }
}

pub(crate) fn apply_rope_inplace(
    qk: &mut [f32],
    head_dim: usize,
    pos: usize,
    seq_len: usize,
    theta_base: f32,
) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        jero_kernels_rvv::apply_rope_inplace(qk, head_dim, pos, seq_len, theta_base, None)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        apply_rope_neox_scalar(qk, head_dim, pos, seq_len, theta_base)
    }
}

/// Computes vector dot product over two equal-length slices (`RVV` accelerated with `with-kernels`).
#[inline]
#[must_use]
pub(crate) fn dot_product_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(feature = "with-kernels")]
    {
        BaselineKernel::new().dot_product_f32(a, b)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }
}

/// Dispatches matrix-vector multiplication `out = weights * input` across all supported formats.
pub(crate) fn matvec_any(
    out: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
) -> Result<(), K3Error> {
    if out.is_empty() || input.is_empty() {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: "matvec output and input slices cannot be empty".to_owned(),
        });
    }
    #[cfg(feature = "with-kernels")]
    {
        match weights.quant() {
            QuantType::F32 => matvec_f32(out, weights, input),
            QuantType::F16 => vec_dot_f16(out, weights, input),
            QuantType::BF16 => vec_dot_bf16(out, weights, input),
            QuantType::Q4_0 => vec_dot_q4_0(out, weights, input),
            QuantType::Q4_1 => vec_dot_q4_1(out, weights, input),
            QuantType::Q5_0 => vec_dot_q5_0(out, weights, input),
            QuantType::Q5_1 => vec_dot_q5_1(out, weights, input),
            QuantType::Q8_0 => vec_dot_q8_0(out, weights, input),
            QuantType::Q2_K => vec_dot_q2_k(out, weights, input),
            QuantType::Q3_K => vec_dot_q3_k(out, weights, input),
            QuantType::Q4_K_M => BaselineKernel::new().vec_dot_q4_k_m(out, weights, input),
            QuantType::Q5_K => vec_dot_q5_k(out, weights, input),
            QuantType::Q6_K => vec_dot_q6_k(out, weights, input),
            QuantType::IQ4_NL => vec_dot_iq4_nl(out, weights, input),
            QuantType::I2_S => vec_dot_i2_s(out, weights, input),
            other => Err(K3Error::unsupported_tensor_quant(
                "machine",
                weights.name(),
                other,
            )),
        }
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        match weights.quant() {
            QuantType::F32 => matvec_f32(out, weights, input),
            QuantType::F16 | QuantType::BF16 => matvec_half_scalar(out, weights, input),
            other => Err(K3Error::unsupported_tensor_quant(
                "machine",
                weights.name(),
                other,
            )),
        }
    }
}

#[cfg(not(miri))]
fn validated_f32_cache()
-> &'static std::sync::RwLock<std::collections::HashSet<(usize, usize, u64)>> {
    use std::collections::HashSet;
    use std::sync::{OnceLock, RwLock};
    static VALIDATED_F32: OnceLock<RwLock<HashSet<(usize, usize, u64)>>> = OnceLock::new();
    VALIDATED_F32.get_or_init(|| RwLock::new(HashSet::new()))
}

#[cfg(not(miri))]
fn f32_raw_cache_key(raw: &[u8]) -> (usize, usize, u64) {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64 ^ (raw.len() as u64);
    let step = (raw.len() / 256).max(1);
    for idx in (0..raw.len()).step_by(step) {
        hash ^= u64::from(raw[idx]);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    let tail_start = raw.len().saturating_sub(64);
    for &b in &raw[tail_start..] {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    (raw.as_ptr() as usize, raw.len(), hash)
}

#[expect(
    clippy::too_many_lines,
    reason = "validates F32 alignment, finiteness cache, and fallback decoding"
)]
fn decode_f32_weights_checked<'a>(
    weights: &'a TensorView<'_>,
    rows: usize,
    cols: usize,
) -> Result<std::borrow::Cow<'a, [f32]>, K3Error> {
    let expected_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: "F32 matmul dimension overflowed usize".to_owned(),
        })?;
    if weights.num_elements() != expected_elems {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: format!(
                "F32 tensor elements {} != out({rows}) * in({cols})",
                weights.num_elements()
            ),
        });
    }
    let raw = weights.as_bytes();
    let required_bytes = expected_elems * size_of::<f32>();
    if raw.len() < required_bytes {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: raw.len(),
            reason: format!(
                "F32 buffer length {} < required {required_bytes}",
                raw.len()
            ),
        });
    }
    #[cfg(all(target_endian = "little", not(miri)))]
    if raw.as_ptr() as usize % align_of::<f32>() == 0 {
        // SAFETY: Little-endian layout, `align_of::<f32>()` alignment, and byte length verified above.
        #[allow(clippy::cast_ptr_alignment)]
        let slice =
            unsafe { core::slice::from_raw_parts(raw.as_ptr().cast::<f32>(), expected_elems) };
        if required_bytes >= 1_024 {
            let key = f32_raw_cache_key(&raw[..required_bytes]);
            if validated_f32_cache().read().is_ok_and(|g| g.contains(&key)) {
                return Ok(std::borrow::Cow::Borrowed(slice));
            }
            #[cfg(feature = "with-kernels")]
            let finite_ok = jero_kernels_rvv::is_f32_slice_finite_fast(slice);
            #[cfg(not(feature = "with-kernels"))]
            let finite_ok = slice.iter().all(|v| v.is_finite());
            if !finite_ok
                && let Some((idx, &val)) = slice.iter().enumerate().find(|(_, v)| !v.is_finite())
            {
                return Err(K3Error::TensorBoundsError {
                    tensor_name: weights.name().to_owned(),
                    offset: weights.offset() + idx * size_of::<f32>(),
                    byte_len: size_of::<f32>(),
                    buffer_len: raw.len(),
                    reason: format!("non-finite F32 weight value {val} at element {idx}"),
                });
            }
            if let Ok(mut g) = validated_f32_cache().write() {
                if g.len() >= 2048 {
                    g.clear();
                }
                g.insert(key);
            }
            return Ok(std::borrow::Cow::Borrowed(slice));
        }
        #[cfg(feature = "with-kernels")]
        let finite_ok = jero_kernels_rvv::is_f32_slice_finite_fast(slice);
        #[cfg(not(feature = "with-kernels"))]
        let finite_ok = slice.iter().all(|v| v.is_finite());
        if !finite_ok
            && let Some((idx, &val)) = slice.iter().enumerate().find(|(_, v)| !v.is_finite())
        {
            return Err(K3Error::TensorBoundsError {
                tensor_name: weights.name().to_owned(),
                offset: weights.offset() + idx * size_of::<f32>(),
                byte_len: size_of::<f32>(),
                buffer_len: raw.len(),
                reason: format!("non-finite F32 weight value {val} at element {idx}"),
            });
        }
        return Ok(std::borrow::Cow::Borrowed(slice));
    }
    let mut decoded = Vec::with_capacity(expected_elems);
    for (idx, chunk) in raw[..required_bytes]
        .chunks_exact(size_of::<f32>())
        .enumerate()
    {
        let val = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if !val.is_finite() {
            return Err(K3Error::TensorBoundsError {
                tensor_name: weights.name().to_owned(),
                offset: weights.offset() + idx * size_of::<f32>(),
                byte_len: size_of::<f32>(),
                buffer_len: raw.len(),
                reason: format!("non-finite F32 weight value {val} at element {idx}"),
            });
        }
        decoded.push(val);
    }
    Ok(std::borrow::Cow::Owned(decoded))
}

fn matmul_f32_rows(
    out: &mut [f32],
    weights: &TensorView<'_>,
    inputs: &[f32],
    seq_len: usize,
    rows: usize,
    cols: usize,
) -> Result<(), K3Error> {
    let decoded = decode_f32_weights_checked(weights, rows, cols)?;
    #[cfg(feature = "with-kernels")]
    {
        matmul_f32_rows_parallel(out, &decoded, inputs, seq_len, rows, cols)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        #[cfg(not(miri))]
        if rows.saturating_mul(cols) >= 1024 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            out.par_chunks_exact_mut(rows)
                .zip(inputs.par_chunks_exact(cols))
                .for_each(|(dst_row, src_row)| {
                    for (r, dst) in dst_row.iter_mut().enumerate() {
                        *dst = dot_product_f32(&decoded[r * cols..(r + 1) * cols], src_row);
                    }
                });
            return Ok(());
        }
        for t in 0..seq_len {
            let dst_row = &mut out[t * rows..(t + 1) * rows];
            let src_row = &inputs[t * cols..(t + 1) * cols];
            for (r, dst) in dst_row.iter_mut().enumerate() {
                *dst = dot_product_f32(&decoded[r * cols..(r + 1) * cols], src_row);
            }
        }
        Ok(())
    }
}

/// Dispatches batched sequence matrix multiplication `out[seq_len, rows] = inputs[seq_len, cols] * W^T`.
pub(crate) fn matmul_any(
    out: &mut [f32],
    weights: &TensorView<'_>,
    inputs: &[f32],
    seq_len: usize,
) -> Result<(), K3Error> {
    if seq_len == 0
        || out.is_empty()
        || inputs.is_empty()
        || out.len() % seq_len != 0
        || inputs.len() % seq_len != 0
    {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: format!(
                "invalid batched matmul shapes: seq_len={seq_len}, out={}, in={}",
                out.len(),
                inputs.len()
            ),
        });
    }
    if seq_len == 1 {
        return matvec_any(out, weights, inputs);
    }
    let rows = out.len() / seq_len;
    let cols = inputs.len() / seq_len;
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: "batched matmul dimension overflow".to_owned(),
        })?;
    if weights.num_elements() != expected {
        return Err(K3Error::TensorBoundsError {
            tensor_name: weights.name().to_owned(),
            offset: weights.offset(),
            byte_len: weights.byte_len(),
            buffer_len: weights.as_bytes().len(),
            reason: format!(
                "tensor elements {} != out({rows}) * in({cols})",
                weights.num_elements()
            ),
        });
    }
    if weights.quant() == QuantType::F32 {
        return matmul_f32_rows(out, weights, inputs, seq_len, rows, cols);
    }

    #[cfg(feature = "with-kernels")]
    {
        if !is_supported_quant(weights.quant()) {
            return Err(K3Error::unsupported_tensor_quant(
                "machine",
                weights.name(),
                weights.quant(),
            ));
        }
        matmul_quant_parallel(out, weights, inputs, seq_len)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        #[cfg(not(miri))]
        if seq_len >= 4 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            return out
                .par_chunks_exact_mut(rows)
                .zip(inputs.par_chunks_exact(cols))
                .try_for_each(|(dst_row, src_row)| matvec_any(dst_row, weights, src_row));
        }
        for t in 0..seq_len {
            matvec_any(
                &mut out[t * rows..(t + 1) * rows],
                weights,
                &inputs[t * cols..(t + 1) * cols],
            )?;
        }
        Ok(())
    }
}

fn matvec_f32(out: &mut [f32], weights: &TensorView<'_>, input: &[f32]) -> Result<(), K3Error> {
    let rows = out.len();
    let cols = input.len();
    let decoded = decode_f32_weights_checked(weights, rows, cols)?;
    #[cfg(feature = "with-kernels")]
    {
        matmul_f32_rows_parallel(out, &decoded, input, 1, rows, cols)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        for (out_slot, w_row) in out.iter_mut().zip(decoded.chunks_exact(cols)) {
            *out_slot = w_row.iter().zip(input.iter()).map(|(&a, &b)| a * b).sum();
        }
        Ok(())
    }
}

#[cfg(not(feature = "with-kernels"))]
fn decode_half_bits(quant: QuantType, bits: u16) -> f32 {
    match quant {
        QuantType::F16 => {
            let v = jero_core::f16_bits_to_f32(bits);
            if v.is_finite() { v } else { 0.0_f32 }
        }
        QuantType::BF16 => {
            let exp = (bits >> 7) & 0xFF;
            if exp == 0xFF {
                0.0_f32
            } else {
                f32::from_bits(u32::from(bits) << 16)
            }
        }
        _ => 0.0_f32,
    }
}

#[cfg(not(feature = "with-kernels"))]
fn matvec_half_scalar(
    out: &mut [f32],
    weights: &TensorView<'_>,
    input: &[f32],
) -> Result<(), K3Error> {
    let rows = out.len();
    let cols = input.len();
    let expected = checked_mul(weights.name(), rows, cols)?;
    if weights.num_elements() != expected {
        return Err(bounds_err(
            weights.name(),
            expected,
            weights.num_elements(),
            format!(
                "half-precision matrix elements {} != out({rows}) * in({cols})",
                weights.num_elements()
            ),
        ));
    }
    let raw = weights.as_bytes();
    let req_bytes = checked_mul(weights.name(), expected, 2)?;
    if raw.len() < req_bytes {
        return Err(bounds_err(
            weights.name(),
            expected,
            raw.len() / 2,
            format!("half-precision buffer length {} < {req_bytes}", raw.len()),
        ));
    }
    let quant = weights.quant();
    for (r, dst) in out.iter_mut().enumerate() {
        let base = r * cols * 2;
        let mut acc = 0.0_f32;
        for (c, &x) in input.iter().enumerate() {
            let off = base + c * 2;
            let bits = u16::from_le_bytes([raw[off], raw[off + 1]]);
            acc += decode_half_bits(quant, bits) * x;
        }
        *dst = acc;
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn dequantize_token_row(
    table: &TensorView<'_>,
    row_idx: usize,
    out: &mut [f32],
) -> Result<(), K3Error> {
    let cols = out.len();
    if cols == 0 {
        return Err(bounds_err(
            table.name(),
            1,
            0,
            "empty output row".to_owned(),
        ));
    }
    let total = table.num_elements();
    if total == 0 || total % cols != 0 {
        return Err(bounds_err(
            table.name(),
            cols,
            total,
            format!("element count {total} not divisible by row width {cols}"),
        ));
    }
    let num_rows = total / cols;
    if row_idx >= num_rows {
        return Err(bounds_err(
            table.name(),
            row_idx + 1,
            num_rows,
            format!("row index {row_idx} out of bounds for {num_rows} rows"),
        ));
    }
    let raw = table.as_bytes();
    match table.quant() {
        QuantType::F32 => {
            let row_bytes = cols * 4;
            let start = row_idx * row_bytes;
            if raw.len() < start + row_bytes {
                return Err(bounds_err(
                    table.name(),
                    total,
                    raw.len() / 4,
                    "truncated F32 tensor".to_owned(),
                ));
            }
            for (c, dst) in out.iter_mut().enumerate() {
                let off = start + c * 4;
                *dst = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            }
            Ok(())
        }
        q @ (QuantType::F16 | QuantType::BF16) => {
            let row_bytes = cols * 2;
            let start = row_idx * row_bytes;
            if raw.len() < start + row_bytes {
                return Err(bounds_err(
                    table.name(),
                    total,
                    raw.len() / 2,
                    "truncated half-precision tensor".to_owned(),
                ));
            }
            for (c, dst) in out.iter_mut().enumerate() {
                let off = start + c * 2;
                let bits = u16::from_le_bytes([raw[off], raw[off + 1]]);
                *dst = decode_half_bits(q, bits);
            }
            Ok(())
        }
        other => Err(K3Error::unsupported_tensor_quant(
            "machine",
            table.name(),
            other,
        )),
    }
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn gelu_inplace_f32(values: &mut [f32]) -> Result<(), K3Error> {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const CUBIC: f32 = 0.044_715;
    if values.is_empty() {
        return Err(bounds_err(
            "gelu_values",
            1,
            0,
            "gelu_values cannot be empty".to_owned(),
        ));
    }
    validate_finite_slice("gelu_values", values)?;
    for x in values.iter_mut() {
        let v = *x;
        let inner = SQRT_2_OVER_PI * (v + CUBIC * v * v * v);
        *x = 0.5_f32 * v * (1.0_f32 + inner.tanh());
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn layernorm_f32(
    out: &mut [f32],
    input: &[f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    eps: f32,
) -> Result<(), K3Error> {
    let len = input.len();
    if len == 0 || out.len() != len || !eps.is_finite() || eps <= 0.0 {
        return Err(bounds_err(
            "layernorm",
            len.max(1),
            out.len(),
            "invalid layernorm geometry or eps".to_owned(),
        ));
    }
    validate_finite_slice("layernorm_input", input)?;
    if let Some(w) = weight {
        if w.len() != len {
            return Err(bounds_err(
                "layernorm_weight",
                len,
                w.len(),
                "layernorm weight length mismatch".to_owned(),
            ));
        }
        validate_finite_slice("layernorm_weight", w)?;
    }
    if let Some(b) = bias {
        if b.len() != len {
            return Err(bounds_err(
                "layernorm_bias",
                len,
                b.len(),
                "layernorm bias length mismatch".to_owned(),
            ));
        }
        validate_finite_slice("layernorm_bias", b)?;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "vector length fits cleanly in f32"
    )]
    let inv_n = 1.0_f32 / (len as f32);
    let mean = input.iter().copied().sum::<f32>() * inv_n;
    let var = input
        .iter()
        .map(|&x| {
            let d = x - mean;
            d * d
        })
        .sum::<f32>()
        * inv_n;
    let inv_std = 1.0_f32 / (var + eps).sqrt();
    for (i, &x) in input.iter().enumerate() {
        let mut y = (x - mean) * inv_std;
        if let Some(w) = weight {
            y *= w[i];
        }
        if let Some(b) = bias {
            y += b[i];
        }
        out[i] = y;
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn tokenize_continuous_features_f32(
    out: &mut [f32],
    raw: &[f32],
    weight: &[f32],
    bias: &[f32],
    n_features: usize,
    d_token: usize,
) -> Result<(), K3Error> {
    let expected = checked_mul("tokenize_continuous", n_features, d_token)?;
    if raw.len() != n_features
        || weight.len() != expected
        || bias.len() != expected
        || out.len() != expected
    {
        return Err(bounds_err(
            "tokenize_continuous",
            expected,
            out.len(),
            "continuous tokenizer slice length mismatch".to_owned(),
        ));
    }
    validate_finite_slice("tokenize_raw", raw)?;
    validate_finite_slice("tokenize_weight", weight)?;
    validate_finite_slice("tokenize_bias", bias)?;
    for (i, &x) in raw.iter().enumerate() {
        let base = i * d_token;
        for d in 0..d_token {
            out[base + d] = x.mul_add(weight[base + d], bias[base + d]);
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct AxisMlpWeights<'a> {
    pub(crate) norm_weight: &'a [f32],
    pub(crate) norm_bias: &'a [f32],
    pub(crate) fc1_weight: &'a [f32],
    pub(crate) fc1_bias: &'a [f32],
    pub(crate) fc2_weight: &'a [f32],
    pub(crate) fc2_bias: &'a [f32],
    pub(crate) dim: usize,
    pub(crate) hidden_dim: usize,
}

#[cfg(not(feature = "with-kernels"))]
#[must_use]
pub(crate) fn ttm_time_channel_mix_scratch_len(
    n_patches: usize,
    n_channels: usize,
    time_hidden_dim: usize,
    channel_hidden_dim: usize,
) -> Option<usize> {
    if n_patches == 0 || n_channels == 0 || time_hidden_dim == 0 || channel_hidden_dim == 0 {
        return None;
    }
    let stage = n_patches.checked_mul(n_channels)?;
    let time_work = n_patches.checked_mul(3)?.checked_add(time_hidden_dim)?;
    let chan_work = n_channels.checked_add(channel_hidden_dim)?;
    stage.checked_add(time_work.max(chan_work))
}

#[cfg(not(feature = "with-kernels"))]
fn run_axis_mlp_scalar(
    norm_buf: &mut [f32],
    hidden_buf: &mut [f32],
    out_vec: &mut [f32],
    x_vec: &[f32],
    weights: &AxisMlpWeights<'_>,
    eps: f32,
) -> Result<(), K3Error> {
    let d = weights.dim;
    let h_dim = weights.hidden_dim;
    layernorm_f32(
        &mut norm_buf[..d],
        x_vec,
        Some(weights.norm_weight),
        Some(weights.norm_bias),
        eps,
    )?;
    for (h, &b1) in weights.fc1_bias.iter().enumerate() {
        let row = &weights.fc1_weight[h * d..(h + 1) * d];
        let dot: f32 = row
            .iter()
            .zip(norm_buf[..d].iter())
            .map(|(&a, &b)| a * b)
            .sum();
        hidden_buf[h] = dot + b1;
    }
    gelu_inplace_f32(&mut hidden_buf[..h_dim])?;
    for (idx, (&xv, &b2)) in x_vec.iter().zip(weights.fc2_bias.iter()).enumerate() {
        let row = &weights.fc2_weight[idx * h_dim..(idx + 1) * h_dim];
        let dot: f32 = row
            .iter()
            .zip(hidden_buf[..h_dim].iter())
            .map(|(&a, &b)| a * b)
            .sum();
        out_vec[idx] = xv + dot + b2;
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
#[expect(
    clippy::too_many_arguments,
    reason = "matches jero-kernels-rvv ttm_time_channel_mix_with_scratch_f32 signature"
)]
pub(crate) fn ttm_time_channel_mix_with_scratch_f32(
    out: &mut [f32],
    input: &[f32],
    n_patches: usize,
    n_channels: usize,
    time_weights: &AxisMlpWeights<'_>,
    channel_weights: &AxisMlpWeights<'_>,
    eps: f32,
    scratch: &mut [f32],
) -> Result<(), K3Error> {
    let total = checked_mul("ttm_mix", n_patches, n_channels)?;
    let req = ttm_time_channel_mix_scratch_len(
        n_patches,
        n_channels,
        time_weights.hidden_dim,
        channel_weights.hidden_dim,
    )
    .ok_or_else(|| bounds_err("ttm_scratch", 0, 0, "ttm scratch overflow".to_owned()))?;
    if out.len() != total || input.len() != total || scratch.len() < req {
        return Err(bounds_err(
            "ttm_mix",
            total,
            out.len(),
            "TTM mixer buffer or scratch mismatch".to_owned(),
        ));
    }
    let (stage1, work) = scratch.split_at_mut(total);
    {
        let (x_col, rem1) = work.split_at_mut(n_patches);
        let (out_col, rem2) = rem1.split_at_mut(n_patches);
        let (norm_buf, hidden_buf) = rem2.split_at_mut(n_patches);
        for c in 0..n_channels {
            for p in 0..n_patches {
                x_col[p] = input[p * n_channels + c];
            }
            run_axis_mlp_scalar(
                norm_buf,
                &mut hidden_buf[..time_weights.hidden_dim],
                out_col,
                x_col,
                time_weights,
                eps,
            )?;
            for p in 0..n_patches {
                stage1[p * n_channels + c] = out_col[p];
            }
        }
    }
    let (norm_c, hidden_c) = work.split_at_mut(n_channels);
    for p in 0..n_patches {
        let base = p * n_channels;
        run_axis_mlp_scalar(
            norm_c,
            &mut hidden_c[..channel_weights.hidden_dim],
            &mut out[base..base + n_channels],
            &stage1[base..base + n_channels],
            channel_weights,
            eps,
        )?;
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TabPfnAttentionAxis {
    Feature,
    Sample,
}

#[cfg(not(feature = "with-kernels"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TabPfnAttentionShape {
    pub(crate) n_samples: usize,
    pub(crate) n_features: usize,
    pub(crate) n_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) context_samples: Option<usize>,
}

#[cfg(not(feature = "with-kernels"))]
impl TabPfnAttentionShape {
    pub(crate) const fn new(
        n_samples: usize,
        n_features: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            n_samples,
            n_features,
            n_heads,
            head_dim,
            context_samples: None,
        }
    }

    pub(crate) const fn with_context_samples(mut self, context_samples: usize) -> Self {
        self.context_samples = Some(context_samples);
        self
    }

    pub(crate) const fn total_elements(self) -> Option<usize> {
        let Some(d) = self.n_heads.checked_mul(self.head_dim) else {
            return None;
        };
        let Some(row) = self.n_features.checked_mul(d) else {
            return None;
        };
        self.n_samples.checked_mul(row)
    }
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn tabpfn_dual_axis_attention_f32(
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    shape: TabPfnAttentionShape,
    axis: TabPfnAttentionAxis,
    scale: f32,
) -> Result<(), K3Error> {
    let total = shape
        .total_elements()
        .ok_or_else(|| bounds_err("tabpfn_shape", 0, 0, "shape overflow".to_owned()))?;
    let d_model = shape.n_heads * shape.head_dim;
    let n_ctx = shape.context_samples.unwrap_or(shape.n_samples);
    if total == 0
        || n_ctx == 0
        || n_ctx > shape.n_samples
        || out.len() != total
        || q.len() != total
        || k.len() != total
        || v.len() != total
        || !scale.is_finite()
        || scale <= 0.0
    {
        return Err(bounds_err(
            "tabpfn_attention",
            total,
            out.len(),
            "invalid TabPFN attention shape or buffers".to_owned(),
        ));
    }
    let (outer_len, q_len, kv_len, outer_step, pos_step) = match axis {
        TabPfnAttentionAxis::Feature => (
            shape.n_samples,
            shape.n_features,
            shape.n_features,
            shape.n_features * d_model,
            d_model,
        ),
        TabPfnAttentionAxis::Sample => (
            shape.n_features,
            shape.n_samples,
            n_ctx,
            d_model,
            shape.n_features * d_model,
        ),
    };
    let mut scores = vec![0.0_f32; kv_len];
    for outer in 0..outer_len {
        let outer_base = outer * outer_step;
        for h in 0..shape.n_heads {
            let head_base = outer_base + h * shape.head_dim;
            for qi in 0..q_len {
                let q_off = head_base + qi * pos_step;
                let q_head = &q[q_off..q_off + shape.head_dim];
                for (kj, slot) in scores.iter_mut().enumerate() {
                    let k_off = head_base + kj * pos_step;
                    let dot: f32 = q_head
                        .iter()
                        .zip(k[k_off..k_off + shape.head_dim].iter())
                        .map(|(&a, &b)| a * b)
                        .sum();
                    *slot = dot * scale;
                }
                softmax_inplace(&mut scores)?;
                let out_head = &mut out[q_off..q_off + shape.head_dim];
                out_head.fill(0.0);
                for (kj, &w) in scores.iter().enumerate() {
                    let v_off = head_base + kj * pos_step;
                    for (dst, &vv) in out_head
                        .iter_mut()
                        .zip(v[v_off..v_off + shape.head_dim].iter())
                    {
                        *dst += w * vv;
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
fn rmsnorm_scalar(
    output: &mut [f32],
    input: &[f32],
    weight: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    let n = input.len();
    if n == 0 || output.len() != n || weight.len() != n || !eps.is_finite() || eps <= 0.0 {
        return Err(bounds_err(
            "rmsnorm",
            n.max(1),
            output.len(),
            "invalid rmsnorm slice dimensions or eps".to_owned(),
        ));
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "vector length fits cleanly in f32"
    )]
    let mean_sq = input.iter().map(|&x| x * x).sum::<f32>() / (n as f32);
    let inv_rms = 1.0_f32 / (mean_sq + eps).sqrt();
    for ((dst, &x), &w) in output.iter_mut().zip(input.iter()).zip(weight.iter()) {
        *dst = x * inv_rms * w;
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
fn apply_rope_neox_scalar(
    qk: &mut [f32],
    head_dim: usize,
    pos: usize,
    _seq_len: usize,
    theta_base: f32,
) -> Result<(), K3Error> {
    if head_dim < 2 || head_dim % 2 != 0 || qk.is_empty() || qk.len() % head_dim != 0 {
        return Err(bounds_err(
            "rope",
            head_dim,
            qk.len(),
            "invalid RoPE dimensions".to_owned(),
        ));
    }
    if !theta_base.is_finite() || theta_base <= 0.0 {
        return Err(mismatch_err("rope", "theta_base must be finite and > 0"));
    }
    let half = head_dim / 2;
    #[expect(clippy::cast_precision_loss, reason = "head_dim and pos fit in f32")]
    let pos_f = pos as f32;
    #[expect(clippy::cast_precision_loss, reason = "head_dim fits cleanly in f32")]
    let dim_f = head_dim as f32;
    for head in qk.chunks_exact_mut(head_dim) {
        for i in 0..half {
            #[expect(clippy::cast_precision_loss, reason = "pair index fits in f32")]
            let exp = (2 * i) as f32 / dim_f;
            let angle = pos_f / theta_base.powf(exp);
            let (sin_a, cos_a) = angle.sin_cos();
            let x0 = head[i];
            let x1 = head[i + half];
            head[i] = x0 * cos_a - x1 * sin_a;
            head[i + half] = x0 * sin_a + x1 * cos_a;
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
#[expect(
    clippy::too_many_arguments,
    reason = "matches jero-kernels-rvv gqa_causal_attention_f32 signature"
)]
pub(crate) fn gqa_causal_attention_f32(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
    seq_len: usize,
    scale: f32,
) -> Result<(), K3Error> {
    if n_heads_q == 0
        || n_heads_kv == 0
        || head_dim == 0
        || seq_len == 0
        || n_heads_q % n_heads_kv != 0
    {
        return Err(mismatch_err("gqa", "invalid GQA head/sequence dimensions"));
    }
    let q_dim = n_heads_q * head_dim;
    let kv_dim = n_heads_kv * head_dim;
    if out.len() != q_dim
        || q.len() != q_dim
        || k_cache.len() != seq_len * kv_dim
        || v_cache.len() != seq_len * kv_dim
    {
        return Err(bounds_err(
            "gqa",
            q_dim,
            out.len(),
            "GQA buffer length mismatch".to_owned(),
        ));
    }
    let group_size = n_heads_q / n_heads_kv;
    let mut scores = vec![0.0_f32; seq_len];
    for h_q in 0..n_heads_q {
        let h_kv = h_q / group_size;
        let q_head = &q[h_q * head_dim..(h_q + 1) * head_dim];
        for (t, slot) in scores.iter_mut().enumerate() {
            let k_off = t * kv_dim + h_kv * head_dim;
            let dot: f32 = q_head
                .iter()
                .zip(k_cache[k_off..k_off + head_dim].iter())
                .map(|(&a, &b)| a * b)
                .sum();
            *slot = dot * scale;
        }
        softmax_inplace(&mut scores)?;
        let out_head = &mut out[h_q * head_dim..(h_q + 1) * head_dim];
        out_head.fill(0.0);
        for (t, &w) in scores.iter().enumerate() {
            let v_off = t * kv_dim + h_kv * head_dim;
            for (dst, &vv) in out_head
                .iter_mut()
                .zip(v_cache[v_off..v_off + head_dim].iter())
            {
                *dst += w * vv;
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn swiglu_f32(out: &mut [f32], gate: &[f32], up: &[f32]) -> Result<(), K3Error> {
    if gate.is_empty() || out.len() != gate.len() || up.len() != gate.len() {
        return Err(bounds_err(
            "swiglu",
            gate.len().max(1),
            out.len(),
            "swiglu slice lengths mismatch".to_owned(),
        ));
    }
    for ((dst, &g), &u) in out.iter_mut().zip(gate.iter()).zip(up.iter()) {
        let silu = if g < -20.0 {
            0.0_f32
        } else if g > 20.0 {
            g
        } else {
            g / (1.0_f32 + (-g).exp())
        };
        *dst = silu * u;
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct BiquadCoeffs {
    pub(crate) b0: f64,
    pub(crate) b1: f64,
    pub(crate) b2: f64,
    pub(crate) a1: f64,
    pub(crate) a2: f64,
}

#[cfg(not(feature = "with-kernels"))]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct BiquadState {
    pub(crate) z1: f64,
    pub(crate) z2: f64,
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn notch_biquad_coeffs(
    sample_rate_hz: f64,
    notch_hz: f64,
    q: f64,
) -> Result<BiquadCoeffs, K3Error> {
    if !sample_rate_hz.is_finite()
        || !notch_hz.is_finite()
        || !q.is_finite()
        || sample_rate_hz <= 0.0
        || notch_hz <= 0.0
        || notch_hz >= 0.5 * sample_rate_hz
        || q <= 0.0
    {
        return Err(bounds_err(
            "notch_params",
            0,
            0,
            "invalid notch filter parameters".to_owned(),
        ));
    }
    let w0 = 2.0 * core::f64::consts::PI * notch_hz / sample_rate_hz;
    let alpha = w0.sin() / (2.0 * q);
    let cos_w0 = w0.cos();
    let a0 = 1.0 + alpha;
    Ok(BiquadCoeffs {
        b0: 1.0 / a0,
        b1: (-2.0 * cos_w0) / a0,
        b2: 1.0 / a0,
        a1: (-2.0 * cos_w0) / a0,
        a2: (1.0 - alpha) / a0,
    })
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn bandpass_biquad_coeffs(
    sample_rate_hz: f64,
    center_hz: f64,
    q: f64,
) -> Result<BiquadCoeffs, K3Error> {
    if !sample_rate_hz.is_finite()
        || !center_hz.is_finite()
        || !q.is_finite()
        || sample_rate_hz <= 0.0
        || center_hz <= 0.0
        || center_hz >= 0.5 * sample_rate_hz
        || q <= 0.0
    {
        return Err(bounds_err(
            "bandpass_params",
            0,
            0,
            "invalid bandpass filter parameters".to_owned(),
        ));
    }
    let w0 = 2.0 * core::f64::consts::PI * center_hz / sample_rate_hz;
    let alpha = w0.sin() / (2.0 * q);
    let cos_w0 = w0.cos();
    let a0 = 1.0 + alpha;
    Ok(BiquadCoeffs {
        b0: alpha / a0,
        b1: 0.0,
        b2: -alpha / a0,
        a1: (-2.0 * cos_w0) / a0,
        a2: (1.0 - alpha) / a0,
    })
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn biquad_filterbank_f32(
    out: &mut [f32],
    input: &[f32],
    sections: &[BiquadCoeffs],
    states: &mut [BiquadState],
    n_leads: usize,
    n_samples: usize,
) -> Result<(), K3Error> {
    let total = checked_mul("fb_total", n_leads, n_samples)?;
    let state_len = checked_mul("fb_states", n_leads, sections.len())?;
    if n_leads == 0
        || n_samples == 0
        || sections.is_empty()
        || input.len() != total
        || out.len() != total
        || states.len() != state_len
    {
        return Err(bounds_err(
            "biquad_filterbank",
            total,
            out.len(),
            "invalid biquad filterbank dimensions".to_owned(),
        ));
    }
    validate_finite_slice("fb_input", input)?;
    for lead in 0..n_leads {
        let off = lead * n_samples;
        let st_off = lead * sections.len();
        for s in 0..n_samples {
            let mut x = f64::from(input[off + s]);
            for (sec_idx, c) in sections.iter().enumerate() {
                let st = &mut states[st_off + sec_idx];
                let y = c.b0 * x + st.z1;
                st.z1 = c.b1 * x - c.a1 * y + st.z2;
                st.z2 = c.b2 * x - c.a2 * y;
                x = y;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "filtered biosignal sample converts to f32"
            )]
            let out_val = x as f32;
            out[off + s] = out_val;
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn spmm_csr_f32(
    out: &mut [f32],
    row_ptr: &[u32],
    col_idx: &[u32],
    values: &[f32],
    features: &[f32],
    n_nodes: usize,
    feat_dim: usize,
) -> Result<(), K3Error> {
    if n_nodes == 0 || feat_dim == 0 || row_ptr.len() != n_nodes + 1 {
        return Err(bounds_err(
            "spmm_csr",
            n_nodes + 1,
            row_ptr.len(),
            "invalid CSR graph dimensions".to_owned(),
        ));
    }
    if row_ptr[0] != 0
        || (row_ptr[n_nodes] as usize) != col_idx.len()
        || values.len() != col_idx.len()
    {
        return Err(bounds_err(
            "spmm_csr",
            col_idx.len(),
            values.len(),
            "CSR row_ptr/values mismatch".to_owned(),
        ));
    }
    let total = checked_mul("spmm_total", n_nodes, feat_dim)?;
    if features.len() != total || out.len() != total {
        return Err(bounds_err(
            "spmm_csr",
            total,
            out.len(),
            "SpMM buffer length mismatch".to_owned(),
        ));
    }
    validate_finite_slice("spmm_values", values)?;
    validate_finite_slice("spmm_features", features)?;
    let mut prev = 0_u32;
    for &p in row_ptr {
        if p < prev {
            return Err(bounds_err(
                "csr_monotonic",
                prev as usize,
                p as usize,
                "CSR row_ptr must be monotonically non-decreasing".to_owned(),
            ));
        }
        prev = p;
    }
    let max_col = u32::try_from(n_nodes).unwrap_or(u32::MAX);
    for &c in col_idx {
        if c >= max_col {
            return Err(bounds_err(
                "csr_col_idx",
                n_nodes,
                c as usize,
                format!("CSR col_idx {c} out of bounds for n_nodes={n_nodes}"),
            ));
        }
    }
    out.fill(0.0_f32);
    for r in 0..n_nodes {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        let out_row = &mut out[r * feat_dim..(r + 1) * feat_dim];
        for e in start..end {
            let c = col_idx[e] as usize;
            let w = values[e];
            let feat_row = &features[c * feat_dim..(c + 1) * feat_dim];
            for d in 0..feat_dim {
                out_row[d] += w * feat_row[d];
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn edge_softmax_gat_f32(
    out_weights: &mut [f32],
    edge_logits: &[f32],
    row_ptr: &[u32],
    n_nodes: usize,
    leaky_relu_slope: f32,
) -> Result<(), K3Error> {
    let nnz = edge_logits.len();
    if n_nodes == 0
        || row_ptr.len() != n_nodes + 1
        || out_weights.len() != nnz
        || row_ptr[0] != 0
        || (row_ptr[n_nodes] as usize) != nnz
        || !leaky_relu_slope.is_finite()
    {
        return Err(bounds_err(
            "gat_edge_softmax",
            nnz,
            out_weights.len(),
            "invalid GAT edge softmax arguments".to_owned(),
        ));
    }
    validate_finite_slice("gat_edge_logits", edge_logits)?;
    for r in 0..n_nodes {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        if end < start {
            return Err(bounds_err(
                "gat_row_ptr",
                start,
                end,
                "CSR row_ptr must be monotonic".to_owned(),
            ));
        }
        if start == end {
            continue;
        }
        let mut max_v = f32::NEG_INFINITY;
        for e in start..end {
            let raw = edge_logits[e];
            let act = if raw >= 0.0 {
                raw
            } else {
                raw * leaky_relu_slope
            };
            out_weights[e] = act;
            if act > max_v {
                max_v = act;
            }
        }
        let mut sum = 0.0_f32;
        for w in &mut out_weights[start..end] {
            let ex = (*w - max_v).exp();
            *w = ex;
            sum += ex;
        }
        let inv = 1.0_f32 / sum;
        for w in &mut out_weights[start..end] {
            *w *= inv;
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
#[expect(
    clippy::too_many_arguments,
    reason = "matches jero-kernels-rvv spectral_mul_1d_f32 signature"
)]
pub(crate) fn spectral_mul_1d_f32(
    out_re: &mut [f32],
    out_im: &mut [f32],
    in_re: &[f32],
    in_im: &[f32],
    w_re: &[f32],
    w_im: &[f32],
    in_ch: usize,
    out_ch: usize,
    n_modes_in: usize,
    n_modes_out: usize,
    n_modes: usize,
) -> Result<(), K3Error> {
    if in_ch == 0
        || out_ch == 0
        || n_modes_in == 0
        || n_modes_out == 0
        || n_modes > n_modes_in.min(n_modes_out)
    {
        return Err(bounds_err(
            "spectral_mul_1d",
            n_modes_in.min(n_modes_out),
            n_modes,
            "invalid 1D spectral contraction dimensions".to_owned(),
        ));
    }
    let in_len = checked_mul("fno1d_in", in_ch, n_modes_in)?;
    let out_len = checked_mul("fno1d_out", out_ch, n_modes_out)?;
    let w_len = checked_mul("fno1d_w", checked_mul("fno1d_ch", out_ch, in_ch)?, n_modes)?;
    if in_re.len() != in_len
        || in_im.len() != in_len
        || out_re.len() != out_len
        || out_im.len() != out_len
        || w_re.len() != w_len
        || w_im.len() != w_len
    {
        return Err(bounds_err(
            "spectral_mul_1d",
            out_len,
            out_re.len(),
            "1D spectral buffer mismatch".to_owned(),
        ));
    }
    validate_finite_slice("fno1d_in_re", in_re)?;
    validate_finite_slice("fno1d_in_im", in_im)?;
    validate_finite_slice("fno1d_w_re", w_re)?;
    validate_finite_slice("fno1d_w_im", w_im)?;
    out_re.fill(0.0);
    out_im.fill(0.0);
    for oc in 0..out_ch {
        for m in 0..n_modes {
            let mut acc_re = 0.0_f32;
            let mut acc_im = 0.0_f32;
            for ic in 0..in_ch {
                let x_idx = ic * n_modes_in + m;
                let w_idx = (oc * in_ch + ic) * n_modes + m;
                let xr = in_re[x_idx];
                let xi = in_im[x_idx];
                let wr = w_re[w_idx];
                let wi = w_im[w_idx];
                acc_re += xr * wr - xi * wi;
                acc_im += xr * wi + xi * wr;
            }
            out_re[oc * n_modes_out + m] = acc_re;
            out_im[oc * n_modes_out + m] = acc_im;
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
#[expect(
    clippy::too_many_arguments,
    reason = "matches jero-kernels-rvv spectral_mul_2d_f32 signature"
)]
pub(crate) fn spectral_mul_2d_f32(
    out_re: &mut [f32],
    out_im: &mut [f32],
    in_re: &[f32],
    in_im: &[f32],
    w_re: &[f32],
    w_im: &[f32],
    in_ch: usize,
    out_ch: usize,
    h: usize,
    w: usize,
    modes_h: usize,
    modes_w: usize,
) -> Result<(), K3Error> {
    if in_ch == 0 || out_ch == 0 || h == 0 || w == 0 || modes_h > h || modes_w > w {
        return Err(bounds_err(
            "spectral_mul_2d",
            h.max(w),
            modes_h.max(modes_w),
            "invalid 2D spectral contraction dimensions".to_owned(),
        ));
    }
    let hw = checked_mul("fno2d_hw", h, w)?;
    let mhw = checked_mul("fno2d_mhw", modes_h, modes_w)?;
    let in_len = checked_mul("fno2d_in", in_ch, hw)?;
    let out_len = checked_mul("fno2d_out", out_ch, hw)?;
    let w_len = checked_mul("fno2d_w", checked_mul("fno2d_ch", out_ch, in_ch)?, mhw)?;
    if in_re.len() != in_len
        || in_im.len() != in_len
        || out_re.len() != out_len
        || out_im.len() != out_len
        || w_re.len() != w_len
        || w_im.len() != w_len
    {
        return Err(bounds_err(
            "spectral_mul_2d",
            out_len,
            out_re.len(),
            "2D spectral buffer mismatch".to_owned(),
        ));
    }
    validate_finite_slice("fno2d_in_re", in_re)?;
    validate_finite_slice("fno2d_in_im", in_im)?;
    validate_finite_slice("fno2d_w_re", w_re)?;
    validate_finite_slice("fno2d_w_im", w_im)?;
    out_re.fill(0.0);
    out_im.fill(0.0);
    for oc in 0..out_ch {
        for my in 0..modes_h {
            for mx in 0..modes_w {
                let mut acc_re = 0.0_f32;
                let mut acc_im = 0.0_f32;
                for ic in 0..in_ch {
                    let x_idx = (ic * h + my) * w + mx;
                    let w_idx = ((oc * in_ch + ic) * modes_h + my) * modes_w + mx;
                    let xr = in_re[x_idx];
                    let xi = in_im[x_idx];
                    let wr = w_re[w_idx];
                    let wi = w_im[w_idx];
                    acc_re += xr * wr - xi * wi;
                    acc_im += xr * wi + xi * wr;
                }
                let o_idx = (oc * h + my) * w + mx;
                out_re[o_idx] = acc_re;
                out_im[o_idx] = acc_im;
            }
        }
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
pub(crate) fn stft_hann_f32(
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    signal: &[f32],
    n_fft: usize,
    hop_length: usize,
    n_frames: usize,
) -> Result<(), K3Error> {
    if n_fft < 2
        || !n_fft.is_power_of_two()
        || hop_length == 0
        || hop_length > n_fft
        || n_frames == 0
    {
        return Err(bounds_err(
            "stft_hann",
            n_fft,
            hop_length,
            "invalid STFT parameters".to_owned(),
        ));
    }
    let n_bins = n_fft / 2 + 1;
    let out_len = checked_mul("stft_out", n_frames, n_bins)?;
    let req_sig = (n_frames - 1)
        .checked_mul(hop_length)
        .and_then(|v| v.checked_add(n_fft))
        .ok_or_else(|| bounds_err("stft_sig", 0, 0, "STFT signal length overflow".to_owned()))?;
    if spec_re.len() != out_len || spec_im.len() != out_len || signal.len() < req_sig {
        return Err(bounds_err(
            "stft_hann",
            out_len,
            spec_re.len(),
            "STFT buffer length mismatch".to_owned(),
        ));
    }
    validate_finite_slice("stft_signal", signal)?;
    #[expect(clippy::cast_precision_loss, reason = "n_fft fits in f32")]
    let inv_n = 1.0_f32 / (n_fft as f32);
    for frame in 0..n_frames {
        let start = frame * hop_length;
        for bin in 0..n_bins {
            let mut re = 0.0_f32;
            let mut im = 0.0_f32;
            for n in 0..n_fft {
                #[expect(clippy::cast_precision_loss, reason = "n and bin fit in f32")]
                let win = 0.5_f32 * (1.0_f32 - (core::f32::consts::TAU * (n as f32) * inv_n).cos());
                #[expect(clippy::cast_precision_loss, reason = "n and bin fit in f32")]
                let angle = core::f32::consts::TAU * (bin as f32) * (n as f32) * inv_n;
                let s = signal[start + n] * win;
                let (sin_a, cos_a) = angle.sin_cos();
                re += s * cos_a;
                im -= s * sin_a;
            }
            let idx = frame * n_bins + bin;
            spec_re[idx] = re;
            spec_im[idx] = im;
        }
    }
    Ok(())
}
