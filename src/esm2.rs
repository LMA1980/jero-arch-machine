//! Biomolecular protein language model (`ESM-2`) recipe with canonical 33-token IUPAC
//! amino-acid vocabulary, Pre-LN `RoPE` multi-head residue attention, APC-corrected symmetric
//! contact-map prediction, and pooled sequence property regression heads.
//!
//! Covers M12 issues `#31`–`#33`.

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelMetadata, ModelWeights, QuantType};

use crate::common::{
    bounds_err, checked_mul, dequantize_all_finite, dot_slice, layernorm_seq, mismatch_err,
    softmax_inplace, validate_finite_slice, validate_quant_and_arch,
};
use crate::kernels_compat::{
    apply_rope_inplace, gelu_inplace_f32, is_supported_quant, layernorm_f32,
};

/// Canonical `ESM-2` vocabulary size (`33` IUPAC + special tokens).
pub const ESM2_VOCAB_SIZE: usize = 33;

/// Special token ID for `<cls>` (start of sequence).
pub const ESM2_CLS_TOKEN_ID: u32 = 0;
/// Special token ID for `<pad>`.
pub const ESM2_PAD_TOKEN_ID: u32 = 1;
/// Special token ID for `<eos>` (end of sequence).
pub const ESM2_EOS_TOKEN_ID: u32 = 2;
/// Special token ID for `<unk>`.
pub const ESM2_UNK_TOKEN_ID: u32 = 3;
/// Special token ID for `<mask>`.
pub const ESM2_MASK_TOKEN_ID: u32 = 32;

/// Canonical 33-token `ESM-2` IUPAC amino-acid table (`0..33`).
const ESM2_TOKENS: [&str; ESM2_VOCAB_SIZE] = [
    "<cls>", "<pad>", "<eos>", "<unk>", "L", "A", "G", "V", "S", "E", "R", "T", "I", "D", "P", "K",
    "Q", "N", "F", "Y", "M", "H", "W", "C", "X", "B", "U", "Z", "O", ".", "-", "<null_1>",
    "<mask>",
];

/// Unknown-residue handling policy for [`encode_amino_acid_sequence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AminoAcidPolicy {
    /// Reject any unrecognized character with [`K3Error::TensorBoundsError`].
    StrictError,
    /// Map unrecognized characters deterministically to `<unk>` (`3`).
    MapUnknownToUnk,
}

/// Output head produced by [`Esm2ProteinRecipe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Esm2OutputMode {
    /// Per-residue hidden embeddings `[seq_len * d_model]`.
    ResidueEmbeddings,
    /// Symmetrized APC-corrected contact-map probabilities `[seq_len * seq_len]`.
    ContactMap,
    /// Mean-pooled sequence property regression scalar(s) `[num_properties]`.
    SequenceProperty,
}

/// Structured outputs from [`Esm2ProteinRecipe::forward_full`].
#[derive(Debug, Clone, PartialEq)]
pub struct Esm2Output {
    /// Residue sequence length including optional `<cls>` / `<eos>` tokens.
    pub seq_len: usize,
    /// Hidden width per residue.
    pub d_model: usize,
    /// Per-residue final hidden embeddings `[seq_len * d_model]`.
    pub residue_embeddings: Vec<f32>,
    /// Symmetrized APC-corrected contact probabilities in `(0, 1)`, shape `[seq_len * seq_len]`.
    pub contact_map: Vec<f32>,
    /// Pooled sequence property regression scores `[num_properties]`.
    pub properties: Vec<f32>,
}

/// Maps a single ASCII amino-acid symbol to its canonical `ESM-2` token ID.
#[must_use]
pub fn amino_acid_to_token_id(ch: char) -> Option<u32> {
    let upper = ch.to_ascii_uppercase();
    match upper {
        'L' => Some(4),
        'A' => Some(5),
        'G' => Some(6),
        'V' => Some(7),
        'S' => Some(8),
        'E' => Some(9),
        'R' => Some(10),
        'T' => Some(11),
        'I' => Some(12),
        'D' => Some(13),
        'P' => Some(14),
        'K' => Some(15),
        'Q' => Some(16),
        'N' => Some(17),
        'F' => Some(18),
        'Y' => Some(19),
        'M' => Some(20),
        'H' => Some(21),
        'W' => Some(22),
        'C' => Some(23),
        'X' => Some(24),
        'B' => Some(25),
        'U' => Some(26),
        'Z' => Some(27),
        'O' => Some(28),
        '.' => Some(29),
        '-' => Some(30),
        _ => None,
    }
}

/// Returns the canonical token string for `token_id` in `0..33`.
#[must_use]
pub fn token_id_to_symbol(token_id: u32) -> Option<&'static str> {
    ESM2_TOKENS.get(token_id as usize).copied()
}

/// Encodes an amino-acid sequence string into canonical `ESM-2` token IDs wrapped with
/// `<cls>` (`0`) and `<eos>` (`2`) when `add_special_tokens` is `true`.
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] if the sequence is empty or contains an invalid residue
/// character under [`AminoAcidPolicy::StrictError`].
pub fn encode_amino_acid_sequence(
    sequence: &str,
    add_special_tokens: bool,
    policy: AminoAcidPolicy,
) -> Result<Vec<u32>, K3Error> {
    if sequence.is_empty() {
        return Err(bounds_err(
            "esm2_sequence",
            1,
            0,
            "amino-acid sequence cannot be empty".to_owned(),
        ));
    }
    let mut ids = Vec::with_capacity(sequence.len() + if add_special_tokens { 2 } else { 0 });
    if add_special_tokens {
        ids.push(ESM2_CLS_TOKEN_ID);
    }
    for (idx, ch) in sequence.chars().enumerate() {
        match (amino_acid_to_token_id(ch), policy) {
            (Some(id), _) => ids.push(id),
            (None, AminoAcidPolicy::MapUnknownToUnk) => ids.push(ESM2_UNK_TOKEN_ID),
            (None, AminoAcidPolicy::StrictError) => {
                return Err(bounds_err(
                    "esm2_sequence",
                    idx,
                    0,
                    format!("invalid IUPAC amino-acid character '{ch}' at position {idx}"),
                ));
            }
        }
    }
    if add_special_tokens {
        ids.push(ESM2_EOS_TOKEN_ID);
    }
    Ok(ids)
}

/// Zero-KV `ESM-2` Pre-LN `RoPE` protein transformer recipe.
#[derive(Debug, Clone, PartialEq)]
pub struct Esm2ProteinRecipe {
    /// Vocabulary size (defaults to [`ESM2_VOCAB_SIZE`] = `33`).
    pub vocab_size: usize,
    /// Hidden embedding width (`d_model`).
    pub d_model: usize,
    /// Number of attention heads (`d_model % num_heads == 0`, even `head_dim`).
    pub num_heads: usize,
    /// Number of transformer encoder layers.
    pub num_layers: usize,
    /// Feed-forward intermediate width.
    pub ffn_dim: usize,
    /// Maximum sequence length including special tokens.
    pub max_seq_len: usize,
    /// `RoPE` frequency base.
    pub rope_theta: f32,
    /// `LayerNorm` epsilon.
    pub norm_eps: f32,
    /// Number of sequence property regression targets.
    pub num_properties: usize,
    /// Output head emitted by [`ArchRecipe::forward_classify`].
    pub output_mode: Esm2OutputMode,
}

impl Default for Esm2ProteinRecipe {
    fn default() -> Self {
        Self {
            vocab_size: ESM2_VOCAB_SIZE,
            d_model: 8,
            num_heads: 2,
            num_layers: 1,
            ffn_dim: 16,
            max_seq_len: 1024,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
            num_properties: 1,
            output_mode: Esm2OutputMode::ContactMap,
        }
    }
}

impl Esm2ProteinRecipe {
    /// Creates a new `Esm2ProteinRecipe` with explicit model geometry.
    #[must_use]
    pub fn new(
        d_model: usize,
        num_heads: usize,
        num_layers: usize,
        ffn_dim: usize,
        max_seq_len: usize,
    ) -> Self {
        Self {
            d_model,
            num_heads,
            num_layers,
            ffn_dim,
            max_seq_len,
            ..Self::default()
        }
    }

    /// Validates static `ESM-2` geometry invariants.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if dimensions, head divisibility, or `rope_theta` are invalid.
    pub fn validate_config(&self) -> Result<(), K3Error> {
        if self.vocab_size == 0
            || self.d_model == 0
            || self.num_heads == 0
            || self.num_layers == 0
            || self.ffn_dim == 0
            || self.max_seq_len == 0
            || self.num_properties == 0
        {
            return Err(mismatch_err(
                self.architecture_id(),
                "ESM-2 dimensions must all be non-zero",
            ));
        }
        if self.d_model % self.num_heads != 0 {
            return Err(mismatch_err(
                self.architecture_id(),
                format!(
                    "ESM-2 d_model ({}) must be divisible by num_heads ({})",
                    self.d_model, self.num_heads
                ),
            ));
        }
        let head_dim = self.d_model / self.num_heads;
        if head_dim < 2 || head_dim % 2 != 0 {
            return Err(mismatch_err(
                self.architecture_id(),
                format!("ESM-2 head_dim ({head_dim}) must be even and >= 2 for RoPE"),
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(mismatch_err(
                self.architecture_id(),
                "rope_theta must be finite and > 0",
            ));
        }
        Ok(())
    }

    /// Executes the full `ESM-2` encoder, returning residue embeddings, APC-corrected symmetric
    /// contact-map probabilities, and pooled sequence property scores.
    ///
    /// # Errors
    /// Returns [`K3Error`] if token IDs are out of vocabulary, sequence bounds are exceeded, or any
    /// required weight tensor is missing, malformed, or non-finite.
    #[expect(
        clippy::too_many_lines,
        reason = "executes embedding lookup, Pre-LN RoPE transformer stack, APC contact head, and property regression"
    )]
    pub fn forward_full(
        &self,
        tokens: &[u32],
        weights: &dyn ModelWeights,
    ) -> Result<Esm2Output, K3Error> {
        self.validate_config()?;
        let seq_len = tokens.len();
        if seq_len == 0 || seq_len > self.max_seq_len {
            return Err(bounds_err(
                "esm2_tokens",
                self.max_seq_len,
                seq_len,
                format!(
                    "ESM-2 sequence length {seq_len} outside 1..={}",
                    self.max_seq_len
                ),
            ));
        }
        for (idx, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.vocab_size {
                return Err(bounds_err(
                    "esm2_tokens",
                    self.vocab_size,
                    tok as usize,
                    format!(
                        "token id {tok} at position {idx} >= vocab_size {}",
                        self.vocab_size
                    ),
                ));
            }
        }

        let d_model = self.d_model;
        let head_dim = d_model / self.num_heads;
        let emb_table = dequantize_all_finite(
            &weights.tensor("esm2.embed_tokens.weight")?,
            "esm2.embed_tokens.weight",
        )?;
        let req_emb = checked_mul("esm2_emb", self.vocab_size, d_model)?;
        if emb_table.len() != req_emb {
            return Err(bounds_err(
                "esm2.embed_tokens.weight",
                req_emb,
                emb_table.len(),
                "ESM-2 embedding table shape mismatch".to_owned(),
            ));
        }

        let total_hd = checked_mul("esm2_hidden", seq_len, d_model)?;
        let mut hidden = vec![0.0_f32; total_hd];
        for (t, &tok) in tokens.iter().enumerate() {
            let src = &emb_table[(tok as usize) * d_model..((tok as usize) + 1) * d_model];
            hidden[t * d_model..(t + 1) * d_model].copy_from_slice(src);
        }

        let mut last_attn = vec![0.0_f32; self.num_heads * seq_len * seq_len];
        let mut normed = vec![0.0_f32; total_hd];
        let mut q_buf = vec![0.0_f32; total_hd];
        let mut k_buf = vec![0.0_f32; total_hd];
        let mut v_buf = vec![0.0_f32; total_hd];
        let mut attn_out = vec![0.0_f32; total_hd];
        let mut scores = vec![0.0_f32; seq_len];

        for layer in 0..self.num_layers {
            let prefix = format!("esm2.layers.{layer}");
            let ln1_w = require_1d(weights, &format!("{prefix}.ln1.weight"), d_model)?;
            let ln1_b = require_1d_or_zero(weights, &format!("{prefix}.ln1.bias"), d_model);
            layernorm_seq(
                &mut normed,
                &hidden,
                seq_len,
                d_model,
                &ln1_w,
                &ln1_b,
                self.norm_eps,
            )?;

            let wq = require_2d(
                weights,
                &format!("{prefix}.attn.q.weight"),
                d_model,
                d_model,
            )?;
            let wk = require_2d(
                weights,
                &format!("{prefix}.attn.k.weight"),
                d_model,
                d_model,
            )?;
            let wv = require_2d(
                weights,
                &format!("{prefix}.attn.v.weight"),
                d_model,
                d_model,
            )?;
            let wo = require_2d(
                weights,
                &format!("{prefix}.attn.o.weight"),
                d_model,
                d_model,
            )?;

            linear_rows(&mut q_buf, &normed, &wq, seq_len, d_model, d_model);
            linear_rows(&mut k_buf, &normed, &wk, seq_len, d_model, d_model);
            linear_rows(&mut v_buf, &normed, &wv, seq_len, d_model, d_model);

            // Apply RoPE per residue position.
            for t in 0..seq_len {
                let range = t * d_model..(t + 1) * d_model;
                apply_rope_inplace(
                    &mut q_buf[range.clone()],
                    head_dim,
                    t,
                    seq_len,
                    self.rope_theta,
                )?;
                apply_rope_inplace(&mut k_buf[range], head_dim, t, seq_len, self.rope_theta)?;
            }

            #[expect(clippy::cast_precision_loss, reason = "head_dim fits cleanly in f32")]
            let scale = 1.0_f32 / (head_dim as f32).sqrt();
            attn_out.fill(0.0);
            for hd in 0..self.num_heads {
                let h_off = hd * head_dim;
                for qi in 0..seq_len {
                    let q_vec = &q_buf[qi * d_model + h_off..qi * d_model + h_off + head_dim];
                    for (kj, slot) in scores.iter_mut().enumerate() {
                        let k_vec = &k_buf[kj * d_model + h_off..kj * d_model + h_off + head_dim];
                        *slot = dot_slice(q_vec, k_vec) * scale;
                    }
                    softmax_inplace(&mut scores)?;
                    let map_base = (hd * seq_len + qi) * seq_len;
                    last_attn[map_base..map_base + seq_len].copy_from_slice(&scores);
                    let dst = &mut attn_out[qi * d_model + h_off..qi * d_model + h_off + head_dim];
                    for (kj, &w_ij) in scores.iter().enumerate() {
                        let v_vec = &v_buf[kj * d_model + h_off..kj * d_model + h_off + head_dim];
                        for (out_el, &vv) in dst.iter_mut().zip(v_vec.iter()) {
                            *out_el += w_ij * vv;
                        }
                    }
                }
            }
            let mut proj_o = vec![0.0_f32; total_hd];
            linear_rows(&mut proj_o, &attn_out, &wo, seq_len, d_model, d_model);
            for (dst, &delta) in hidden.iter_mut().zip(proj_o.iter()) {
                *dst += delta;
            }

            // Pre-LN FFN with GELU.
            let ln2_w = require_1d(weights, &format!("{prefix}.ln2.weight"), d_model)?;
            let ln2_b = require_1d_or_zero(weights, &format!("{prefix}.ln2.bias"), d_model);
            layernorm_seq(
                &mut normed,
                &hidden,
                seq_len,
                d_model,
                &ln2_w,
                &ln2_b,
                self.norm_eps,
            )?;
            let fc1_w = require_2d(
                weights,
                &format!("{prefix}.ffn.fc1.weight"),
                self.ffn_dim,
                d_model,
            )?;
            let fc2_w = require_2d(
                weights,
                &format!("{prefix}.ffn.fc2.weight"),
                d_model,
                self.ffn_dim,
            )?;
            let mut mid = vec![0.0_f32; checked_mul("esm2_ffn_mid", seq_len, self.ffn_dim)?];
            linear_rows(&mut mid, &normed, &fc1_w, seq_len, d_model, self.ffn_dim);
            gelu_inplace_f32(&mut mid)?;
            let mut ffn_out = vec![0.0_f32; total_hd];
            linear_rows(&mut ffn_out, &mid, &fc2_w, seq_len, self.ffn_dim, d_model);
            for (dst, &delta) in hidden.iter_mut().zip(ffn_out.iter()) {
                *dst += delta;
            }
        }

        if weights.contains_tensor("esm2.final_norm.weight") {
            let fn_w = require_1d(weights, "esm2.final_norm.weight", d_model)?;
            let fn_b = require_1d_or_zero(weights, "esm2.final_norm.bias", d_model);
            let mut out_norm = vec![0.0_f32; d_model];
            for row in hidden.chunks_exact_mut(d_model) {
                layernorm_f32(&mut out_norm, row, Some(&fn_w), Some(&fn_b), self.norm_eps)?;
                row.copy_from_slice(&out_norm);
            }
        }

        // Contact-map head with symmetrization + APC correction.
        let contact_w = require_1d(weights, "esm2.contact_head.weight", self.num_heads)?;
        let contact_b = weights
            .tensor("esm2.contact_head.bias")
            .ok()
            .and_then(|v| dequantize_all_finite(&v, "esm2.contact_head.bias").ok())
            .and_then(|v| v.first().copied())
            .unwrap_or(0.0_f32);
        let contact_map =
            compute_apc_contact_map(&last_attn, self.num_heads, seq_len, &contact_w, contact_b)?;

        // Mean-pooled sequence property regression head.
        let mut pooled = vec![0.0_f32; d_model];
        for row in hidden.chunks_exact(d_model) {
            for (dst, &val) in pooled.iter_mut().zip(row.iter()) {
                *dst += val;
            }
        }
        #[expect(clippy::cast_precision_loss, reason = "seq_len fits in f32")]
        let inv_l = 1.0_f32 / (seq_len as f32);
        for dst in &mut pooled {
            *dst *= inv_l;
        }
        let prop_w = require_2d(
            weights,
            "esm2.property_head.weight",
            self.num_properties,
            d_model,
        )?;
        let prop_b = require_1d_or_zero(weights, "esm2.property_head.bias", self.num_properties);
        let mut properties = vec![0.0_f32; self.num_properties];
        for (p_idx, slot) in properties.iter_mut().enumerate() {
            *slot =
                dot_slice(&prop_w[p_idx * d_model..(p_idx + 1) * d_model], &pooled) + prop_b[p_idx];
        }

        validate_finite_slice("esm2_residue_embeddings", &hidden)?;
        validate_finite_slice("esm2_contact_map", &contact_map)?;
        validate_finite_slice("esm2_properties", &properties)?;

        Ok(Esm2Output {
            seq_len,
            d_model,
            residue_embeddings: hidden,
            contact_map,
            properties,
        })
    }
}

impl ArchRecipe for Esm2ProteinRecipe {
    fn architecture_id(&self) -> &'static str {
        "esm2"
    }

    fn requires_kv_cache(&self) -> bool {
        false
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_quant(quant)
    }

    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        validate_quant_and_arch(self, metadata, weights)?;
        let _ = weights.tensor("esm2.embed_tokens.weight")?;
        let _ = weights.tensor("esm2.contact_head.weight")?;
        let _ = weights.tensor("esm2.property_head.weight")?;
        Ok(())
    }

    fn prefill_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture_id(),
            "zero-KV ESM-2 recipe does not support autoregressive prefill_step",
        ))
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture_id(),
            "zero-KV ESM-2 recipe does not support autoregressive decode_step",
        ))
    }

    fn forward_classify(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let out = self.forward_full(ctx.prompt_tokens(), weights)?;
        let slice = match self.output_mode {
            Esm2OutputMode::ResidueEmbeddings => &out.residue_embeddings,
            Esm2OutputMode::ContactMap => &out.contact_map,
            Esm2OutputMode::SequenceProperty => &out.properties,
        };
        let logits = ctx.logits_mut();
        if logits.len() < slice.len() {
            return Err(bounds_err(
                "logits",
                slice.len(),
                logits.len(),
                "output logits buffer too small for ESM-2 output".to_owned(),
            ));
        }
        logits[..slice.len()].copy_from_slice(slice);
        Ok(())
    }
}

/// Applies symmetrization, Average Product Correction (APC), linear head combination, and sigmoid
/// to produce symmetric contact probabilities in `(0, 1)`.
fn compute_apc_contact_map(
    attn_maps: &[f32],
    num_heads: usize,
    seq_len: usize,
    head_weights: &[f32],
    bias: f32,
) -> Result<Vec<f32>, K3Error> {
    let ll = checked_mul("esm2_contact_ll", seq_len, seq_len)?;
    let mut combined = vec![0.0_f32; ll];
    let mut sym_head = vec![0.0_f32; ll];
    #[expect(clippy::cast_precision_loss, reason = "seq_len fits cleanly in f32")]
    let l_f = seq_len as f32;

    for (hd, &w) in head_weights.iter().enumerate().take(num_heads) {
        let base = hd * ll;
        for i in 0..seq_len {
            for j in 0..seq_len {
                sym_head[i * seq_len + j] = f32::midpoint(
                    attn_maps[base + i * seq_len + j],
                    attn_maps[base + j * seq_len + i],
                );
            }
        }
        let mut row_means = vec![0.0_f32; seq_len];
        let mut global_sum = 0.0_f32;
        for i in 0..seq_len {
            let s: f32 = sym_head[i * seq_len..(i + 1) * seq_len].iter().sum();
            row_means[i] = s / l_f;
            global_sum += s;
        }
        let global_mean = global_sum / (l_f * l_f);
        for i in 0..seq_len {
            for j in 0..seq_len {
                let apc = if global_mean.abs() > 1e-12 {
                    sym_head[i * seq_len + j] - (row_means[i] * row_means[j]) / global_mean
                } else {
                    sym_head[i * seq_len + j]
                };
                combined[i * seq_len + j] += w * apc;
            }
        }
    }
    for val in &mut combined {
        let z = (*val + bias).clamp(-40.0, 40.0);
        *val = 1.0_f32 / (1.0_f32 + (-z).exp());
    }
    Ok(combined)
}

fn linear_rows(
    out: &mut [f32],
    inp: &[f32],
    weight: &[f32],
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) {
    for r in 0..rows {
        let x_row = &inp[r * in_dim..(r + 1) * in_dim];
        let dst = &mut out[r * out_dim..(r + 1) * out_dim];
        for (o, slot) in dst.iter_mut().enumerate() {
            *slot = dot_slice(x_row, &weight[o * in_dim..(o + 1) * in_dim]);
        }
    }
}

fn require_1d(
    weights: &dyn ModelWeights,
    name: &str,
    expected: usize,
) -> Result<Vec<f32>, K3Error> {
    let vals = dequantize_all_finite(&weights.tensor(name)?, name)?;
    if vals.len() != expected {
        return Err(bounds_err(
            name,
            expected,
            vals.len(),
            format!(
                "tensor '{name}' expected {expected} elements, got {}",
                vals.len()
            ),
        ));
    }
    Ok(vals)
}

fn require_1d_or_zero(weights: &dyn ModelWeights, name: &str, expected: usize) -> Vec<f32> {
    if weights.contains_tensor(name)
        && let Ok(v) = weights.tensor(name)
        && let Ok(vals) = dequantize_all_finite(&v, name)
        && vals.len() == expected
    {
        return vals;
    }
    vec![0.0_f32; expected]
}

fn require_2d(
    weights: &dyn ModelWeights,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, K3Error> {
    let expected = checked_mul(name, rows, cols)?;
    let vals = dequantize_all_finite(&weights.tensor(name)?, name)?;
    if vals.len() != expected {
        return Err(bounds_err(
            name,
            expected,
            vals.len(),
            format!(
                "tensor '{name}' expected {rows}x{cols} ({expected}) elements, got {}",
                vals.len()
            ),
        ));
    }
    Ok(vals)
}
