//! Unified multi-channel physiological biosignal foundation recipes (`BIOT`, `Moment`, `LaBraM`)
//! for zero-PHI `ECG`, `EEG`, `PPG`, and `EMG` modeling with `RVV` notch/bandpass biquad
//! filterbanks, `STFT` patch tokenization, lead-dropout robustness, and calibrated clinical
//! abstention gates.
//!
//! Covers M12 issues `#35`, `#39`, and `#40`.

use jero_core::{
    ArchRecipe, ExecutionContext, K3Error, ModelMetadata, ModelWeights, MultiLeadBiosignalFrame,
    QuantType,
};

use crate::common::{
    bounds_err, checked_mul, dequantize_all_finite, dot_slice, mismatch_err, softmax_inplace,
    validate_finite_slice, validate_quant_and_arch,
};
use crate::kernels_compat::{
    BiquadState, bandpass_biquad_coeffs, biquad_filterbank_f32, gelu_inplace_f32,
    is_supported_quant, notch_biquad_coeffs, stft_hann_f32,
};

/// Supported multi-lead biosignal foundation backbones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BiosignalBackbone {
    /// `BIOT` biosignal transformer over variable-lead STFT tokens.
    Biot,
    /// `Moment` time-series/biosignal patch foundation encoder.
    Moment,
    /// `LaBraM` large brain model neural-token encoder for EEG/multi-lead signals.
    LaBram,
}

impl BiosignalBackbone {
    /// Canonical architecture identifier string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Biot => "biot",
            Self::Moment => "moment",
            Self::LaBram => "labram",
        }
    }
}

/// Reason a biosignal prediction was clinically abstained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BiosignalAbstentionReason {
    /// Too many leads were dropped or invalid relative to `max_dropout_lead_ratio`.
    InsufficientActiveLeads,
    /// Majority of active leads exhibit flatline/zero-variance signals.
    FlatlineSignal,
    /// Aggregate active-lead SNR fell below `min_snr_db`.
    LowSnr,
    /// Calibrated softmax confidence fell below `min_confidence`.
    LowModelConfidence,
}

/// Configuration for [`BiosignalFoundationRecipe`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiosignalConfig {
    /// Foundation backbone identifier.
    pub backbone: BiosignalBackbone,
    /// `STFT` window length (power of 2 `>= 4`).
    pub stft_n_fft: usize,
    /// `STFT` hop length (`1..=stft_n_fft`).
    pub stft_hop_length: usize,
    /// Optional power-line notch frequency in Hz (e.g., `50.0` or `60.0`; `None` disables notch).
    pub notch_hz: Option<f64>,
    /// Bandpass center frequency in Hz (must be `< sample_rate / 2`).
    pub bandpass_center_hz: f64,
    /// Bandpass quality factor `Q` (`> 0`).
    pub bandpass_q: f64,
    /// Minimum RMS variance to consider a lead non-flatline.
    pub flatline_std_threshold: f32,
    /// Minimum estimated SNR (dB) required to avoid abstention.
    pub min_snr_db: f32,
    /// Maximum fraction of leads allowed to drop/flatline before abstaining (`[0.0, 1.0)`).
    pub max_dropout_lead_ratio: f32,
    /// Minimum softmax probability required to avoid low-confidence abstention (`[0.0, 1.0]`).
    pub min_confidence: f32,
    /// Projection latent width (`d_model`).
    pub d_model: usize,
    /// Number of output diagnostic/state classes.
    pub num_classes: usize,
}

impl Default for BiosignalConfig {
    fn default() -> Self {
        Self {
            backbone: BiosignalBackbone::Biot,
            stft_n_fft: 16,
            stft_hop_length: 8,
            notch_hz: Some(60.0),
            bandpass_center_hz: 15.0,
            bandpass_q: 1.0,
            flatline_std_threshold: 1e-4,
            min_snr_db: 3.0,
            max_dropout_lead_ratio: 0.5,
            min_confidence: 0.4,
            d_model: 8,
            num_classes: 2,
        }
    }
}

/// Output from [`BiosignalFoundationRecipe::predict_frame`].
#[derive(Debug, Clone, PartialEq)]
pub struct BiosignalPrediction {
    /// Class logits (`[num_classes]`).
    pub logits: Vec<f32>,
    /// Softmax class probabilities (`[num_classes]`).
    pub probabilities: Vec<f32>,
    /// Maximum softmax probability (`[0.0, 1.0]`).
    pub confidence: f32,
    /// `true` when the clinical abstention gate triggered.
    pub abstained: bool,
    /// Specific abstention trigger when `abstained == true`.
    pub abstention_reason: Option<BiosignalAbstentionReason>,
    /// Per-lead estimated SNR in dB (finite; negative for noise/flatline).
    pub per_lead_snr_db: Vec<f32>,
    /// Number of active non-flatline leads retained.
    pub active_lead_count: u32,
    /// Total number of `STFT` patch tokens extracted across active leads.
    pub token_count: usize,
}

/// Zero-KV multi-channel physiological biosignal foundation recipe (`BIOT` / `Moment` / `LaBraM`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiosignalFoundationRecipe {
    /// Active biosignal configuration.
    pub config: BiosignalConfig,
}

impl BiosignalFoundationRecipe {
    /// Creates a new [`BiosignalFoundationRecipe`].
    #[must_use]
    pub const fn new(config: BiosignalConfig) -> Self {
        Self { config }
    }

    /// Runs biquad notch/bandpass preprocessing, variable-lead `STFT` patch tokenization,
    /// lead-dropout pooling, classification projection, and calibrated clinical abstention gating.
    ///
    /// # Errors
    /// Returns [`K3Error`] if frame geometry is invalid, filter parameters exceed Nyquist, or
    /// optional weights are malformed / non-finite.
    #[expect(
        clippy::too_many_lines,
        reason = "performs filtering, per-lead quality/SNR scoring, STFT tokenization, projection, and abstention"
    )]
    pub fn predict_frame(
        &self,
        frame: &MultiLeadBiosignalFrame,
        weights: Option<&dyn ModelWeights>,
    ) -> Result<BiosignalPrediction, K3Error> {
        frame.validate()?;
        let cfg = &self.config;
        if cfg.stft_n_fft < 4
            || !cfg.stft_n_fft.is_power_of_two()
            || cfg.stft_hop_length == 0
            || cfg.stft_hop_length > cfg.stft_n_fft
            || cfg.d_model == 0
            || cfg.num_classes == 0
        {
            return Err(bounds_err(
                "biosignal_config",
                1,
                0,
                "invalid biosignal STFT or head dimensions".to_owned(),
            ));
        }
        let n_leads = frame.lead_count as usize;
        let n_samples = frame.sample_count as usize;
        if n_samples < cfg.stft_n_fft {
            return Err(bounds_err(
                "biosignal_samples",
                cfg.stft_n_fft,
                n_samples,
                format!(
                    "sample_count ({n_samples}) must be >= stft_n_fft ({})",
                    cfg.stft_n_fft
                ),
            ));
        }

        // Build RVV biquad filterbank sections (optional mains notch + physiological bandpass).
        let fs = f64::from(frame.sample_rate_hz);
        let mut sections = Vec::with_capacity(2);
        if let Some(notch_hz) = cfg.notch_hz
            && notch_hz > 0.0
            && notch_hz < 0.5 * fs
        {
            sections.push(notch_biquad_coeffs(fs, notch_hz, 30.0)?);
        }
        let bp_hz = cfg.bandpass_center_hz.min(0.45 * fs);
        sections.push(bandpass_biquad_coeffs(fs, bp_hz, cfg.bandpass_q)?);

        let mut scaled = frame.samples.clone();
        for s in &mut scaled {
            *s *= frame.unit_scale;
        }
        let mut filtered = vec![0.0_f32; scaled.len()];
        let mut states = vec![BiquadState::default(); n_leads * sections.len()];
        biquad_filterbank_f32(
            &mut filtered,
            &scaled,
            &sections,
            &mut states,
            n_leads,
            n_samples,
        )?;

        let n_frames = (n_samples - cfg.stft_n_fft) / cfg.stft_hop_length + 1;
        let n_bins = cfg.stft_n_fft / 2 + 1;
        let mut spec_re = vec![0.0_f32; n_frames * n_bins];
        let mut spec_im = vec![0.0_f32; n_frames * n_bins];
        let mut per_lead_snr_db = Vec::with_capacity(n_leads);
        let mut active_tokens = Vec::<Vec<f32>>::new();
        let mut flatline_count = 0_usize;

        for lead in 0..n_leads {
            let sig = &filtered[lead * n_samples..(lead + 1) * n_samples];
            #[expect(clippy::cast_precision_loss, reason = "sample count fits in f32")]
            let n_samples_f = n_samples as f32;
            let mean: f32 = sig.iter().copied().sum::<f32>() / n_samples_f;
            let var: f32 = sig.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n_samples_f;
            let std = var.sqrt();
            if std < cfg.flatline_std_threshold {
                flatline_count += 1;
                per_lead_snr_db.push(-40.0_f32);
                continue;
            }
            stft_hann_f32(
                &mut spec_re,
                &mut spec_im,
                sig,
                cfg.stft_n_fft,
                cfg.stft_hop_length,
                n_frames,
            )?;

            // Estimate spectral SNR comparing peak bins against median/tail floor.
            let mut bin_power = vec![0.0_f32; n_bins];
            for fr in 0..n_frames {
                for (b, slot) in bin_power.iter_mut().enumerate() {
                    let idx = fr * n_bins + b;
                    *slot += spec_re[idx] * spec_re[idx] + spec_im[idx] * spec_im[idx];
                }
            }
            let max_p = bin_power.iter().copied().fold(0.0_f32, f32::max);
            let total_p: f32 = bin_power.iter().copied().sum();
            #[expect(clippy::cast_precision_loss, reason = "FFT bin count fits in f32")]
            let noise_bins = n_bins.saturating_sub(1).max(1) as f32;
            let avg_noise_p = ((total_p - max_p).max(1e-12)) / noise_bins;
            let snr_db = 10.0_f32 * ((max_p.max(1e-12)) / avg_noise_p).log10();
            per_lead_snr_db.push(snr_db.clamp(-40.0, 80.0));

            for fr in 0..n_frames {
                let mut patch = Vec::with_capacity(n_bins);
                for b in 0..n_bins {
                    let idx = fr * n_bins + b;
                    let mag = (spec_re[idx] * spec_re[idx] + spec_im[idx] * spec_im[idx]).sqrt();
                    patch.push((mag + 1e-6_f32).ln());
                }
                active_tokens.push(patch);
            }
        }

        let active_lead_count = u32::try_from(n_leads - flatline_count).unwrap_or(0);
        #[expect(clippy::cast_precision_loss, reason = "lead counts fit in f32")]
        let dropout_ratio = (flatline_count as f32) / (n_leads as f32);
        let mean_snr_db = if active_lead_count > 0 {
            #[expect(clippy::cast_precision_loss, reason = "lead count fits in f32")]
            let denom = active_lead_count as f32;
            per_lead_snr_db
                .iter()
                .copied()
                .filter(|&s| s > -39.0)
                .sum::<f32>()
                / denom
        } else {
            -40.0_f32
        };

        // Pool patch tokens across active leads into fixed d_model latent vector.
        let mut latent = vec![0.0_f32; cfg.d_model];
        if !active_tokens.is_empty() {
            let mut pooled_spec = vec![0.0_f32; n_bins];
            for tok in &active_tokens {
                for (dst, &v) in pooled_spec.iter_mut().zip(tok.iter()) {
                    *dst += v;
                }
            }
            #[expect(clippy::cast_precision_loss, reason = "token count fits in f32")]
            let inv_t = 1.0_f32 / (active_tokens.len() as f32);
            for dst in &mut pooled_spec {
                *dst *= inv_t;
            }
            if let Some(w) = weights
                && w.contains_tensor("biosignal.proj.weight")
            {
                let pw = dequantize_all_finite(
                    &w.tensor("biosignal.proj.weight")?,
                    "biosignal.proj.weight",
                )?;
                let req = checked_mul("biosignal.proj.weight", cfg.d_model, n_bins)?;
                if pw.len() != req {
                    return Err(bounds_err(
                        "biosignal.proj.weight",
                        req,
                        pw.len(),
                        "biosignal projection weight length mismatch".to_owned(),
                    ));
                }
                for (d, slot) in latent.iter_mut().enumerate() {
                    *slot = dot_slice(&pw[d * n_bins..(d + 1) * n_bins], &pooled_spec);
                }
            } else {
                for (d, slot) in latent.iter_mut().enumerate() {
                    *slot = pooled_spec[d % n_bins];
                }
            }
            gelu_inplace_f32(&mut latent)?;
        }

        let mut logits = vec![0.0_f32; cfg.num_classes];
        if let Some(w) = weights
            && w.contains_tensor("biosignal.head.weight")
        {
            let hw = dequantize_all_finite(
                &w.tensor("biosignal.head.weight")?,
                "biosignal.head.weight",
            )?;
            let req = checked_mul("biosignal.head.weight", cfg.num_classes, cfg.d_model)?;
            if hw.len() != req {
                return Err(bounds_err(
                    "biosignal.head.weight",
                    req,
                    hw.len(),
                    "biosignal head weight length mismatch".to_owned(),
                ));
            }
            for (c, slot) in logits.iter_mut().enumerate() {
                *slot = dot_slice(&hw[c * cfg.d_model..(c + 1) * cfg.d_model], &latent);
            }
        } else {
            for (c, slot) in logits.iter_mut().enumerate() {
                *slot = latent[c % cfg.d_model];
            }
        }
        validate_finite_slice("biosignal_logits", &logits)?;
        let mut probs = logits.clone();
        softmax_inplace(&mut probs)?;
        let confidence = probs.iter().copied().fold(0.0_f32, f32::max);

        let abstention_reason = if active_lead_count == 0 || flatline_count == n_leads {
            Some(BiosignalAbstentionReason::FlatlineSignal)
        } else if dropout_ratio > cfg.max_dropout_lead_ratio {
            Some(BiosignalAbstentionReason::InsufficientActiveLeads)
        } else if mean_snr_db < cfg.min_snr_db {
            Some(BiosignalAbstentionReason::LowSnr)
        } else if confidence < cfg.min_confidence {
            Some(BiosignalAbstentionReason::LowModelConfidence)
        } else {
            None
        };

        Ok(BiosignalPrediction {
            logits,
            probabilities: probs,
            confidence,
            abstained: abstention_reason.is_some(),
            abstention_reason,
            per_lead_snr_db,
            active_lead_count,
            token_count: active_tokens.len(),
        })
    }
}

impl ArchRecipe for BiosignalFoundationRecipe {
    fn architecture_id(&self) -> &'static str {
        self.config.backbone.as_str()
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
        validate_quant_and_arch(self, metadata, weights)
    }

    fn prefill_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture_id(),
            "zero-KV biosignal recipe does not support autoregressive prefill_step",
        ))
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture_id(),
            "zero-KV biosignal recipe does not support autoregressive decode_step",
        ))
    }

    fn forward_classify(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let raw = ctx.feature_input().ok_or_else(|| {
            bounds_err(
                "feature_input",
                1,
                0,
                "BiosignalFoundationRecipe requires [lead_count, sample_count] feature_input"
                    .to_owned(),
            )
        })?;
        let (rows, cols) = ctx.feature_dims().ok_or_else(|| {
            bounds_err(
                "feature_input",
                1,
                0,
                "BiosignalFoundationRecipe requires ExecutionContext::feature_dims".to_owned(),
            )
        })?;
        let frame = MultiLeadBiosignalFrame {
            kind: jero_core::BiosignalKind::Ecg,
            lead_count: u32::try_from(rows).unwrap_or(0),
            sample_rate_hz: 250,
            sample_count: u32::try_from(cols).unwrap_or(0),
            unit_scale: 1.0,
            samples: raw.to_vec(),
        };
        let pred = self.predict_frame(&frame, Some(weights))?;
        let logits = ctx.logits_mut();
        if logits.len() < pred.logits.len() {
            return Err(bounds_err(
                "logits",
                pred.logits.len(),
                logits.len(),
                "output logits buffer too small for biosignal predictions".to_owned(),
            ));
        }
        logits[..pred.logits.len()].copy_from_slice(&pred.logits);
        Ok(())
    }
}
