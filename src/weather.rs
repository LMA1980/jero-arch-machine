//! `CorrDiff-mini` compact regional micro-weather downscaling and gridded environmental hazard
//! forecasting recipe with deterministic seeded sampling and mass-conservation bounds.
//!
//! Covers M12 issues `#35`, `#39`, and `#41`.

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelMetadata, ModelWeights, QuantType};

use crate::common::{
    bounds_err, checked_mul, dequantize_all_finite, mismatch_err, validate_finite_slice,
    validate_quant_and_arch,
};
use crate::kernels_compat::is_supported_quant;

/// Gridded meteorological field (`temperature_k`, `wind_u_ms`, `wind_v_ms`, `precipitation_mm_h`).
#[derive(Debug, Clone, PartialEq)]
pub struct MicroWeatherField {
    /// Grid width along `X` (`> 0`).
    pub width: u32,
    /// Grid height along `Y` (`> 0`).
    pub height: u32,
    /// Near-surface temperature in Kelvin (`> 0`).
    pub temperature_k: Vec<f32>,
    /// Zonal wind velocity `U` in `m/s`.
    pub wind_u_ms: Vec<f32>,
    /// Meridional wind velocity `V` in `m/s`.
    pub wind_v_ms: Vec<f32>,
    /// Precipitation rate in `mm/h` (`>= 0`).
    pub precipitation_mm_h: Vec<f32>,
}

impl MicroWeatherField {
    /// Validates grid dimensions, lengths, finiteness, positive temperature, and non-negative precipitation.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if any physical or structural bound is violated.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.width == 0 || self.height == 0 {
            return Err(bounds_err(
                "micro_weather",
                1,
                0,
                "weather grid width and height must be non-zero".to_owned(),
            ));
        }
        let n = checked_mul(
            "micro_weather_cells",
            self.width as usize,
            self.height as usize,
        )?;
        if self.temperature_k.len() != n
            || self.wind_u_ms.len() != n
            || self.wind_v_ms.len() != n
            || self.precipitation_mm_h.len() != n
        {
            return Err(bounds_err(
                "micro_weather",
                n,
                self.temperature_k.len(),
                "weather field buffer length mismatch".to_owned(),
            ));
        }
        validate_finite_slice("temperature_k", &self.temperature_k)?;
        validate_finite_slice("wind_u_ms", &self.wind_u_ms)?;
        validate_finite_slice("wind_v_ms", &self.wind_v_ms)?;
        validate_finite_slice("precipitation_mm_h", &self.precipitation_mm_h)?;
        if self.temperature_k.iter().any(|&t| t <= 0.0) {
            return Err(bounds_err(
                "temperature_k",
                n,
                0,
                "temperature_k must be strictly positive (Kelvin)".to_owned(),
            ));
        }
        if self.precipitation_mm_h.iter().any(|&p| p < 0.0) {
            return Err(bounds_err(
                "precipitation_mm_h",
                n,
                0,
                "precipitation_mm_h must be non-negative".to_owned(),
            ));
        }
        Ok(())
    }

    /// Computes domain-mean precipitation rate in `mm/h`.
    #[must_use]
    pub fn mean_precipitation(&self) -> f64 {
        if self.precipitation_mm_h.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.precipitation_mm_h.iter().map(|&v| f64::from(v)).sum();
        #[expect(clippy::cast_precision_loss, reason = "cell count fits in f64")]
        {
            sum / (self.precipitation_mm_h.len() as f64)
        }
    }
}

/// Environmental hazard alert classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeatherHazardKind {
    /// Surface temperature exceeds `heatwave_threshold_k`.
    Heatwave,
    /// Surface temperature falls below `freeze_threshold_k`.
    Freeze,
    /// Wind vector magnitude exceeds `high_wind_threshold_ms`.
    HighWind,
    /// Precipitation rate exceeds `heavy_precip_threshold_mm_h`.
    HeavyPrecipitation,
}

/// Single gridded hazard detection alert.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherHazardCell {
    /// Grid column index.
    pub x: u32,
    /// Grid row index.
    pub y: u32,
    /// Hazard classification.
    pub kind: WeatherHazardKind,
    /// Observed physical magnitude triggering the hazard.
    pub value: f32,
}

/// Configuration for [`CorrDiffMiniRecipe`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorrDiffMiniConfig {
    /// Integer spatial upsampling factor (`>= 2`).
    pub scale_factor: u32,
    /// Number of deterministic residual diffusion refinement steps (`>= 1`).
    pub diffusion_steps: u32,
    /// Deterministic PRNG seed for residual sampling.
    pub seed: u64,
    /// Residual noise amplitude (Kelvin / m/s / mm/h scaled).
    pub residual_scale: f32,
    /// Rescale fine non-negative precipitation to preserve coarse domain mean mass.
    pub enforce_precipitation_conservation: bool,
    /// Heatwave alert threshold in Kelvin.
    pub heatwave_threshold_k: f32,
    /// Freeze alert threshold in Kelvin.
    pub freeze_threshold_k: f32,
    /// High-wind alert threshold in `m/s`.
    pub high_wind_threshold_ms: f32,
    /// Heavy-precipitation alert threshold in `mm/h`.
    pub heavy_precip_threshold_mm_h: f32,
}

impl Default for CorrDiffMiniConfig {
    fn default() -> Self {
        Self {
            scale_factor: 2,
            diffusion_steps: 4,
            seed: 42,
            residual_scale: 0.05,
            enforce_precipitation_conservation: true,
            heatwave_threshold_k: 310.0,
            freeze_threshold_k: 273.15,
            high_wind_threshold_ms: 20.0,
            heavy_precip_threshold_mm_h: 10.0,
        }
    }
}

/// Output from [`CorrDiffMiniRecipe::downscale`].
#[derive(Debug, Clone, PartialEq)]
pub struct CorrDiffMiniResult {
    /// Downscaled high-resolution micro-weather field.
    pub field: MicroWeatherField,
    /// Detected environmental hazard cells.
    pub hazards: Vec<WeatherHazardCell>,
    /// Relative precipitation domain-mean conservation error `|mean_fine - mean_coarse| / max(mean_coarse, 1e-6)`.
    pub precip_mass_error_ratio: f64,
}

/// Zero-KV `CorrDiff-mini` regional micro-weather downscaling & hazard forecasting recipe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorrDiffMiniRecipe {
    /// Downscaling configuration.
    pub config: CorrDiffMiniConfig,
}

impl CorrDiffMiniRecipe {
    /// Creates a new [`CorrDiffMiniRecipe`].
    #[must_use]
    pub const fn new(config: CorrDiffMiniConfig) -> Self {
        Self { config }
    }

    /// Downscales a coarse [`MicroWeatherField`] by `config.scale_factor` using deterministic
    /// bilinear upsampling + seeded residual diffusion steps, enforcing physical bounds and
    /// precipitation mass conservation.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if the input field, config, or optional weights fail validation.
    #[expect(
        clippy::too_many_lines,
        reason = "performs upsampling, seeded diffusion refinement, mass conservation, and hazard scan"
    )]
    pub fn downscale(
        &self,
        coarse: &MicroWeatherField,
        weights: Option<&dyn ModelWeights>,
    ) -> Result<CorrDiffMiniResult, K3Error> {
        coarse.validate()?;
        let cfg = &self.config;
        if cfg.scale_factor < 1
            || cfg.diffusion_steps == 0
            || !cfg.residual_scale.is_finite()
            || cfg.residual_scale < 0.0
        {
            return Err(bounds_err(
                "corrdiff_config",
                1,
                0,
                "invalid CorrDiff-mini config".to_owned(),
            ));
        }

        let gain = if let Some(w) = weights
            && w.contains_tensor("corrdiff.residual_gain")
        {
            let vals = dequantize_all_finite(
                &w.tensor("corrdiff.residual_gain")?,
                "corrdiff.residual_gain",
            )?;
            vals.first().copied().unwrap_or(1.0_f32).clamp(0.0, 4.0)
        } else {
            1.0_f32
        };

        let cw = coarse.width as usize;
        let ch = coarse.height as usize;
        let fw = cw.checked_mul(cfg.scale_factor as usize).ok_or_else(|| {
            bounds_err("corrdiff_width", usize::MAX, 0, "width overflow".to_owned())
        })?;
        let fh = ch.checked_mul(cfg.scale_factor as usize).ok_or_else(|| {
            bounds_err(
                "corrdiff_height",
                usize::MAX,
                0,
                "height overflow".to_owned(),
            )
        })?;
        let n_fine = checked_mul("corrdiff_cells", fw, fh)?;

        let mut temp = bilinear_upsample(&coarse.temperature_k, cw, ch, fw, fh);
        let mut u = bilinear_upsample(&coarse.wind_u_ms, cw, ch, fw, fh);
        let mut v = bilinear_upsample(&coarse.wind_v_ms, cw, ch, fw, fh);
        let mut precip = bilinear_upsample(&coarse.precipitation_mm_h, cw, ch, fw, fh);

        let mut rng = SplitMix64::new(cfg.seed);
        #[expect(clippy::cast_precision_loss, reason = "diffusion_steps fits in f32")]
        let step_scale = cfg.residual_scale * gain / (cfg.diffusion_steps as f32).sqrt();
        for _step in 0..cfg.diffusion_steps {
            for i in 0..n_fine {
                temp[i] = (temp[i] + rng.next_signed() * step_scale).max(1.0_f32);
                u[i] += rng.next_signed() * step_scale;
                v[i] += rng.next_signed() * step_scale;
                precip[i] = (precip[i] + rng.next_signed() * step_scale).max(0.0_f32);
            }
        }

        let coarse_mean_p = coarse.mean_precipitation();
        if cfg.enforce_precipitation_conservation {
            if coarse_mean_p <= 1e-12 {
                precip.fill(0.0_f32);
            } else {
                let fine_sum: f64 = precip.iter().map(|&x| f64::from(x)).sum();
                #[expect(clippy::cast_precision_loss, reason = "cell count fits in f64")]
                let fine_mean = fine_sum / (n_fine as f64);
                if fine_mean > 1e-12 {
                    #[expect(clippy::cast_possible_truncation, reason = "mass ratio fits in f32")]
                    let scale = (coarse_mean_p / fine_mean) as f32;
                    for p in &mut precip {
                        *p = (*p * scale).max(0.0_f32);
                    }
                } else {
                    #[expect(clippy::cast_possible_truncation, reason = "mean precip fits in f32")]
                    precip.fill(coarse_mean_p as f32);
                }
            }
        }

        let field = MicroWeatherField {
            width: u32::try_from(fw).unwrap_or(u32::MAX),
            height: u32::try_from(fh).unwrap_or(u32::MAX),
            temperature_k: temp,
            wind_u_ms: u,
            wind_v_ms: v,
            precipitation_mm_h: precip,
        };
        field.validate()?;

        let fine_mean_p = field.mean_precipitation();
        let precip_mass_error_ratio = (fine_mean_p - coarse_mean_p).abs() / coarse_mean_p.max(1e-6);

        let mut hazards = Vec::new();
        for y in 0..fh {
            for x in 0..fw {
                let idx = y * fw + x;
                let xu = u32::try_from(x).unwrap_or(u32::MAX);
                let yu = u32::try_from(y).unwrap_or(u32::MAX);
                let t = field.temperature_k[idx];
                if t >= cfg.heatwave_threshold_k {
                    hazards.push(WeatherHazardCell {
                        x: xu,
                        y: yu,
                        kind: WeatherHazardKind::Heatwave,
                        value: t,
                    });
                } else if t <= cfg.freeze_threshold_k {
                    hazards.push(WeatherHazardCell {
                        x: xu,
                        y: yu,
                        kind: WeatherHazardKind::Freeze,
                        value: t,
                    });
                }
                let ws = (field.wind_u_ms[idx] * field.wind_u_ms[idx]
                    + field.wind_v_ms[idx] * field.wind_v_ms[idx])
                    .sqrt();
                if ws >= cfg.high_wind_threshold_ms {
                    hazards.push(WeatherHazardCell {
                        x: xu,
                        y: yu,
                        kind: WeatherHazardKind::HighWind,
                        value: ws,
                    });
                }
                let pr = field.precipitation_mm_h[idx];
                if pr >= cfg.heavy_precip_threshold_mm_h {
                    hazards.push(WeatherHazardCell {
                        x: xu,
                        y: yu,
                        kind: WeatherHazardKind::HeavyPrecipitation,
                        value: pr,
                    });
                }
            }
        }

        Ok(CorrDiffMiniResult {
            field,
            hazards,
            precip_mass_error_ratio,
        })
    }
}

impl ArchRecipe for CorrDiffMiniRecipe {
    fn architecture_id(&self) -> &'static str {
        "corrdiff-mini"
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
            "zero-KV CorrDiff-mini recipe does not support autoregressive prefill_step",
        ))
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture_id(),
            "zero-KV CorrDiff-mini recipe does not support autoregressive decode_step",
        ))
    }

    fn forward_classify(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let grid = ctx.pde_grid().ok_or_else(|| {
            bounds_err(
                "pde_grid",
                1,
                0,
                "CorrDiffMiniRecipe requires a 4-channel PdeGridTensor (T, U, V, precip)"
                    .to_owned(),
            )
        })?;
        if grid.channels() != 4 {
            return Err(bounds_err(
                "pde_grid.channels",
                4,
                grid.channels() as usize,
                "CorrDiff-mini expects 4 meteorological channels (T, U, V, precip)".to_owned(),
            ));
        }
        let [nx, ny, _nz] = grid.axis_dims();
        let cells = checked_mul("corrdiff_in_cells", nx as usize, ny as usize)?;
        let vals = grid.values();
        let coarse = MicroWeatherField {
            width: nx,
            height: ny,
            temperature_k: vals[0..cells].to_vec(),
            wind_u_ms: vals[cells..2 * cells].to_vec(),
            wind_v_ms: vals[2 * cells..3 * cells].to_vec(),
            precipitation_mm_h: vals[3 * cells..4 * cells].to_vec(),
        };
        let res = self.downscale(&coarse, Some(weights))?;
        let out_cells = (res.field.width as usize) * (res.field.height as usize);
        let needed = out_cells * 4;
        let logits = ctx.logits_mut();
        if logits.len() < needed {
            return Err(bounds_err(
                "logits",
                needed,
                logits.len(),
                "output logits buffer too small for downscaled weather grid".to_owned(),
            ));
        }
        logits[0..out_cells].copy_from_slice(&res.field.temperature_k);
        logits[out_cells..2 * out_cells].copy_from_slice(&res.field.wind_u_ms);
        logits[2 * out_cells..3 * out_cells].copy_from_slice(&res.field.wind_v_ms);
        logits[3 * out_cells..4 * out_cells].copy_from_slice(&res.field.precipitation_mm_h);
        Ok(())
    }
}

#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "grid dimensions fit cleanly in f32 and interpolated coordinates are clamped non-negative"
)]
fn bilinear_upsample(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; dw * dh];
    for y in 0..dh {
        let fy = if dh > 1 && sh > 1 {
            (y as f32) * ((sh - 1) as f32) / ((dh - 1) as f32)
        } else {
            0.0_f32
        };
        let y0 = (fy.floor() as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - (y0 as f32);
        for x in 0..dw {
            let fx = if dw > 1 && sw > 1 {
                (x as f32) * ((sw - 1) as f32) / ((dw - 1) as f32)
            } else {
                0.0_f32
            };
            let x0 = (fx.floor() as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - (x0 as f32);
            let v00 = src[y0 * sw + x0];
            let v10 = src[y0 * sw + x1];
            let v01 = src[y1 * sw + x0];
            let v11 = src[y1 * sw + x1];
            let top = v00 + (v10 - v00) * tx;
            let bot = v01 + (v11 - v01) * tx;
            out[y * dw + x] = top + (bot - top) * ty;
        }
    }
    out
}

#[derive(Debug, Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a deterministic value uniformly distributed in `[-1.0, 1.0]`.
    fn next_signed(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        #[expect(
            clippy::cast_precision_loss,
            reason = "24-bit integer fits exactly in f32"
        )]
        let unit = (bits as f32) / ((1_u32 << 24) as f32);
        unit * 2.0_f32 - 1.0_f32
    }
}
