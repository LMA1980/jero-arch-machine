//! 1D and 2D Fourier Neural Operator (`FNO`) recipes for gridded PDE spatiotemporal forecasting
//! with Nyquist mode-bound validation, zero-KV execution, and finite-bounds certification.
//!
//! Covers M12 issues `#31`, `#32`, and `#34`.

use core::f32::consts::TAU;

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelMetadata, ModelWeights, QuantType};

use crate::common::{
    bounds_err, checked_mul, dequantize_all_finite, mismatch_err, validate_finite_slice,
    validate_quant_and_arch,
};
use crate::kernels_compat::{
    gelu_inplace_f32, is_supported_quant, spectral_mul_1d_f32, spectral_mul_2d_f32,
};

/// Spatial dimensionality of a [`FourierNeuralOperatorRecipe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FnoDimension {
    /// 1D periodic/gridded PDE (e.g. Burgers equation).
    OneD,
    /// 2D periodic/gridded PDE (e.g. 2D advection / Navier-Stokes).
    TwoD,
}

/// Zero-KV 1D/2D Fourier Neural Operator (`lifting -> [spectral_conv + 1x1 residual + GELU] x L -> projection`).
#[derive(Debug, Clone, PartialEq)]
pub struct FourierNeuralOperatorRecipe {
    /// Spatial dimension (`OneD` or `TwoD`).
    pub dimension: FnoDimension,
    /// Input field channel count.
    pub in_channels: usize,
    /// Output field channel count.
    pub out_channels: usize,
    /// Lifted latent channel width.
    pub width: usize,
    /// Number of Fourier layers.
    pub num_layers: usize,
    /// Truncated spectral modes along `X` (must satisfy `1 <= modes_x <= nx / 2 + 1`).
    pub modes_x: usize,
    /// Truncated spectral modes along `Y` for 2D grids (must satisfy `1 <= modes_y <= ny / 2 + 1`).
    pub modes_y: usize,
}

impl Default for FourierNeuralOperatorRecipe {
    fn default() -> Self {
        Self {
            dimension: FnoDimension::OneD,
            in_channels: 1,
            out_channels: 1,
            width: 4,
            num_layers: 1,
            modes_x: 2,
            modes_y: 1,
        }
    }
}

impl FourierNeuralOperatorRecipe {
    /// Constructs a 1D `FNO` recipe.
    #[must_use]
    pub const fn new_1d(
        in_channels: usize,
        out_channels: usize,
        width: usize,
        num_layers: usize,
        modes_x: usize,
    ) -> Self {
        Self {
            dimension: FnoDimension::OneD,
            in_channels,
            out_channels,
            width,
            num_layers,
            modes_x,
            modes_y: 1,
        }
    }

    /// Constructs a 2D `FNO` recipe.
    #[must_use]
    pub const fn new_2d(
        in_channels: usize,
        out_channels: usize,
        width: usize,
        num_layers: usize,
        modes_x: usize,
        modes_y: usize,
    ) -> Self {
        Self {
            dimension: FnoDimension::TwoD,
            in_channels,
            out_channels,
            width,
            num_layers,
            modes_x,
            modes_y,
        }
    }

    /// Validates static configuration and Nyquist bounds against grid dimensions `(nx, ny)`.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if channels/layers/modes are zero or exceed Nyquist
    /// bounds (`dim / 2 + 1`).
    pub fn validate_for_grid(&self, nx: usize, ny: usize) -> Result<(), K3Error> {
        if self.in_channels == 0
            || self.out_channels == 0
            || self.width == 0
            || self.num_layers == 0
            || self.modes_x == 0
            || nx == 0
        {
            return Err(bounds_err(
                "fno_config",
                1,
                0,
                "FNO channels, width, num_layers, modes, and grid dims must be non-zero".to_owned(),
            ));
        }
        let nyquist_x = nx / 2 + 1;
        if self.modes_x > nyquist_x {
            return Err(bounds_err(
                "fno_modes_x",
                nyquist_x,
                self.modes_x,
                format!(
                    "modes_x ({}) exceeds Nyquist bound nx/2 + 1 ({nyquist_x}) for nx={nx}",
                    self.modes_x
                ),
            ));
        }
        if self.dimension == FnoDimension::TwoD {
            if ny == 0 || self.modes_y == 0 {
                return Err(bounds_err(
                    "fno_modes_y",
                    1,
                    0,
                    "2D FNO requires non-zero ny and modes_y".to_owned(),
                ));
            }
            let nyquist_y = ny / 2 + 1;
            if self.modes_y > nyquist_y {
                return Err(bounds_err(
                    "fno_modes_y",
                    nyquist_y,
                    self.modes_y,
                    format!(
                        "modes_y ({}) exceeds Nyquist bound ny/2 + 1 ({nyquist_y}) for ny={ny}",
                        self.modes_y
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Executes a 1D `FNO` forward step on planar `[in_channels, nx]` input, returning
    /// `[out_channels, nx]`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid Nyquist mode bounds, shape mismatch, missing weights, or
    /// non-finite values.
    pub fn forward_1d(
        &self,
        input: &[f32],
        nx: usize,
        weights: &dyn ModelWeights,
    ) -> Result<Vec<f32>, K3Error> {
        if self.dimension != FnoDimension::OneD {
            return Err(mismatch_err(
                self.architecture_id(),
                "recipe is configured for 2D FNO",
            ));
        }
        self.validate_for_grid(nx, 1)?;
        let expected_in = checked_mul("fno1d_input", self.in_channels, nx)?;
        if input.len() != expected_in {
            return Err(bounds_err(
                "fno1d_input",
                expected_in,
                input.len(),
                "1D FNO input length mismatch".to_owned(),
            ));
        }
        validate_finite_slice("fno1d_input", input)?;

        let lift_w = require_fno_tensor(weights, "fno.lift.weight", self.width * self.in_channels)?;
        let lift_b = require_fno_optional(weights, "fno.lift.bias", self.width);
        let mut hidden = pointwise_1x1(input, &lift_w, &lift_b, self.in_channels, self.width, nx);

        let mut fft_re = vec![0.0_f32; self.width * nx];
        let mut fft_im = vec![0.0_f32; self.width * nx];
        let mut spec_out_re = vec![0.0_f32; self.width * nx];
        let mut spec_out_im = vec![0.0_f32; self.width * nx];
        let mut spatial_spec = vec![0.0_f32; self.width * nx];

        for layer in 0..self.num_layers {
            let p = format!("fno.layers.{layer}");
            let w_re = require_fno_tensor(
                weights,
                &format!("{p}.spectral.weight_re"),
                self.width * self.width * self.modes_x,
            )?;
            let w_im = require_fno_tensor(
                weights,
                &format!("{p}.spectral.weight_im"),
                self.width * self.width * self.modes_x,
            )?;
            let skip_w = require_fno_tensor(
                weights,
                &format!("{p}.residual.weight"),
                self.width * self.width,
            )?;
            let skip_b = require_fno_optional(weights, &format!("{p}.residual.bias"), self.width);

            for c in 0..self.width {
                let off = c * nx;
                dft_1d(
                    &hidden[off..off + nx],
                    &mut fft_re[off..off + nx],
                    &mut fft_im[off..off + nx],
                );
            }
            spectral_mul_1d_f32(
                &mut spec_out_re,
                &mut spec_out_im,
                &fft_re,
                &fft_im,
                &w_re,
                &w_im,
                self.width,
                self.width,
                nx,
                nx,
                self.modes_x,
            )?;
            for c in 0..self.width {
                let off = c * nx;
                idft_1d_real(
                    &spec_out_re[off..off + nx],
                    &spec_out_im[off..off + nx],
                    &mut spatial_spec[off..off + nx],
                );
            }
            let residual = pointwise_1x1(&hidden, &skip_w, &skip_b, self.width, self.width, nx);
            for ((dst, &sp), &res) in hidden
                .iter_mut()
                .zip(spatial_spec.iter())
                .zip(residual.iter())
            {
                *dst = sp + res;
            }
            if layer + 1 < self.num_layers {
                gelu_inplace_f32(&mut hidden)?;
            }
        }

        let proj_w =
            require_fno_tensor(weights, "fno.proj.weight", self.out_channels * self.width)?;
        let proj_b = require_fno_optional(weights, "fno.proj.bias", self.out_channels);
        let out = pointwise_1x1(&hidden, &proj_w, &proj_b, self.width, self.out_channels, nx);
        validate_finite_slice("fno1d_output", &out)?;
        Ok(out)
    }

    /// Executes a 2D `FNO` forward step on planar `[in_channels, ny, nx]` input, returning
    /// `[out_channels, ny, nx]`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid Nyquist mode bounds, shape mismatch, missing weights, or
    /// non-finite values.
    pub fn forward_2d(
        &self,
        input: &[f32],
        nx: usize,
        ny: usize,
        weights: &dyn ModelWeights,
    ) -> Result<Vec<f32>, K3Error> {
        if self.dimension != FnoDimension::TwoD {
            return Err(mismatch_err(
                self.architecture_id(),
                "recipe is configured for 1D FNO",
            ));
        }
        self.validate_for_grid(nx, ny)?;
        let hw = checked_mul("fno2d_hw", nx, ny)?;
        let expected_in = checked_mul("fno2d_input", self.in_channels, hw)?;
        if input.len() != expected_in {
            return Err(bounds_err(
                "fno2d_input",
                expected_in,
                input.len(),
                "2D FNO input length mismatch".to_owned(),
            ));
        }
        validate_finite_slice("fno2d_input", input)?;

        let lift_w = require_fno_tensor(weights, "fno.lift.weight", self.width * self.in_channels)?;
        let lift_b = require_fno_optional(weights, "fno.lift.bias", self.width);
        let mut hidden = pointwise_1x1(input, &lift_w, &lift_b, self.in_channels, self.width, hw);

        let mut fft_re = vec![0.0_f32; self.width * hw];
        let mut fft_im = vec![0.0_f32; self.width * hw];
        let mut spec_out_re = vec![0.0_f32; self.width * hw];
        let mut spec_out_im = vec![0.0_f32; self.width * hw];
        let mut spatial_spec = vec![0.0_f32; self.width * hw];

        for layer in 0..self.num_layers {
            let p = format!("fno.layers.{layer}");
            let w_len = self.width * self.width * self.modes_y * self.modes_x;
            let w_re = require_fno_tensor(weights, &format!("{p}.spectral.weight_re"), w_len)?;
            let w_im = require_fno_tensor(weights, &format!("{p}.spectral.weight_im"), w_len)?;
            let skip_w = require_fno_tensor(
                weights,
                &format!("{p}.residual.weight"),
                self.width * self.width,
            )?;
            let skip_b = require_fno_optional(weights, &format!("{p}.residual.bias"), self.width);

            for c in 0..self.width {
                let off = c * hw;
                dft_2d(
                    &hidden[off..off + hw],
                    ny,
                    nx,
                    &mut fft_re[off..off + hw],
                    &mut fft_im[off..off + hw],
                );
            }
            spectral_mul_2d_f32(
                &mut spec_out_re,
                &mut spec_out_im,
                &fft_re,
                &fft_im,
                &w_re,
                &w_im,
                self.width,
                self.width,
                ny,
                nx,
                self.modes_y,
                self.modes_x,
            )?;
            for c in 0..self.width {
                let off = c * hw;
                idft_2d_real(
                    &spec_out_re[off..off + hw],
                    &spec_out_im[off..off + hw],
                    ny,
                    nx,
                    &mut spatial_spec[off..off + hw],
                );
            }
            let residual = pointwise_1x1(&hidden, &skip_w, &skip_b, self.width, self.width, hw);
            for ((dst, &sp), &res) in hidden
                .iter_mut()
                .zip(spatial_spec.iter())
                .zip(residual.iter())
            {
                *dst = sp + res;
            }
            if layer + 1 < self.num_layers {
                gelu_inplace_f32(&mut hidden)?;
            }
        }

        let proj_w =
            require_fno_tensor(weights, "fno.proj.weight", self.out_channels * self.width)?;
        let proj_b = require_fno_optional(weights, "fno.proj.bias", self.out_channels);
        let out = pointwise_1x1(&hidden, &proj_w, &proj_b, self.width, self.out_channels, hw);
        validate_finite_slice("fno2d_output", &out)?;
        Ok(out)
    }
}

impl ArchRecipe for FourierNeuralOperatorRecipe {
    fn architecture_id(&self) -> &'static str {
        match self.dimension {
            FnoDimension::OneD => "fno1d",
            FnoDimension::TwoD => "fno2d",
        }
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
        validate_quant_and_arch(self, metadata, weights)?;
        let _ = weights.tensor("fno.lift.weight")?;
        let _ = weights.tensor("fno.proj.weight")?;
        Ok(())
    }

    fn prefill_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture_id(),
            "zero-KV FNO recipe does not support autoregressive prefill_step",
        ))
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture_id(),
            "zero-KV FNO recipe does not support autoregressive decode_step",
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
                "FourierNeuralOperatorRecipe requires ExecutionContext::with_pde_grid".to_owned(),
            )
        })?;
        if grid.channels() as usize != self.in_channels {
            return Err(bounds_err(
                "pde_grid.channels",
                self.in_channels,
                grid.channels() as usize,
                "PDE grid channel count does not match FNO in_channels".to_owned(),
            ));
        }
        let [nx, ny, _nz] = grid.axis_dims();
        let out = match self.dimension {
            FnoDimension::OneD => self.forward_1d(grid.values(), nx as usize, weights)?,
            FnoDimension::TwoD => {
                self.forward_2d(grid.values(), nx as usize, ny as usize, weights)?
            }
        };
        let logits = ctx.logits_mut();
        if logits.len() < out.len() {
            return Err(bounds_err(
                "logits",
                out.len(),
                logits.len(),
                "output logits buffer too small for FNO forecast".to_owned(),
            ));
        }
        logits[..out.len()].copy_from_slice(&out);
        Ok(())
    }
}

fn require_fno_tensor(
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
                "FNO tensor '{name}' expected {expected} elements, got {}",
                vals.len()
            ),
        ));
    }
    Ok(vals)
}

fn require_fno_optional(weights: &dyn ModelWeights, name: &str, expected: usize) -> Vec<f32> {
    if weights.contains_tensor(name)
        && let Ok(v) = weights.tensor(name)
        && let Ok(vals) = dequantize_all_finite(&v, name)
        && vals.len() == expected
    {
        return vals;
    }
    vec![0.0_f32; expected]
}

fn pointwise_1x1(
    inp: &[f32],
    weight: &[f32],
    bias: &[f32],
    in_ch: usize,
    out_ch: usize,
    spatial_len: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; out_ch * spatial_len];
    for oc in 0..out_ch {
        let b = bias[oc];
        for s in 0..spatial_len {
            let mut acc = b;
            for ic in 0..in_ch {
                acc += weight[oc * in_ch + ic] * inp[ic * spatial_len + s];
            }
            out[oc * spatial_len + s] = acc;
        }
    }
    out
}

fn dft_1d(x: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
    let n = x.len();
    #[expect(clippy::cast_precision_loss, reason = "grid axis length fits in f32")]
    let inv_n = 1.0_f32 / (n as f32);
    for k in 0..n {
        let mut re = 0.0_f32;
        let mut im = 0.0_f32;
        for (j, &xj) in x.iter().enumerate() {
            #[expect(clippy::cast_precision_loss, reason = "indices fit in f32")]
            let angle = TAU * (k as f32) * (j as f32) * inv_n;
            let (s, c) = angle.sin_cos();
            re += xj * c;
            im -= xj * s;
        }
        out_re[k] = re;
        out_im[k] = im;
    }
}

fn idft_1d_real(in_re: &[f32], in_im: &[f32], out: &mut [f32]) {
    let n = out.len();
    #[expect(clippy::cast_precision_loss, reason = "grid axis length fits in f32")]
    let inv_n = 1.0_f32 / (n as f32);
    for (j, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        for k in 0..n {
            #[expect(clippy::cast_precision_loss, reason = "indices fit in f32")]
            let angle = TAU * (k as f32) * (j as f32) * inv_n;
            let (s, c) = angle.sin_cos();
            acc += in_re[k] * c - in_im[k] * s;
        }
        *slot = acc * inv_n;
    }
}

fn dft_2d(input: &[f32], height: usize, width: usize, out_re: &mut [f32], out_im: &mut [f32]) {
    let mut row_re = vec![0.0_f32; height * width];
    let mut row_im = vec![0.0_f32; height * width];
    for y in 0..height {
        let off = y * width;
        dft_1d(
            &input[off..off + width],
            &mut row_re[off..off + width],
            &mut row_im[off..off + width],
        );
    }
    #[expect(clippy::cast_precision_loss, reason = "grid axis length fits in f32")]
    let inv_h = 1.0_f32 / (height as f32);
    for mx in 0..width {
        for my in 0..height {
            let mut re = 0.0_f32;
            let mut im = 0.0_f32;
            for y in 0..height {
                #[expect(clippy::cast_precision_loss, reason = "indices fit in f32")]
                let angle = TAU * (my as f32) * (y as f32) * inv_h;
                let (sin_a, cos_a) = angle.sin_cos();
                let xr = row_re[y * width + mx];
                let xi = row_im[y * width + mx];
                re += xr * cos_a + xi * sin_a;
                im += xi * cos_a - xr * sin_a;
            }
            out_re[my * width + mx] = re;
            out_im[my * width + mx] = im;
        }
    }
}

fn idft_2d_real(in_re: &[f32], in_im: &[f32], h: usize, w: usize, out: &mut [f32]) {
    let mut col_re = vec![0.0_f32; h * w];
    let mut col_im = vec![0.0_f32; h * w];
    #[expect(clippy::cast_precision_loss, reason = "grid axis length fits in f32")]
    let inv_h = 1.0_f32 / (h as f32);
    #[expect(clippy::cast_precision_loss, reason = "grid axis length fits in f32")]
    let inv_w = 1.0_f32 / (w as f32);
    for mx in 0..w {
        for y in 0..h {
            let mut re = 0.0_f32;
            let mut im = 0.0_f32;
            for my in 0..h {
                #[expect(clippy::cast_precision_loss, reason = "indices fit in f32")]
                let angle = TAU * (my as f32) * (y as f32) * inv_h;
                let (s, c) = angle.sin_cos();
                let xr = in_re[my * w + mx];
                let xi = in_im[my * w + mx];
                re += xr * c - xi * s;
                im += xr * s + xi * c;
            }
            col_re[y * w + mx] = re * inv_h;
            col_im[y * w + mx] = im * inv_h;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0_f32;
            for mx in 0..w {
                #[expect(clippy::cast_precision_loss, reason = "indices fit in f32")]
                let angle = TAU * (mx as f32) * (x as f32) * inv_w;
                let (s, c) = angle.sin_cos();
                acc += col_re[y * w + mx] * c - col_im[y * w + mx] * s;
            }
            out[y * w + x] = acc * inv_w;
        }
    }
}
