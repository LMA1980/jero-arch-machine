//! `[P0]` Physics-surrogate predictors (FDM thermal-warp & slicer-time estimator, structural &
//! thermal FEA surrogates, PCB SPICE signal-integrity predictor) and deterministic 2D/3D
//! print-bed part-nesting bin-packer with strict non-overlap and build-volume guarantees.
//!
//! Covers M12 issues `#35`–`#37`.

use jero_core::{K3Error, ModelWeights, PrintMaterial};

use crate::common::{bounds_err, dequantize_all_finite, dot_slice, validate_finite_slice};

/// Returns typical material parameters `(glass_transition_c, density_g_cm3, cte_ppm_per_c, recommended_bed_c)`.
#[must_use]
pub const fn material_thermal_props(material: PrintMaterial) -> (f32, f32, f32, f32) {
    match material {
        PrintMaterial::Pla => (60.0, 1.24, 68.0, 60.0),
        PrintMaterial::Petg => (80.0, 1.27, 60.0, 80.0),
        PrintMaterial::Abs => (105.0, 1.04, 90.0, 100.0),
        PrintMaterial::Asa => (100.0, 1.07, 88.0, 100.0),
        PrintMaterial::Tpu => (45.0, 1.21, 150.0, 50.0),
        PrintMaterial::Resin => (65.0, 1.15, 55.0, 25.0),
    }
}

/// FDM slicer and thermal environment parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FdmPrintParams {
    /// Filament or resin material.
    pub material: PrintMaterial,
    /// Nozzle diameter in millimeters (`> 0`).
    pub nozzle_mm: f32,
    /// Layer height in millimeters (`> 0`, `<= nozzle_mm`).
    pub layer_height_mm: f32,
    /// Heated bed temperature in degrees Celsius.
    pub bed_temp_c: f32,
    /// Enclosure / ambient chamber temperature in degrees Celsius.
    pub chamber_temp_c: f32,
    /// Material glass-transition temperature (`T_g`) in degrees Celsius (`> chamber_temp_c`).
    pub glass_transition_c: f32,
    /// Nominal linear print speed in `mm/s` (`> 0`).
    pub print_speed_mm_s: f32,
    /// Infill volume fraction in `[0.0, 1.0]`.
    pub infill_fraction: f32,
    /// Brim margin in millimeters (`>= 0`).
    pub brim_margin_mm: f32,
    /// Number of perimeter walls (`>= 1`).
    pub perimeters: u32,
}

impl FdmPrintParams {
    /// Constructs default physically reasonable parameters for `material`.
    #[must_use]
    pub const fn for_material(material: PrintMaterial) -> Self {
        let (tg, _, _, bed) = material_thermal_props(material);
        Self {
            material,
            nozzle_mm: 0.4,
            layer_height_mm: 0.2,
            bed_temp_c: bed,
            chamber_temp_c: 28.0,
            glass_transition_c: tg,
            print_speed_mm_s: 60.0,
            infill_fraction: 0.2,
            brim_margin_mm: 0.0,
            perimeters: 3,
        }
    }

    /// Validates parameter ranges and finiteness.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if any parameter is non-finite or physically invalid.
    pub fn validate(&self) -> Result<(), K3Error> {
        if !(self.nozzle_mm.is_finite()
            && self.nozzle_mm > 0.0
            && self.layer_height_mm.is_finite()
            && self.layer_height_mm > 0.0
            && self.layer_height_mm <= self.nozzle_mm
            && self.bed_temp_c.is_finite()
            && self.chamber_temp_c.is_finite()
            && self.glass_transition_c.is_finite()
            && self.print_speed_mm_s.is_finite()
            && self.print_speed_mm_s > 0.0
            && self.infill_fraction.is_finite()
            && (0.0..=1.0).contains(&self.infill_fraction)
            && self.brim_margin_mm.is_finite()
            && self.brim_margin_mm >= 0.0
            && self.perimeters >= 1)
        {
            return Err(bounds_err(
                "fdm_params",
                1,
                0,
                "invalid FDM print parameters".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Geometric part metrics supplied to [`estimate_fdm_print`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FdmPartMetrics {
    /// Axis-aligned bounding box dimensions `[x, y, z]` in millimeters.
    pub dims_mm: [f32; 3],
    /// Solid mesh volume in `mm^3`.
    pub volume_mm3: f32,
    /// Exterior mesh surface area in `mm^2`.
    pub surface_area_mm2: f32,
    /// First-layer bed contact area in `mm^2`.
    pub base_contact_area_mm2: f32,
    /// Maximum overhang angle from vertical in degrees (`[0.0, 90.0]`).
    pub max_overhang_deg: f32,
    /// Corner sharpness factor in `[0.0, 1.0]` (`1.0` = sharp 90° corners).
    pub corner_sharpness: f32,
}

impl FdmPartMetrics {
    /// Validates geometry bounds and finiteness.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if any dimension, area, or volume is invalid.
    pub fn validate(&self) -> Result<(), K3Error> {
        let dims_ok = self.dims_mm.iter().all(|&d| d.is_finite() && d > 0.0);
        let vol_ok = self.volume_mm3.is_finite() && self.volume_mm3 > 0.0;
        let area_ok = self.surface_area_mm2.is_finite() && self.surface_area_mm2 > 0.0;
        let base_ok = self.base_contact_area_mm2.is_finite() && self.base_contact_area_mm2 > 0.0;
        let ovh_ok =
            self.max_overhang_deg.is_finite() && (0.0..=90.0).contains(&self.max_overhang_deg);
        let corner_ok =
            self.corner_sharpness.is_finite() && (0.0..=1.0).contains(&self.corner_sharpness);
        if !(dims_ok && vol_ok && area_ok && base_ok && ovh_ok && corner_ok) {
            return Err(bounds_err(
                "fdm_part_metrics",
                1,
                0,
                "invalid FDM part metrics".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Predicted FDM print duration, filament mass, thermal stress, and corner-warp risk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FdmEstimate {
    /// Normalized corner-warp risk score in `[0.0, 1.0]`.
    pub warp_risk_score: f32,
    /// Estimated residual thermal contraction stress in `MPa` (`>= 0.0`).
    pub residual_thermal_stress_mpa: f32,
    /// Estimated slicer print duration in seconds (`> 0.0`).
    pub estimated_time_secs: f32,
    /// Estimated filament mass consumed in grams (`> 0.0`).
    pub estimated_filament_g: f32,
    /// Whether a brim or mouse-ears adhesion aid is recommended.
    pub brim_recommended: bool,
}

/// Estimates FDM thermal-warp risk, residual stress, print time, and filament mass.
///
/// The analytical surrogate guarantees monotonic warp-risk growth with larger `(T_g - T_chamber)`,
/// longer footprint span, sharper corners, lower bed temperature, and smaller base contact area.
/// When `weights` supplies `"surrogate.fdm.warp_head.weight"` (`[6]`), a bounded finite residual
/// adjustment is added before clamping to `[0.0, 1.0]`.
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] if metrics, params, or optional weights are invalid.
pub fn estimate_fdm_print(
    metrics: &FdmPartMetrics,
    params: &FdmPrintParams,
    weights: Option<&dyn ModelWeights>,
) -> Result<FdmEstimate, K3Error> {
    metrics.validate()?;
    params.validate()?;

    let (_default_tg, density_g_cm3, cte_ppm, recommended_bed) =
        material_thermal_props(params.material);

    // Effective shell + infill volume (mm^3).
    #[expect(clippy::cast_precision_loss, reason = "perimeter count fits in f32")]
    let wall_thickness_mm = (params.perimeters as f32) * params.nozzle_mm;
    let shell_vol_mm3 = (metrics.surface_area_mm2 * wall_thickness_mm).min(metrics.volume_mm3);
    let internal_vol_mm3 = (metrics.volume_mm3 - shell_vol_mm3).max(0.0);
    let support_factor = if metrics.max_overhang_deg > 45.0 {
        1.0 + 0.15 * ((metrics.max_overhang_deg - 45.0) / 45.0)
    } else {
        1.0
    };
    let extruded_vol_mm3 =
        (shell_vol_mm3 + internal_vol_mm3 * params.infill_fraction) * support_factor;

    // Mass: volume (cm^3) * density (g/cm^3).
    let estimated_filament_g = (extruded_vol_mm3 / 1000.0) * density_g_cm3;

    // Print time: volumetric flow rate (nozzle * layer_height * speed) + layer-change overhead.
    let flow_mm3_s = params.nozzle_mm * params.layer_height_mm * params.print_speed_mm_s * 0.78;
    let layer_count = (metrics.dims_mm[2] / params.layer_height_mm).ceil();
    let estimated_time_secs = (extruded_vol_mm3 / flow_mm3_s) + layer_count * 1.25;

    // Thermal warp surrogate: E_eff * CTE * max(0, T_g - T_chamber).
    let delta_t = (params.glass_transition_c - params.chamber_temp_c).max(0.0);
    let thermal_strain = cte_ppm * 1e-6_f32 * delta_t;
    let residual_thermal_stress_mpa = 2200.0_f32 * thermal_strain;

    let max_xy = metrics.dims_mm[0].max(metrics.dims_mm[1]);
    let footprint_area = metrics.dims_mm[0] * metrics.dims_mm[1];
    let contact_ratio = (metrics.base_contact_area_mm2 / footprint_area).clamp(0.05, 1.0);
    let bed_deficit = (recommended_bed - params.bed_temp_c).max(0.0) / 50.0;
    let brim_relief = 1.0_f32 / (1.0_f32 + 0.12_f32 * params.brim_margin_mm);
    let sharp_factor = 0.6_f32 + 0.8_f32 * metrics.corner_sharpness;

    let raw_index = (residual_thermal_stress_mpa / 12.0_f32)
        * (max_xy / 80.0_f32)
        * (1.0_f32 + bed_deficit)
        * (1.0_f32 / contact_ratio.sqrt())
        * sharp_factor
        * brim_relief;

    let mut neural_delta = 0.0_f32;
    if let Some(w) = weights
        && w.contains_tensor("surrogate.fdm.warp_head.weight")
    {
        let head = dequantize_all_finite(
            &w.tensor("surrogate.fdm.warp_head.weight")?,
            "surrogate.fdm.warp_head.weight",
        )?;
        let feats = [
            delta_t / 100.0,
            max_xy / 200.0,
            contact_ratio,
            bed_deficit,
            metrics.corner_sharpness,
            params.brim_margin_mm / 10.0,
        ];
        if head.len() != feats.len() {
            return Err(bounds_err(
                "surrogate.fdm.warp_head.weight",
                feats.len(),
                head.len(),
                "FDM warp head weight length mismatch".to_owned(),
            ));
        }
        neural_delta = dot_slice(&head, &feats).clamp(-0.25, 0.25);
    }

    let warp_risk_score = (1.0_f32 - (-raw_index).exp() + neural_delta).clamp(0.0, 1.0);
    Ok(FdmEstimate {
        warp_risk_score,
        residual_thermal_stress_mpa,
        estimated_time_secs,
        estimated_filament_g,
        brim_recommended: warp_risk_score >= 0.45,
    })
}

/// Input features for the structural bracket FEA surrogate predictor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StructuralFeaInput {
    /// Applied load magnitude in Newtons (`>= 0`).
    pub load_newtons: f32,
    /// Cantilever / span length in millimeters (`> 0`).
    pub span_mm: f32,
    /// Cross-section width in millimeters (`> 0`).
    pub width_mm: f32,
    /// Cross-section thickness in millimeters (`> 0`).
    pub thickness_mm: f32,
    /// Fillet radius at root stress concentrator in millimeters (`>= 0`).
    pub fillet_radius_mm: f32,
    /// Elastic modulus in `MPa` (`> 0`, e.g., `2300` for PLA, `69000` for Al-6061).
    pub youngs_modulus_mpa: f32,
    /// Yield strength in `MPa` (`> 0`).
    pub yield_strength_mpa: f32,
}

/// Output from [`predict_structural_fea`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StructuralFeaPrediction {
    /// Estimated peak von Mises stress in `MPa`.
    pub max_von_mises_mpa: f32,
    /// Estimated peak tip deflection in millimeters.
    pub peak_deflection_mm: f32,
    /// Yield safety factor (`yield_strength / max_von_mises`).
    pub safety_factor: f32,
    /// Normalized hotspot risk in `[0.0, 1.0]`.
    pub hotspot_risk: f32,
}

/// Physics-informed structural FEA surrogate (Euler-Bernoulli bending + fillet stress concentration).
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] if any input dimension or material property is invalid.
pub fn predict_structural_fea(
    input: &StructuralFeaInput,
) -> Result<StructuralFeaPrediction, K3Error> {
    if !(input.load_newtons.is_finite()
        && input.load_newtons >= 0.0
        && input.span_mm.is_finite()
        && input.span_mm > 0.0
        && input.width_mm.is_finite()
        && input.width_mm > 0.0
        && input.thickness_mm.is_finite()
        && input.thickness_mm > 0.0
        && input.fillet_radius_mm.is_finite()
        && input.fillet_radius_mm >= 0.0
        && input.youngs_modulus_mpa.is_finite()
        && input.youngs_modulus_mpa > 0.0
        && input.yield_strength_mpa.is_finite()
        && input.yield_strength_mpa > 0.0)
    {
        return Err(bounds_err(
            "structural_fea",
            1,
            0,
            "invalid structural FEA input parameters".to_owned(),
        ));
    }

    // Rectangular section moment of inertia I = b*h^3 / 12, bending stress = 6*F*L / (b*h^2).
    let b = input.width_mm;
    let h = input.thickness_mm;
    let l = input.span_mm;
    let nominal_stress = 6.0_f32 * input.load_newtons * l / (b * h * h);
    let kt = 1.0_f32 + 0.65_f32 * (h / (h + 4.0_f32 * input.fillet_radius_mm));
    let max_von_mises_mpa = nominal_stress * kt;
    let inertia = b * h * h * h / 12.0_f32;
    let peak_deflection_mm =
        (input.load_newtons * l * l * l) / (3.0_f32 * input.youngs_modulus_mpa * inertia);
    let safety_factor = if max_von_mises_mpa > 1e-6_f32 {
        input.yield_strength_mpa / max_von_mises_mpa
    } else {
        f32::INFINITY
    };
    let hotspot_risk = if safety_factor.is_finite() {
        (1.0_f32 / (1.0_f32 + (safety_factor - 1.0_f32).exp())).clamp(0.0, 1.0)
    } else {
        0.0
    };
    Ok(StructuralFeaPrediction {
        max_von_mises_mpa,
        peak_deflection_mm,
        safety_factor,
        hotspot_risk,
    })
}

/// Input features for the steady-state thermal FEA hotspot surrogate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalFeaInput {
    /// Dissipated power in Watts (`>= 0`).
    pub power_w: f32,
    /// Ambient temperature in degrees Celsius.
    pub ambient_temp_c: f32,
    /// Effective thermal conductivity in `W/(m*K)` (`> 0`).
    pub conductivity_w_mk: f32,
    /// Convective surface area in `mm^2` (`> 0`).
    pub surface_area_mm2: f32,
    /// Convective heat-transfer coefficient in `W/(m^2*K)` (`> 0`).
    pub convection_h_w_m2k: f32,
    /// Characteristic wall/spreader thickness in millimeters (`> 0`).
    pub thickness_mm: f32,
    /// Component thermal throttle limit in degrees Celsius.
    pub throttle_limit_c: f32,
}

/// Output from [`predict_thermal_fea`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalFeaPrediction {
    /// Predicted peak hotspot temperature in degrees Celsius.
    pub peak_temp_c: f32,
    /// Through-thickness thermal gradient in `C/mm`.
    pub gradient_c_per_mm: f32,
    /// Throttling risk score in `[0.0, 1.0]`.
    pub throttling_risk: f32,
}

/// Physics-informed steady-state thermal FEA surrogate (conduction + convection resistance network).
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] on invalid or non-finite parameters.
pub fn predict_thermal_fea(input: &ThermalFeaInput) -> Result<ThermalFeaPrediction, K3Error> {
    if !(input.power_w.is_finite()
        && input.power_w >= 0.0
        && input.ambient_temp_c.is_finite()
        && input.conductivity_w_mk.is_finite()
        && input.conductivity_w_mk > 0.0
        && input.surface_area_mm2.is_finite()
        && input.surface_area_mm2 > 0.0
        && input.convection_h_w_m2k.is_finite()
        && input.convection_h_w_m2k > 0.0
        && input.thickness_mm.is_finite()
        && input.thickness_mm > 0.0
        && input.throttle_limit_c.is_finite())
    {
        return Err(bounds_err(
            "thermal_fea",
            1,
            0,
            "invalid thermal FEA input parameters".to_owned(),
        ));
    }
    let area_m2 = input.surface_area_mm2 * 1e-6_f32;
    let thick_m = input.thickness_mm * 1e-3_f32;
    let r_conduction = thick_m / (input.conductivity_w_mk * area_m2);
    let r_convection = 1.0_f32 / (input.convection_h_w_m2k * area_m2);
    let delta_t_cond = input.power_w * r_conduction;
    let peak_temp_c = input.ambient_temp_c + input.power_w * (r_conduction + r_convection);
    let gradient_c_per_mm = delta_t_cond / input.thickness_mm;
    let margin = input.throttle_limit_c - peak_temp_c;
    let throttling_risk = (1.0_f32 / (1.0_f32 + (margin / 8.0_f32).exp())).clamp(0.0, 1.0);
    Ok(ThermalFeaPrediction {
        peak_temp_c,
        gradient_c_per_mm,
        throttling_risk,
    })
}

/// Input parameters for the PCB SPICE signal-integrity ringing surrogate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpiceSiInput {
    /// Microstrip / stripline trace inductance per unit length (`nH/mm`, `> 0`).
    pub inductance_nh_mm: f32,
    /// Trace capacitance per unit length (`pF/mm`, `> 0`).
    pub capacitance_pf_mm: f32,
    /// Trace DC/AC resistance per unit length (`ohm/mm`, `>= 0`).
    pub resistance_ohm_mm: f32,
    /// Trace physical length in millimeters (`> 0`).
    pub trace_length_mm: f32,
    /// Driver output impedance in Ohms (`> 0`).
    pub driver_z_ohm: f32,
    /// Receiver / termination impedance in Ohms (`> 0`).
    pub load_z_ohm: f32,
    /// Driver edge rise time (`10%–90%`) in nanoseconds (`> 0`).
    pub rise_time_ns: f32,
}

/// Output from [`predict_spice_si`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpiceSiPrediction {
    /// Transmission-line characteristic impedance `Z_0` in Ohms.
    pub z0_ohm: f32,
    /// Load reflection coefficient magnitude `|Gamma|` in `[0.0, 1.0]`.
    pub reflection_coeff_abs: f32,
    /// Estimated peak overshoot percentage (`>= 0.0`).
    pub overshoot_pct: f32,
    /// Estimated ringing settling time to `2%` in nanoseconds.
    pub settling_time_ns: f32,
    /// True when overshoot exceeds `15%` or `|Gamma| > 0.25`.
    pub ringing_warning: bool,
}

/// Physics-informed PCB SPICE transmission-line & ringing surrogate predictor.
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] if any electrical parameter is invalid or non-finite.
pub fn predict_spice_si(input: &SpiceSiInput) -> Result<SpiceSiPrediction, K3Error> {
    if !(input.inductance_nh_mm.is_finite()
        && input.inductance_nh_mm > 0.0
        && input.capacitance_pf_mm.is_finite()
        && input.capacitance_pf_mm > 0.0
        && input.resistance_ohm_mm.is_finite()
        && input.resistance_ohm_mm >= 0.0
        && input.trace_length_mm.is_finite()
        && input.trace_length_mm > 0.0
        && input.driver_z_ohm.is_finite()
        && input.driver_z_ohm > 0.0
        && input.load_z_ohm.is_finite()
        && input.load_z_ohm > 0.0
        && input.rise_time_ns.is_finite()
        && input.rise_time_ns > 0.0)
    {
        return Err(bounds_err(
            "spice_si",
            1,
            0,
            "invalid SPICE signal-integrity parameters".to_owned(),
        ));
    }

    // Z0 = sqrt(L/C): L in nH (1e-9), C in pF (1e-12) => ratio * 1e3.
    let z0_ohm = ((input.inductance_nh_mm / input.capacitance_pf_mm) * 1000.0_f32).sqrt();
    let l_total_h = input.inductance_nh_mm * input.trace_length_mm * 1e-9_f32;
    let c_total_f = input.capacitance_pf_mm * input.trace_length_mm * 1e-12_f32;
    let r_eff = input.driver_z_ohm + input.resistance_ohm_mm * input.trace_length_mm;
    let td_ns = (l_total_h * c_total_f).sqrt() * 1e9_f32;

    let gamma_load = ((input.load_z_ohm - z0_ohm) / (input.load_z_ohm + z0_ohm)).abs();
    let zeta = (0.5_f32 * r_eff * (c_total_f / l_total_h).sqrt()).clamp(0.02, 2.0);
    let edge_factor = (2.0_f32 * td_ns / input.rise_time_ns).clamp(0.0, 1.0);
    let raw_overshoot = if zeta < 1.0 {
        (-core::f32::consts::PI * zeta / (1.0_f32 - zeta * zeta).sqrt()).exp() * 100.0_f32
    } else {
        0.0_f32
    };
    let overshoot_pct = (raw_overshoot * edge_factor * (0.35_f32 + 0.65_f32 * gamma_load)).max(0.0);
    let settling_time_ns = (4.0_f32 / zeta) * td_ns.max(input.rise_time_ns * 0.25_f32);

    Ok(SpiceSiPrediction {
        z0_ohm,
        reflection_coeff_abs: gamma_load,
        overshoot_pct,
        settling_time_ns,
        ringing_warning: overshoot_pct > 15.0 || gamma_load > 0.25,
    })
}

/// Bounded 3D printer build volume and mandatory inter-part / edge clearance margins.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuildVolume {
    /// Build plate width along `X` in millimeters.
    pub bed_x_mm: f32,
    /// Build plate depth along `Y` in millimeters.
    pub bed_y_mm: f32,
    /// Build volume height along `Z` in millimeters.
    pub bed_z_mm: f32,
    /// Keep-out margin from each build-plate perimeter edge in millimeters.
    pub edge_margin_mm: f32,
    /// Minimum edge-to-edge gap between neighboring parts (or brims) in millimeters.
    pub part_clearance_mm: f32,
    /// Brim margin added around each part's X/Y footprint in millimeters.
    pub brim_margin_mm: f32,
}

impl BuildVolume {
    /// Validates build-plate dimensions and margins.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if usable X/Y/Z extent is non-positive or non-finite.
    pub fn validate(&self) -> Result<(), K3Error> {
        if !(self.bed_x_mm.is_finite()
            && self.bed_y_mm.is_finite()
            && self.bed_z_mm.is_finite()
            && self.edge_margin_mm.is_finite()
            && self.part_clearance_mm.is_finite()
            && self.brim_margin_mm.is_finite()
            && self.bed_x_mm > 0.0
            && self.bed_y_mm > 0.0
            && self.bed_z_mm > 0.0
            && self.edge_margin_mm >= 0.0
            && self.part_clearance_mm >= 0.0
            && self.brim_margin_mm >= 0.0
            && self.bed_x_mm > 2.0 * self.edge_margin_mm
            && self.bed_y_mm > 2.0 * self.edge_margin_mm)
        {
            return Err(bounds_err(
                "build_volume",
                1,
                0,
                "invalid build volume or margin bounds".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Part bounding box eligible for 2D/3D print-bed nesting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NestablePart {
    /// Caller-assigned part identifier.
    pub part_id: u32,
    /// Bounding box dimensions `[x, y, z]` in millimeters.
    pub size_mm: [f32; 3],
    /// Whether rotating 90 degrees about the `Z` axis is permitted.
    pub allow_90deg_rotation: bool,
}

/// Placed part footprint on a build plate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacedPart {
    /// Caller-assigned part identifier.
    pub part_id: u32,
    /// Minimum corner `[x, y, z]` of the part body (excluding brim) in millimeters.
    pub origin_mm: [f32; 3],
    /// Placed bounding-box extent `[x, y, z]` after optional 90-degree Z rotation.
    pub placed_size_mm: [f32; 3],
    /// Whether the part was rotated 90 degrees about `Z`.
    pub rotated_90deg: bool,
    /// Zero-based build-plate index.
    pub plate_index: u32,
}

/// Output from [`pack_parts_on_build_plates`].
#[derive(Debug, Clone, PartialEq)]
pub struct BedNestingResult {
    /// Placed parts guaranteed non-overlapping within build-volume bounds.
    pub placements: Vec<PlacedPart>,
    /// Number of build plates used (`>= 1` when any part was placed).
    pub plate_count: u32,
    /// Footprint utilization ratio across all used build plates (`[0.0, 1.0]`).
    pub utilization_ratio: f32,
    /// IDs of parts that exceed single-plate dimensions and could not be placed.
    pub unplaced_part_ids: Vec<u32>,
}

/// Deterministically packs `parts` onto one or more build plates using shelf/height-sorted 2D
/// nesting with optional 90-degree Z rotation, respecting `edge_margin_mm`, `brim_margin_mm`, and
/// `part_clearance_mm`.
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] if `volume` or any part dimension is invalid/non-finite.
#[expect(
    clippy::too_many_lines,
    reason = "validates bounds, sorts parts, runs deterministic shelf nesting, and checks non-overlap"
)]
pub fn pack_parts_on_build_plates(
    volume: &BuildVolume,
    parts: &[NestablePart],
) -> Result<BedNestingResult, K3Error> {
    volume.validate()?;
    for p in parts {
        if !p.size_mm.iter().all(|&d| d.is_finite() && d > 0.0) {
            return Err(bounds_err(
                "nestable_part",
                1,
                0,
                format!("part {} has invalid dimensions {:?}", p.part_id, p.size_mm),
            ));
        }
    }

    let min_x = volume.edge_margin_mm;
    let max_x = volume.bed_x_mm - volume.edge_margin_mm;
    let min_y = volume.edge_margin_mm;
    let max_y = volume.bed_y_mm - volume.edge_margin_mm;
    let brim = volume.brim_margin_mm;
    let gap = volume.part_clearance_mm;

    let mut sorted: Vec<NestablePart> = parts.to_vec();
    // Sort by descending max XY dimension, then descending height, then part_id for determinism.
    sorted.sort_by(|a, b| {
        let ma = a.size_mm[0].max(a.size_mm[1]);
        let mb = b.size_mm[0].max(b.size_mm[1]);
        mb.total_cmp(&ma)
            .then_with(|| b.size_mm[2].total_cmp(&a.size_mm[2]))
            .then_with(|| a.part_id.cmp(&b.part_id))
    });

    let mut placements = Vec::with_capacity(parts.len());
    let mut unplaced_part_ids = Vec::new();
    let mut plate_idx = 0_u32;
    let mut cur_x = min_x;
    let mut cur_y = min_y;
    let mut shelf_depth = 0.0_f32;
    let mut any_on_plate = false;

    for part in sorted {
        if part.size_mm[2] > volume.bed_z_mm {
            unplaced_part_ids.push(part.part_id);
            continue;
        }
        let chosen = pick_orientation(&part, max_x - min_x, max_y - min_y, brim);
        let Some((sx, sy, rotated)) = chosen else {
            unplaced_part_ids.push(part.part_id);
            continue;
        };
        let foot_w = sx + 2.0 * brim;
        let foot_d = sy + 2.0 * brim;

        let step_x = if any_on_plate && cur_x > min_x {
            gap
        } else {
            0.0
        };
        if cur_x + step_x + foot_w <= max_x && cur_y + foot_d <= max_y {
            cur_x += step_x;
        } else {
            let next_y = if shelf_depth > 0.0 {
                cur_y + shelf_depth + gap
            } else {
                cur_y
            };
            if next_y + foot_d <= max_y && min_x + foot_w <= max_x {
                cur_y = next_y;
                cur_x = min_x;
                shelf_depth = 0.0;
            } else {
                plate_idx = plate_idx.saturating_add(1);
                cur_x = min_x;
                cur_y = min_y;
                shelf_depth = 0.0;
            }
        }

        placements.push(PlacedPart {
            part_id: part.part_id,
            origin_mm: [cur_x + brim, cur_y + brim, 0.0],
            placed_size_mm: [sx, sy, part.size_mm[2]],
            rotated_90deg: rotated,
            plate_index: plate_idx,
        });
        cur_x += foot_w;
        shelf_depth = shelf_depth.max(foot_d);
        any_on_plate = true;
    }

    verify_no_overlap(volume, &placements)?;
    let plate_count = if placements.is_empty() {
        0
    } else {
        plate_idx + 1
    };
    let used_area: f32 = placements
        .iter()
        .map(|p| p.placed_size_mm[0] * p.placed_size_mm[1])
        .sum();
    #[expect(clippy::cast_precision_loss, reason = "plate count fits in f32")]
    let total_plate_area = (plate_count as f32) * volume.bed_x_mm * volume.bed_y_mm;
    let utilization_ratio = if total_plate_area > 0.0 {
        (used_area / total_plate_area).clamp(0.0, 1.0)
    } else {
        0.0
    };
    Ok(BedNestingResult {
        placements,
        plate_count,
        utilization_ratio,
        unplaced_part_ids,
    })
}

fn pick_orientation(
    part: &NestablePart,
    usable_x: f32,
    usable_y: f32,
    brim: f32,
) -> Option<(f32, f32, bool)> {
    let w0 = part.size_mm[0];
    let d0 = part.size_mm[1];
    let fits_normal = w0 + 2.0 * brim <= usable_x && d0 + 2.0 * brim <= usable_y;
    let fits_rot =
        part.allow_90deg_rotation && d0 + 2.0 * brim <= usable_x && w0 + 2.0 * brim <= usable_y;
    match (fits_normal, fits_rot) {
        (true, true) if d0 > w0 => Some((d0, w0, true)),
        (true, _) => Some((w0, d0, false)),
        (false, true) => Some((d0, w0, true)),
        (false, false) => None,
    }
}

/// Strictly verifies that every placed part stays inside `volume` margins and that no two
/// footprints on the same build plate overlap (including `brim_margin_mm` and `part_clearance_mm`).
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] on any boundary violation or footprint overlap.
pub fn verify_no_overlap(volume: &BuildVolume, placements: &[PlacedPart]) -> Result<(), K3Error> {
    volume.validate()?;
    let brim = volume.brim_margin_mm;
    let gap = volume.part_clearance_mm;
    for (i, a) in placements.iter().enumerate() {
        let ax0 = a.origin_mm[0] - brim;
        let ay0 = a.origin_mm[1] - brim;
        let ax1 = a.origin_mm[0] + a.placed_size_mm[0] + brim;
        let ay1 = a.origin_mm[1] + a.placed_size_mm[1] + brim;
        let az1 = a.origin_mm[2] + a.placed_size_mm[2];
        validate_finite_slice("placement_origin", &a.origin_mm)?;
        if ax0 < volume.edge_margin_mm - 1e-4
            || ay0 < volume.edge_margin_mm - 1e-4
            || ax1 > volume.bed_x_mm - volume.edge_margin_mm + 1e-4
            || ay1 > volume.bed_y_mm - volume.edge_margin_mm + 1e-4
            || a.origin_mm[2] < -1e-4
            || az1 > volume.bed_z_mm + 1e-4
        {
            return Err(bounds_err(
                "bed_nesting_bounds",
                0,
                i,
                format!("part {} violates build-volume margins", a.part_id),
            ));
        }
        for b in &placements[i + 1..] {
            if a.plate_index != b.plate_index {
                continue;
            }
            let bx0 = b.origin_mm[0] - brim;
            let by0 = b.origin_mm[1] - brim;
            let bx1 = b.origin_mm[0] + b.placed_size_mm[0] + brim;
            let by1 = b.origin_mm[1] + b.placed_size_mm[1] + brim;
            let sep_x = ax1 + gap <= bx0 + 1e-4 || bx1 + gap <= ax0 + 1e-4;
            let sep_y = ay1 + gap <= by0 + 1e-4 || by1 + gap <= ay0 + 1e-4;
            if !(sep_x || sep_y) {
                return Err(bounds_err(
                    "bed_nesting_overlap",
                    a.part_id as usize,
                    b.part_id as usize,
                    format!(
                        "parts {} and {} overlap on plate {}",
                        a.part_id, b.part_id, a.plate_index
                    ),
                ));
            }
        }
    }
    Ok(())
}
