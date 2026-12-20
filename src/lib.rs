//! `jero-arch-machine`: Non-tokenized machine-model architecture recipes (`TTM`,
//! `FT-Transformer`, `TabPFN-v2`), sequential offline-RL policy execution
//! (`DecisionTransformer`), and the multimodal soft-prompt bridge (`MmprojLatentBridge`) linking
//! machine latents to target LLM prefill Layer 0.
//!
//! All execution recipes support both [`jero_core::GgufFile`] and [`jero_core::SafeTensorsFile`]
//! (`ModelWeights`) with strict fail-closed validation on tensor existence, exact geometry,
//! supported quantization formats, bounded context budgets, and upfront element finiteness
//! (`NaN` / `±Inf` rejection) per ADR-045.

#![deny(unsafe_op_in_unsafe_fn)]

mod biosignal;
mod bridge;
mod cad_surrogate;
mod combinatorial;
mod common;
mod decision_transformer;
mod esm2;
mod fno;
mod ft_transformer;
mod gnn;
mod kernels_compat;
mod tabpfn;
mod ttm;
mod ttm_r2;
mod weather;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_m12;

pub use biosignal::{
    BiosignalAbstentionReason, BiosignalBackbone, BiosignalConfig, BiosignalFoundationRecipe,
    BiosignalPrediction,
};
pub use bridge::{
    MmprojLatentBridge, forward_with_soft_prompt, project_graph_readout_to_soft_prompt,
    project_machine_latent_to_soft_prompt,
};
pub use cad_surrogate::{
    BedNestingResult, BuildVolume, FdmEstimate, FdmPartMetrics, FdmPrintParams, NestablePart,
    PlacedPart, SpiceSiInput, SpiceSiPrediction, StructuralFeaInput, StructuralFeaPrediction,
    ThermalFeaInput, ThermalFeaPrediction, estimate_fdm_print, material_thermal_props,
    pack_parts_on_build_plates, predict_spice_si, predict_structural_fea, predict_thermal_fea,
    verify_no_overlap,
};
pub use combinatorial::{
    CqrCalibrator, DagScheduleEntry, DagScheduleResult, DagTaskNode, SplitConformalCalibrator,
    VrpInstance, VrpSolution, empirical_coverage, solve_cvrp_pointer, solve_dag_job_shop,
};
pub use decision_transformer::DecisionTransformerRecipe;
pub use esm2::{
    AminoAcidPolicy, ESM2_CLS_TOKEN_ID, ESM2_EOS_TOKEN_ID, ESM2_MASK_TOKEN_ID, ESM2_PAD_TOKEN_ID,
    ESM2_UNK_TOKEN_ID, ESM2_VOCAB_SIZE, Esm2Output, Esm2OutputMode, Esm2ProteinRecipe,
    amino_acid_to_token_id, encode_amino_acid_sequence, token_id_to_symbol,
};
pub use fno::{FnoDimension, FourierNeuralOperatorRecipe};
pub use ft_transformer::FtTransformerRecipe;
pub use gnn::{
    EdgeScoringMode, GnnLayerKind, GnnMessagePassingRecipe, GnnOutputMode, GraphPoolingMode,
    GraphormerRecipe, pool_graph_readout, score_edges,
};
pub use tabpfn::TabPfnV2Recipe;
pub use ttm::TtmRecipe;
pub use weather::{
    CorrDiffMiniConfig, CorrDiffMiniRecipe, CorrDiffMiniResult, MicroWeatherField,
    WeatherHazardCell, WeatherHazardKind,
};

/// Canonical crate identifier for this architecture recipe package.
pub const CRATE_NAME: &str = env!("CARGO_PKG_NAME");

/// Canonical SPDX license identifier for this architecture recipe package.
pub const CRATE_LICENSE: &str = "LGPL-3.0-only WITH LGPL-3.0-linking-exception";

/// Returns the crate description configured in `Cargo.toml`.
#[must_use]
pub const fn crate_description() -> &'static str {
    env!("CARGO_PKG_DESCRIPTION")
}
