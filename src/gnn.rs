//! Sparse Graph Neural Network recipes (`GCN`, `GAT`, and `Graphormer`) with zero-KV execution,
//! CSR topology validation, node/edge/graph prediction heads, and `MmprojLatentBridge` wiring.
//!
//! Covers M12 issues `#27`–`#30`.

use std::collections::VecDeque;

use jero_core::{
    ArchRecipe, ExecutionContext, K3Error, ModelMetadata, ModelWeights, QuantType,
    SparseGraphFormat, SparseGraphView,
};

use crate::bridge::{MmprojLatentBridge, project_graph_readout_to_soft_prompt};
use crate::common::{
    bounds_err, checked_mul, dot_slice, layernorm_seq, mismatch_err, run_bidirectional_mha,
    softmax_inplace, validate_finite_slice, validate_quant_and_arch,
};
use crate::kernels_compat::{
    edge_softmax_gat_f32, gelu_inplace_f32, is_supported_quant, spmm_csr_f32,
};

/// Global graph readout pooling reduction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GraphPoolingMode {
    /// Element-wise sum across all nodes.
    Sum,
    /// Element-wise arithmetic mean across all nodes.
    Mean,
    /// Element-wise maximum across all nodes.
    Max,
}

/// Edge/link scoring head formulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgeScoringMode {
    /// Symmetric inner product `dot(h_u, h_v)`.
    DotProduct,
    /// Bilinear form `h_u^T W h_v`.
    Bilinear,
}

/// Message-passing layer type for [`GnnMessagePassingRecipe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GnnLayerKind {
    /// Kipf & Welling symmetrically normalized Graph Convolutional layer (`D^-1/2 (A + I) D^-1/2 X W`).
    Gcn,
    /// Veličković et al. multi-head Graph Attention layer with CSR segment softmax.
    Gat,
}

/// Prediction head mode emitted by [`GnnMessagePassingRecipe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GnnOutputMode {
    /// Flattened node representations `[num_nodes * out_dim]`.
    NodeClassification,
    /// Edge/link scores `[num_edges]`.
    LinkScoring,
    /// Pooled graph embedding `[out_dim]`.
    GraphReadout,
}

/// CSR message-passing Graph Neural Network recipe supporting `GCN` and multi-head `GAT`.
#[derive(Debug, Clone, PartialEq)]
pub struct GnnMessagePassingRecipe {
    /// Message-passing operator (`Gcn` or `Gat`).
    pub layer_kind: GnnLayerKind,
    /// Input node feature width.
    pub in_dim: usize,
    /// Hidden / output representation width.
    pub out_dim: usize,
    /// Number of attention heads (used for `Gat`, must divide `out_dim`).
    pub num_heads: usize,
    /// `LeakyReLU` negative slope for `Gat` edge attention logits.
    pub leaky_relu_slope: f32,
    /// Whether to add self-loops `(A + I)` during message passing.
    pub add_self_loops: bool,
    /// Reject negative edge weights upfront when `true`.
    pub disallow_negative_edge_weights: bool,
    /// Global pooling operator for graph-level readouts.
    pub pooling: GraphPoolingMode,
    /// Edge scoring formulation for link prediction.
    pub edge_scoring: EdgeScoringMode,
    /// Default output head executed by [`ArchRecipe::forward_classify`].
    pub output_mode: GnnOutputMode,
}

impl Default for GnnMessagePassingRecipe {
    fn default() -> Self {
        Self {
            layer_kind: GnnLayerKind::Gcn,
            in_dim: 4,
            out_dim: 4,
            num_heads: 1,
            leaky_relu_slope: 0.2,
            add_self_loops: true,
            disallow_negative_edge_weights: true,
            pooling: GraphPoolingMode::Mean,
            edge_scoring: EdgeScoringMode::DotProduct,
            output_mode: GnnOutputMode::GraphReadout,
        }
    }
}

impl GnnMessagePassingRecipe {
    /// Creates a new `GCN` recipe with explicit input and output widths.
    #[must_use]
    pub fn gcn(in_dim: usize, out_dim: usize) -> Self {
        Self {
            layer_kind: GnnLayerKind::Gcn,
            in_dim,
            out_dim,
            num_heads: 1,
            ..Self::default()
        }
    }

    /// Creates a new multi-head `GAT` recipe (`out_dim % num_heads == 0`).
    #[must_use]
    pub fn gat(in_dim: usize, out_dim: usize, num_heads: usize) -> Self {
        Self {
            layer_kind: GnnLayerKind::Gat,
            in_dim,
            out_dim,
            num_heads,
            ..Self::default()
        }
    }

    /// Validates static GNN recipe parameters.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if dimensions, head divisibility, or slope are invalid.
    pub fn validate_config(&self) -> Result<(), K3Error> {
        if self.in_dim == 0 || self.out_dim == 0 || self.num_heads == 0 {
            return Err(mismatch_err(
                self.architecture_id(),
                "GNN in_dim, out_dim, and num_heads must all be non-zero",
            ));
        }
        if self.layer_kind == GnnLayerKind::Gat && self.out_dim % self.num_heads != 0 {
            return Err(mismatch_err(
                self.architecture_id(),
                format!(
                    "GAT out_dim ({}) must be divisible by num_heads ({})",
                    self.out_dim, self.num_heads
                ),
            ));
        }
        if !self.leaky_relu_slope.is_finite() || self.leaky_relu_slope < 0.0 {
            return Err(mismatch_err(
                self.architecture_id(),
                "leaky_relu_slope must be finite and non-negative",
            ));
        }
        Ok(())
    }

    /// Runs a single normalized-adjacency `GCN` layer directly over validated CSR slices:
    /// `H = ReLU(D^-1/2 * (A + I?) * D^-1/2 * X * W + b)`.
    ///
    /// Uses [`spmm_csr_f32`] from `jero-kernels-rvv` (or scalar fallback without `with-kernels`).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on malformed CSR offsets, negative edge weights (when
    /// disallowed), shape mismatches, or non-finite values.
    #[expect(
        clippy::too_many_arguments,
        reason = "direct CSR GCN execution accepts explicit graph topology, features, and weight slices"
    )]
    pub fn forward_csr_gcn(
        &self,
        num_nodes: u32,
        row_ptr: &[u32],
        col_idx: &[u32],
        edge_weights: Option<&[f32]>,
        node_features: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        apply_relu: bool,
    ) -> Result<Vec<f32>, K3Error> {
        self.validate_config()?;
        let n_nodes = num_nodes as usize;
        validate_csr_arrays(num_nodes, row_ptr, col_idx)?;
        let expected_x = checked_mul("gnn_x", n_nodes, self.in_dim)?;
        let expected_w = checked_mul("gnn_w", self.in_dim, self.out_dim)?;
        if node_features.len() != expected_x || weight.len() != expected_w {
            return Err(bounds_err(
                "gnn_gcn",
                expected_x,
                node_features.len(),
                "GCN node_features or weight length mismatch".to_owned(),
            ));
        }
        validate_finite_slice("gnn_node_features", node_features)?;
        validate_finite_slice("gnn_weight", weight)?;
        if let Some(b) = bias {
            if b.len() != self.out_dim {
                return Err(bounds_err(
                    "gnn_bias",
                    self.out_dim,
                    b.len(),
                    "GCN bias length mismatch".to_owned(),
                ));
            }
            validate_finite_slice("gnn_bias", b)?;
        }
        if let Some(ew) = edge_weights {
            if ew.len() != col_idx.len() {
                return Err(bounds_err(
                    "gnn_edge_weights",
                    col_idx.len(),
                    ew.len(),
                    "edge_weights length must match col_idx".to_owned(),
                ));
            }
            validate_finite_slice("gnn_edge_weights", ew)?;
            if self.disallow_negative_edge_weights && ew.iter().any(|&v| v < 0.0) {
                return Err(bounds_err(
                    "gnn_edge_weights",
                    ew.len(),
                    ew.len(),
                    "negative edge weights are disallowed".to_owned(),
                ));
            }
        }

        // Build optionally self-looped CSR with symmetric GCN normalization.
        let (norm_rp, norm_ci, norm_val) =
            build_normalized_csr(n_nodes, row_ptr, col_idx, edge_weights, self.add_self_loops);

        // XW: [n_nodes, out_dim]
        let out_total = checked_mul("gnn_out", n_nodes, self.out_dim)?;
        let mut xw = vec![0.0_f32; out_total];
        for n in 0..n_nodes {
            let x_row = &node_features[n * self.in_dim..(n + 1) * self.in_dim];
            let dst = &mut xw[n * self.out_dim..(n + 1) * self.out_dim];
            for (o, slot) in dst.iter_mut().enumerate() {
                let w_row = &weight[o * self.in_dim..(o + 1) * self.in_dim];
                *slot = dot_slice(x_row, w_row);
            }
        }

        let mut out = vec![0.0_f32; out_total];
        spmm_csr_f32(
            &mut out,
            &norm_rp,
            &norm_ci,
            &norm_val,
            &xw,
            n_nodes,
            self.out_dim,
        )?;

        for row in out.chunks_exact_mut(self.out_dim) {
            if let Some(b) = bias {
                for (dst, &bv) in row.iter_mut().zip(b.iter()) {
                    *dst += bv;
                }
            }
            if apply_relu {
                for dst in row {
                    if *dst < 0.0 {
                        *dst = 0.0;
                    }
                }
            }
        }
        validate_finite_slice("gnn_gcn_out", &out)?;
        Ok(out)
    }

    /// Runs a multi-head `GAT` layer over validated CSR slices using [`edge_softmax_gat_f32`] and
    /// [`spmm_csr_f32`].
    ///
    /// Weight layout:
    /// - `weight`: `[out_dim, in_dim]` row-major (`out_dim = num_heads * head_dim`)
    /// - `attn_src`: `[num_heads, head_dim]`
    /// - `attn_dst`: `[num_heads, head_dim]`
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on invalid CSR structure, dimension mismatch, or non-finite inputs.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "direct CSR GAT execution takes graph topology, projected weights, and dual attention vectors"
    )]
    pub fn forward_csr_gat(
        &self,
        num_nodes: u32,
        row_ptr: &[u32],
        col_idx: &[u32],
        node_features: &[f32],
        weight: &[f32],
        attn_src: &[f32],
        attn_dst: &[f32],
        bias: Option<&[f32]>,
    ) -> Result<Vec<f32>, K3Error> {
        self.validate_config()?;
        if self.out_dim % self.num_heads != 0 {
            return Err(mismatch_err(
                self.architecture_id(),
                "GAT out_dim must be divisible by num_heads",
            ));
        }
        let n_nodes = num_nodes as usize;
        let head_dim = self.out_dim / self.num_heads;
        validate_csr_arrays(num_nodes, row_ptr, col_idx)?;
        let expected_x = checked_mul("gat_x", n_nodes, self.in_dim)?;
        let expected_w = checked_mul("gat_w", self.out_dim, self.in_dim)?;
        if node_features.len() != expected_x
            || weight.len() != expected_w
            || attn_src.len() != self.out_dim
            || attn_dst.len() != self.out_dim
        {
            return Err(bounds_err(
                "gnn_gat",
                expected_w,
                weight.len(),
                "GAT input or parameter buffer length mismatch".to_owned(),
            ));
        }
        validate_finite_slice("gat_node_features", node_features)?;
        validate_finite_slice("gat_weight", weight)?;
        validate_finite_slice("gat_attn_src", attn_src)?;
        validate_finite_slice("gat_attn_dst", attn_dst)?;
        if let Some(b) = bias {
            if b.len() != self.out_dim {
                return Err(bounds_err(
                    "gat_bias",
                    self.out_dim,
                    b.len(),
                    "GAT bias length mismatch".to_owned(),
                ));
            }
            validate_finite_slice("gat_bias", b)?;
        }

        let (eff_rp, eff_ci) = if self.add_self_loops {
            add_self_loops_csr(n_nodes, row_ptr, col_idx)
        } else {
            (row_ptr.to_vec(), col_idx.to_vec())
        };
        let nnz = eff_ci.len();

        let total_out = checked_mul("gat_out", n_nodes, self.out_dim)?;
        let mut h_proj = vec![0.0_f32; total_out];
        for n in 0..n_nodes {
            let x_row = &node_features[n * self.in_dim..(n + 1) * self.in_dim];
            let dst = &mut h_proj[n * self.out_dim..(n + 1) * self.out_dim];
            for (o, slot) in dst.iter_mut().enumerate() {
                let w_row = &weight[o * self.in_dim..(o + 1) * self.in_dim];
                *slot = dot_slice(x_row, w_row);
            }
        }

        let mut out = vec![0.0_f32; total_out];
        let mut head_feats = vec![0.0_f32; n_nodes * head_dim];
        let mut head_out = vec![0.0_f32; n_nodes * head_dim];
        let mut edge_logits = vec![0.0_f32; nnz];
        let mut edge_alpha = vec![0.0_f32; nnz];
        let mut score_src = vec![0.0_f32; n_nodes];
        let mut score_dst = vec![0.0_f32; n_nodes];

        for h in 0..self.num_heads {
            let h_off = h * head_dim;
            let a_src = &attn_src[h_off..h_off + head_dim];
            let a_dst = &attn_dst[h_off..h_off + head_dim];
            for n in 0..n_nodes {
                let slice = &h_proj[n * self.out_dim + h_off..n * self.out_dim + h_off + head_dim];
                head_feats[n * head_dim..(n + 1) * head_dim].copy_from_slice(slice);
                score_dst[n] = dot_slice(slice, a_dst);
                score_src[n] = dot_slice(slice, a_src);
            }
            for dst_n in 0..n_nodes {
                let start = eff_rp[dst_n] as usize;
                let end = eff_rp[dst_n + 1] as usize;
                for e in start..end {
                    let src_n = eff_ci[e] as usize;
                    edge_logits[e] = score_dst[dst_n] + score_src[src_n];
                }
            }
            edge_softmax_gat_f32(
                &mut edge_alpha,
                &edge_logits,
                &eff_rp,
                n_nodes,
                self.leaky_relu_slope,
            )?;
            spmm_csr_f32(
                &mut head_out,
                &eff_rp,
                &eff_ci,
                &edge_alpha,
                &head_feats,
                n_nodes,
                head_dim,
            )?;
            for n in 0..n_nodes {
                let dst = &mut out[n * self.out_dim + h_off..n * self.out_dim + h_off + head_dim];
                dst.copy_from_slice(&head_out[n * head_dim..(n + 1) * head_dim]);
            }
        }

        if let Some(b) = bias {
            for row in out.chunks_exact_mut(self.out_dim) {
                for (dst, &bv) in row.iter_mut().zip(b.iter()) {
                    *dst += bv;
                }
            }
        }
        validate_finite_slice("gnn_gat_out", &out)?;
        Ok(out)
    }

    /// Executes [`GnnMessagePassingRecipe`] against a validated [`SparseGraphView`] and projects
    /// the resulting graph readout into Layer-0 soft-prompt embeddings via [`MmprojLatentBridge`].
    ///
    /// # Errors
    /// Returns [`K3Error`] if graph validation, message passing, or bridge projection fails.
    pub fn encode_and_bridge(
        &self,
        graph: &SparseGraphView<'_>,
        gnn_weight: &[f32],
        gnn_bias: Option<&[f32]>,
        bridge: &MmprojLatentBridge,
        bridge_weights: &dyn ModelWeights,
        out_soft_prompt: &mut [f32],
    ) -> Result<usize, K3Error> {
        let (row_ptr, col_idx) = extract_csr_from_view(graph)?;
        let edge_weights = extract_scalar_edge_weights(graph);
        let node_out = self.forward_csr_gcn(
            graph.num_nodes(),
            &row_ptr,
            &col_idx,
            edge_weights.as_deref(),
            graph.node_features(),
            gnn_weight,
            gnn_bias,
            true,
        )?;
        let readout = pool_graph_readout(
            &node_out,
            graph.num_nodes() as usize,
            self.out_dim,
            self.pooling,
        )?;
        project_graph_readout_to_soft_prompt(bridge, &readout, bridge_weights, out_soft_prompt)
    }
}

impl ArchRecipe for GnnMessagePassingRecipe {
    fn architecture_id(&self) -> &'static str {
        match self.layer_kind {
            GnnLayerKind::Gcn => "gcn",
            GnnLayerKind::Gat => "gat",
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
        self.validate_config()?;
        validate_quant_and_arch(self, metadata, weights)?;
        let _ = weights.tensor("gnn.0.weight")?;
        Ok(())
    }

    fn prefill_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture_id(),
            "zero-KV GNN recipe does not support autoregressive prefill_step",
        ))
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture_id(),
            "zero-KV GNN recipe does not support autoregressive decode_step",
        ))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches CSR validation, GCN/GAT execution, and node/graph/link heads"
    )]
    fn forward_classify(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        let graph = ctx.sparse_graph().ok_or_else(|| {
            bounds_err(
                "sparse_graph",
                1,
                0,
                "GnnMessagePassingRecipe requires ExecutionContext::with_sparse_graph".to_owned(),
            )
        })?;
        if graph.node_feature_dim() as usize != self.in_dim {
            return Err(bounds_err(
                "gnn_node_feature_dim",
                self.in_dim,
                graph.node_feature_dim() as usize,
                format!(
                    "graph node_feature_dim ({}) != recipe in_dim ({})",
                    graph.node_feature_dim(),
                    self.in_dim
                ),
            ));
        }
        let (row_ptr, col_idx) = extract_csr_from_view(graph)?;
        let w_view = weights.tensor("gnn.0.weight")?;
        let w = crate::common::dequantize_all_finite(&w_view, "gnn.0.weight")?;
        let b = if weights.contains_tensor("gnn.0.bias") {
            let bv = weights.tensor("gnn.0.bias")?;
            Some(crate::common::dequantize_all_finite(&bv, "gnn.0.bias")?)
        } else {
            None
        };

        let node_out = match self.layer_kind {
            GnnLayerKind::Gcn => {
                let ew = extract_scalar_edge_weights(graph);
                self.forward_csr_gcn(
                    graph.num_nodes(),
                    &row_ptr,
                    &col_idx,
                    ew.as_deref(),
                    graph.node_features(),
                    &w,
                    b.as_deref(),
                    true,
                )?
            }
            GnnLayerKind::Gat => {
                let a_src_v = weights.tensor("gnn.0.attn_src")?;
                let a_dst_v = weights.tensor("gnn.0.attn_dst")?;
                let a_src = crate::common::dequantize_all_finite(&a_src_v, "gnn.0.attn_src")?;
                let a_dst = crate::common::dequantize_all_finite(&a_dst_v, "gnn.0.attn_dst")?;
                self.forward_csr_gat(
                    graph.num_nodes(),
                    &row_ptr,
                    &col_idx,
                    graph.node_features(),
                    &w,
                    &a_src,
                    &a_dst,
                    b.as_deref(),
                )?
            }
        };

        let emitted = match self.output_mode {
            GnnOutputMode::NodeClassification => node_out,
            GnnOutputMode::GraphReadout => pool_graph_readout(
                &node_out,
                graph.num_nodes() as usize,
                self.out_dim,
                self.pooling,
            )?,
            GnnOutputMode::LinkScoring => {
                let bilinear_w = if self.edge_scoring == EdgeScoringMode::Bilinear {
                    let bv = weights.tensor("gnn.edge.weight")?;
                    Some(crate::common::dequantize_all_finite(
                        &bv,
                        "gnn.edge.weight",
                    )?)
                } else {
                    None
                };
                score_edges(
                    &node_out,
                    graph.num_nodes(),
                    self.out_dim,
                    &row_ptr,
                    &col_idx,
                    self.edge_scoring,
                    bilinear_w.as_deref(),
                )?
            }
        };

        let logits = ctx.logits_mut();
        if logits.len() < emitted.len() {
            return Err(bounds_err(
                "logits",
                emitted.len(),
                logits.len(),
                "output logits buffer too small for GNN result".to_owned(),
            ));
        }
        logits[..emitted.len()].copy_from_slice(&emitted);
        Ok(())
    }
}

/// Pools node embeddings `[num_nodes, feat_dim]` into a single graph-level readout `[feat_dim]`.
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] if dimensions are zero, lengths mismatch, or inputs are non-finite.
pub fn pool_graph_readout(
    node_embeddings: &[f32],
    num_nodes: usize,
    feat_dim: usize,
    mode: GraphPoolingMode,
) -> Result<Vec<f32>, K3Error> {
    if num_nodes == 0 || feat_dim == 0 {
        return Err(bounds_err(
            "graph_pool",
            1,
            0,
            "num_nodes and feat_dim must be non-zero".to_owned(),
        ));
    }
    let total = checked_mul("graph_pool", num_nodes, feat_dim)?;
    if node_embeddings.len() != total {
        return Err(bounds_err(
            "graph_pool",
            total,
            node_embeddings.len(),
            "node_embeddings length mismatch".to_owned(),
        ));
    }
    validate_finite_slice("graph_pool_input", node_embeddings)?;
    let mut out = match mode {
        GraphPoolingMode::Max => vec![f32::NEG_INFINITY; feat_dim],
        GraphPoolingMode::Sum | GraphPoolingMode::Mean => vec![0.0_f32; feat_dim],
    };
    for row in node_embeddings.chunks_exact(feat_dim) {
        for (dst, &val) in out.iter_mut().zip(row.iter()) {
            match mode {
                GraphPoolingMode::Sum | GraphPoolingMode::Mean => *dst += val,
                GraphPoolingMode::Max => {
                    if val > *dst {
                        *dst = val;
                    }
                }
            }
        }
    }
    if mode == GraphPoolingMode::Mean {
        #[expect(clippy::cast_precision_loss, reason = "num_nodes fits in f32")]
        let inv = 1.0_f32 / (num_nodes as f32);
        for dst in &mut out {
            *dst *= inv;
        }
    }
    validate_finite_slice("graph_pool_output", &out)?;
    Ok(out)
}

/// Scores every directed CSR edge `(u, v)` using dot-product or bilinear link prediction.
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] on invalid CSR indices, missing/mismatched bilinear
/// weights, or non-finite values.
pub fn score_edges(
    node_embeddings: &[f32],
    num_nodes: u32,
    feat_dim: usize,
    row_ptr: &[u32],
    col_idx: &[u32],
    mode: EdgeScoringMode,
    bilinear_weight: Option<&[f32]>,
) -> Result<Vec<f32>, K3Error> {
    validate_csr_arrays(num_nodes, row_ptr, col_idx)?;
    let n_nodes = num_nodes as usize;
    let total = checked_mul("edge_score_nodes", n_nodes, feat_dim)?;
    if feat_dim == 0 || node_embeddings.len() != total {
        return Err(bounds_err(
            "edge_score_nodes",
            total,
            node_embeddings.len(),
            "node_embeddings length mismatch".to_owned(),
        ));
    }
    validate_finite_slice("edge_score_nodes", node_embeddings)?;
    if mode == EdgeScoringMode::Bilinear {
        let req = checked_mul("bilinear_weight", feat_dim, feat_dim)?;
        let Some(bw) = bilinear_weight else {
            return Err(bounds_err(
                "bilinear_weight",
                req,
                0,
                "Bilinear edge scoring requires a [feat_dim, feat_dim] weight matrix".to_owned(),
            ));
        };
        if bw.len() != req {
            return Err(bounds_err(
                "bilinear_weight",
                req,
                bw.len(),
                "bilinear weight length mismatch".to_owned(),
            ));
        }
        validate_finite_slice("bilinear_weight", bw)?;
    }

    let mut scores = Vec::with_capacity(col_idx.len());
    let mut tmp = if mode == EdgeScoringMode::Bilinear {
        vec![0.0_f32; feat_dim]
    } else {
        Vec::new()
    };
    for u in 0..n_nodes {
        let hu = &node_embeddings[u * feat_dim..(u + 1) * feat_dim];
        let start = row_ptr[u] as usize;
        let end = row_ptr[u + 1] as usize;
        for &v_u32 in &col_idx[start..end] {
            let v = v_u32 as usize;
            let hv = &node_embeddings[v * feat_dim..(v + 1) * feat_dim];
            let s = match mode {
                EdgeScoringMode::DotProduct => dot_slice(hu, hv),
                EdgeScoringMode::Bilinear => {
                    let bw = bilinear_weight.unwrap_or(&[]);
                    for (r, slot) in tmp.iter_mut().enumerate() {
                        *slot = dot_slice(&bw[r * feat_dim..(r + 1) * feat_dim], hv);
                    }
                    dot_slice(hu, &tmp)
                }
            };
            scores.push(s);
        }
    }
    validate_finite_slice("edge_scores", &scores)?;
    Ok(scores)
}

/// Permutation-equivariant `Graphormer` recipe featuring in/out-degree centrality embeddings and
/// clamped shortest-path spatial attention bias, bridged into LLM Layer-0 soft prompts via
/// [`MmprojLatentBridge`].
#[derive(Debug, Clone, PartialEq)]
pub struct GraphormerRecipe {
    /// Input node feature dimension.
    pub in_dim: usize,
    /// Transformer hidden dimension (`d_model`).
    pub d_model: usize,
    /// Number of attention heads (`d_model % num_heads == 0`).
    pub num_heads: usize,
    /// Maximum in/out degree bucket before clamping (`0..=max_degree`).
    pub max_degree: u32,
    /// Maximum shortest-path distance bucket (`0..=max_spatial_dist`; unreachable maps to `max_spatial_dist + 1`).
    pub max_spatial_dist: u32,
    /// `LayerNorm` epsilon.
    pub norm_eps: f32,
    /// Graph readout pooling strategy.
    pub pooling: GraphPoolingMode,
}

impl Default for GraphormerRecipe {
    fn default() -> Self {
        Self {
            in_dim: 4,
            d_model: 8,
            num_heads: 2,
            max_degree: 8,
            max_spatial_dist: 6,
            norm_eps: 1e-5,
            pooling: GraphPoolingMode::Mean,
        }
    }
}

impl GraphormerRecipe {
    /// Creates a new `GraphormerRecipe` with explicit widths and bucket caps.
    #[must_use]
    pub fn new(
        in_dim: usize,
        d_model: usize,
        num_heads: usize,
        max_degree: u32,
        max_spatial_dist: u32,
    ) -> Self {
        Self {
            in_dim,
            d_model,
            num_heads,
            max_degree,
            max_spatial_dist,
            ..Self::default()
        }
    }

    /// Number of distinct shortest-path spatial bias bins (`max_spatial_dist + 2`: `0..=max` plus unreachable bin).
    #[must_use]
    pub const fn spatial_bin_count(&self) -> usize {
        (self.max_spatial_dist as usize).saturating_add(2)
    }

    /// Number of distinct degree centrality buckets (`max_degree + 1`).
    #[must_use]
    pub const fn degree_bin_count(&self) -> usize {
        (self.max_degree as usize).saturating_add(1)
    }

    /// Computes in-degree and out-degree centrality counts clamped to `self.max_degree`.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if the CSR structure is malformed.
    pub fn compute_clamped_degrees(
        &self,
        num_nodes: u32,
        row_ptr: &[u32],
        col_idx: &[u32],
    ) -> Result<(Vec<u32>, Vec<u32>), K3Error> {
        validate_csr_arrays(num_nodes, row_ptr, col_idx)?;
        let n = num_nodes as usize;
        let mut out_deg = vec![0_u32; n];
        let mut in_deg = vec![0_u32; n];
        for u in 0..n {
            let start = row_ptr[u] as usize;
            let end = row_ptr[u + 1] as usize;
            out_deg[u] = u32::try_from(end - start)
                .unwrap_or(self.max_degree)
                .min(self.max_degree);
            for &v in &col_idx[start..end] {
                let slot = &mut in_deg[v as usize];
                *slot = slot.saturating_add(1).min(self.max_degree);
            }
        }
        Ok((in_deg, out_deg))
    }

    /// Computes all-pairs shortest-path distance buckets `[num_nodes * num_nodes]` via BFS.
    /// Distances exceeding `self.max_spatial_dist` clamp to `self.max_spatial_dist`; unreachable
    /// pairs map to the explicit unknown bin `self.max_spatial_dist + 1`.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if CSR offsets or indices are invalid.
    pub fn compute_spatial_distance_bins(
        &self,
        num_nodes: u32,
        row_ptr: &[u32],
        col_idx: &[u32],
    ) -> Result<Vec<u32>, K3Error> {
        validate_csr_arrays(num_nodes, row_ptr, col_idx)?;
        let n = num_nodes as usize;
        let unknown_bin = self.max_spatial_dist.saturating_add(1);
        let mut bins = vec![unknown_bin; checked_mul("graphormer_spd", n, n)?];
        let mut queue = VecDeque::with_capacity(n);
        let mut dist = vec![u32::MAX; n];

        for src in 0..n {
            dist.fill(u32::MAX);
            dist[src] = 0;
            queue.clear();
            queue.push_back(src);
            while let Some(u) = queue.pop_front() {
                let d_next = dist[u].saturating_add(1);
                let start = row_ptr[u] as usize;
                let end = row_ptr[u + 1] as usize;
                for &v_u32 in &col_idx[start..end] {
                    let v = v_u32 as usize;
                    if dist[v] == u32::MAX {
                        dist[v] = d_next;
                        queue.push_back(v);
                    }
                }
            }
            for (dst, &d) in dist.iter().enumerate() {
                bins[src * n + dst] = if d == u32::MAX {
                    unknown_bin
                } else {
                    d.min(self.max_spatial_dist)
                };
            }
        }
        Ok(bins)
    }

    /// Runs a permutation-equivariant `Graphormer` forward block returning per-node embeddings
    /// `[num_nodes * d_model]`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid dimensions, malformed CSR arrays, or non-finite inputs.
    #[expect(
        clippy::too_many_arguments,
        reason = "direct Graphormer execution accepts explicit graph topology, centrality tables, and spatial bias"
    )]
    pub fn forward_graphormer(
        &self,
        num_nodes: u32,
        row_ptr: &[u32],
        col_idx: &[u32],
        node_features: &[f32],
        input_proj: &[f32],
        in_deg_emb: &[f32],
        out_deg_emb: &[f32],
        spatial_bias_table: &[f32],
        norm_w: &[f32],
        norm_b: &[f32],
    ) -> Result<Vec<f32>, K3Error> {
        if self.in_dim == 0
            || self.d_model == 0
            || self.num_heads == 0
            || self.d_model % self.num_heads != 0
        {
            return Err(mismatch_err(
                self.architecture_id(),
                "invalid Graphormer dimensions or head count",
            ));
        }
        let n = num_nodes as usize;
        let d = self.d_model;
        let (in_deg, out_deg) = self.compute_clamped_degrees(num_nodes, row_ptr, col_idx)?;
        let spd_bins = self.compute_spatial_distance_bins(num_nodes, row_ptr, col_idx)?;
        let deg_bins = self.degree_bin_count();
        let spd_count = self.spatial_bin_count();

        let expected_x = checked_mul("graphormer_x", n, self.in_dim)?;
        let expected_p = checked_mul("graphormer_proj", d, self.in_dim)?;
        let expected_deg = checked_mul("graphormer_deg_emb", deg_bins, d)?;
        let expected_spd = checked_mul("graphormer_spd_bias", spd_count, self.num_heads)?;
        if node_features.len() != expected_x
            || input_proj.len() != expected_p
            || in_deg_emb.len() != expected_deg
            || out_deg_emb.len() != expected_deg
            || spatial_bias_table.len() != expected_spd
            || norm_w.len() != d
            || norm_b.len() != d
        {
            return Err(bounds_err(
                "graphormer",
                expected_deg,
                in_deg_emb.len(),
                "Graphormer input or parameter shape mismatch".to_owned(),
            ));
        }
        validate_finite_slice("graphormer_x", node_features)?;
        validate_finite_slice("graphormer_proj", input_proj)?;
        validate_finite_slice("graphormer_in_deg", in_deg_emb)?;
        validate_finite_slice("graphormer_out_deg", out_deg_emb)?;
        validate_finite_slice("graphormer_spd_bias", spatial_bias_table)?;

        let mut h = vec![0.0_f32; checked_mul("graphormer_h", n, d)?];
        for i in 0..n {
            let x_row = &node_features[i * self.in_dim..(i + 1) * self.in_dim];
            let id_bin = in_deg[i] as usize;
            let od_bin = out_deg[i] as usize;
            for c in 0..d {
                let p_row = &input_proj[c * self.in_dim..(c + 1) * self.in_dim];
                h[i * d + c] = dot_slice(x_row, p_row)
                    + in_deg_emb[id_bin * d + c]
                    + out_deg_emb[od_bin * d + c];
            }
        }

        let mut normed = vec![0.0_f32; h.len()];
        layernorm_seq(&mut normed, &h, n, d, norm_w, norm_b, self.norm_eps)?;

        // Spatial-biased multi-head self-attention (permutation-equivariant).
        let head_dim = d / self.num_heads;
        #[expect(clippy::cast_precision_loss, reason = "head_dim fits cleanly in f32")]
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let mut attn_out = vec![0.0_f32; h.len()];
        let mut scores = vec![0.0_f32; n];
        for q_i in 0..n {
            for hd in 0..self.num_heads {
                let h_off = hd * head_dim;
                let q_vec = &normed[q_i * d + h_off..q_i * d + h_off + head_dim];
                for (k_j, slot) in scores.iter_mut().enumerate() {
                    let k_vec = &normed[k_j * d + h_off..k_j * d + h_off + head_dim];
                    let bin = spd_bins[q_i * n + k_j] as usize;
                    let bias = spatial_bias_table[bin * self.num_heads + hd];
                    *slot = dot_slice(q_vec, k_vec) * scale + bias;
                }
                softmax_inplace(&mut scores)?;
                let dst = &mut attn_out[q_i * d + h_off..q_i * d + h_off + head_dim];
                for (k_j, &w) in scores.iter().enumerate() {
                    let v_vec = &normed[k_j * d + h_off..k_j * d + h_off + head_dim];
                    for (out_el, &vv) in dst.iter_mut().zip(v_vec.iter()) {
                        *out_el += w * vv;
                    }
                }
            }
        }
        gelu_inplace_f32(&mut attn_out)?;
        for (dst, &delta) in h.iter_mut().zip(attn_out.iter()) {
            *dst += delta;
        }
        // Keep helper reference warm for optional unbiased baseline parity checks.
        let _ = run_bidirectional_mha
            as fn(&[f32], &[f32], &[f32], usize, usize, usize) -> Result<Vec<f32>, K3Error>;
        validate_finite_slice("graphormer_out", &h)?;
        Ok(h)
    }

    /// Runs `Graphormer`, pools node embeddings to a graph readout, and bridges them into LLM
    /// Layer-0 soft-prompt embeddings via [`MmprojLatentBridge`].
    ///
    /// # Errors
    /// Returns [`K3Error`] if graph encoding or soft-prompt projection fails validation.
    #[expect(
        clippy::too_many_arguments,
        reason = "wires Graphormer forward pass directly into MmprojLatentBridge"
    )]
    pub fn encode_and_bridge(
        &self,
        graph: &SparseGraphView<'_>,
        input_proj: &[f32],
        in_deg_emb: &[f32],
        out_deg_emb: &[f32],
        spatial_bias_table: &[f32],
        norm_w: &[f32],
        norm_b: &[f32],
        bridge: &MmprojLatentBridge,
        bridge_weights: &dyn ModelWeights,
        out_soft_prompt: &mut [f32],
    ) -> Result<usize, K3Error> {
        let (row_ptr, col_idx) = extract_csr_from_view(graph)?;
        let node_out = self.forward_graphormer(
            graph.num_nodes(),
            &row_ptr,
            &col_idx,
            graph.node_features(),
            input_proj,
            in_deg_emb,
            out_deg_emb,
            spatial_bias_table,
            norm_w,
            norm_b,
        )?;
        let readout = pool_graph_readout(
            &node_out,
            graph.num_nodes() as usize,
            self.d_model,
            self.pooling,
        )?;
        project_graph_readout_to_soft_prompt(bridge, &readout, bridge_weights, out_soft_prompt)
    }
}

impl ArchRecipe for GraphormerRecipe {
    fn architecture_id(&self) -> &'static str {
        "graphormer"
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
        let _ = weights.tensor("graphormer.input_proj.weight")?;
        let _ = weights.tensor("graphormer.in_degree.weight")?;
        let _ = weights.tensor("graphormer.out_degree.weight")?;
        let _ = weights.tensor("graphormer.spatial_bias.weight")?;
        Ok(())
    }

    fn prefill_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture_id(),
            "zero-KV Graphormer recipe does not support prefill_step",
        ))
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(mismatch_err(
            self.architecture_id(),
            "zero-KV Graphormer recipe does not support decode_step",
        ))
    }

    fn forward_classify(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let graph = ctx.sparse_graph().ok_or_else(|| {
            bounds_err(
                "sparse_graph",
                1,
                0,
                "GraphormerRecipe requires ExecutionContext::with_sparse_graph".to_owned(),
            )
        })?;
        let (row_ptr, col_idx) = extract_csr_from_view(graph)?;
        let p = crate::common::dequantize_all_finite(
            &weights.tensor("graphormer.input_proj.weight")?,
            "graphormer.input_proj.weight",
        )?;
        let id_emb = crate::common::dequantize_all_finite(
            &weights.tensor("graphormer.in_degree.weight")?,
            "graphormer.in_degree.weight",
        )?;
        let od_emb = crate::common::dequantize_all_finite(
            &weights.tensor("graphormer.out_degree.weight")?,
            "graphormer.out_degree.weight",
        )?;
        let sb = crate::common::dequantize_all_finite(
            &weights.tensor("graphormer.spatial_bias.weight")?,
            "graphormer.spatial_bias.weight",
        )?;
        let nw = if weights.contains_tensor("graphormer.norm.weight") {
            crate::common::dequantize_all_finite(
                &weights.tensor("graphormer.norm.weight")?,
                "graphormer.norm.weight",
            )?
        } else {
            vec![1.0_f32; self.d_model]
        };
        let nb = if weights.contains_tensor("graphormer.norm.bias") {
            crate::common::dequantize_all_finite(
                &weights.tensor("graphormer.norm.bias")?,
                "graphormer.norm.bias",
            )?
        } else {
            vec![0.0_f32; self.d_model]
        };
        let node_out = self.forward_graphormer(
            graph.num_nodes(),
            &row_ptr,
            &col_idx,
            graph.node_features(),
            &p,
            &id_emb,
            &od_emb,
            &sb,
            &nw,
            &nb,
        )?;
        let readout = pool_graph_readout(
            &node_out,
            graph.num_nodes() as usize,
            self.d_model,
            self.pooling,
        )?;
        let logits = ctx.logits_mut();
        if logits.len() < readout.len() {
            return Err(bounds_err(
                "logits",
                readout.len(),
                logits.len(),
                "output logits buffer too small for Graphormer readout".to_owned(),
            ));
        }
        logits[..readout.len()].copy_from_slice(&readout);
        Ok(())
    }
}

fn validate_csr_arrays(num_nodes: u32, row_ptr: &[u32], col_idx: &[u32]) -> Result<(), K3Error> {
    let n = num_nodes as usize;
    if n == 0 {
        return Err(bounds_err(
            "csr_num_nodes",
            1,
            0,
            "num_nodes must be non-zero".to_owned(),
        ));
    }
    if row_ptr.len() != n + 1 {
        return Err(bounds_err(
            "csr_row_ptr",
            n + 1,
            row_ptr.len(),
            format!(
                "CSR row_ptr length {} != num_nodes + 1 ({})",
                row_ptr.len(),
                n + 1
            ),
        ));
    }
    if row_ptr[0] != 0 || (row_ptr[n] as usize) != col_idx.len() {
        return Err(bounds_err(
            "csr_row_ptr",
            col_idx.len(),
            row_ptr[n] as usize,
            "CSR row_ptr must start at 0 and end at col_idx.len()".to_owned(),
        ));
    }
    let mut prev = 0_u32;
    for (r, &p) in row_ptr.iter().enumerate() {
        if p < prev {
            return Err(bounds_err(
                "csr_monotonic",
                r,
                p as usize,
                "CSR row_ptr must be monotonically non-decreasing".to_owned(),
            ));
        }
        prev = p;
    }
    for (e, &c) in col_idx.iter().enumerate() {
        if c >= num_nodes {
            return Err(bounds_err(
                "csr_col_idx",
                e,
                c as usize,
                format!("CSR col_idx[{e}]={c} out of bounds for num_nodes={num_nodes}"),
            ));
        }
    }
    Ok(())
}

fn extract_csr_from_view(graph: &SparseGraphView<'_>) -> Result<(Vec<u32>, Vec<u32>), K3Error> {
    if graph.format() != SparseGraphFormat::Csr {
        return Err(bounds_err(
            "sparse_graph",
            0,
            0,
            "expected CSR SparseGraphView".to_owned(),
        ));
    }
    let n = graph.num_nodes();
    let mut row_ptr = Vec::with_capacity(n as usize + 1);
    let mut col_idx = Vec::with_capacity(graph.edge_count());
    row_ptr.push(0_u32);
    for node in 0..n {
        let nbrs = graph.neighbors_csr(node)?;
        col_idx.extend_from_slice(nbrs);
        let end = u32::try_from(col_idx.len()).map_err(|_| {
            bounds_err(
                "sparse_graph",
                usize::MAX,
                col_idx.len(),
                "edge count overflows u32".to_owned(),
            )
        })?;
        row_ptr.push(end);
    }
    validate_csr_arrays(n, &row_ptr, &col_idx)?;
    Ok((row_ptr, col_idx))
}

fn extract_scalar_edge_weights(graph: &SparseGraphView<'_>) -> Option<Vec<f32>> {
    let (raw, edge_dim) = graph.edge_features()?;
    if edge_dim == 0 {
        return None;
    }
    let dim = edge_dim as usize;
    let mut out = Vec::with_capacity(graph.edge_count());
    for chunk in raw.chunks_exact(dim) {
        out.push(chunk[0]);
    }
    Some(out)
}

fn add_self_loops_csr(n_nodes: usize, row_ptr: &[u32], col_idx: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut new_rp = Vec::with_capacity(n_nodes + 1);
    let mut new_ci = Vec::with_capacity(col_idx.len() + n_nodes);
    new_rp.push(0_u32);
    for r in 0..n_nodes {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        let r_u32 = u32::try_from(r).unwrap_or(u32::MAX);
        let mut has_self = false;
        for &c in &col_idx[start..end] {
            if c == r_u32 {
                has_self = true;
            }
            new_ci.push(c);
        }
        if !has_self {
            new_ci.push(r_u32);
        }
        new_rp.push(u32::try_from(new_ci.len()).unwrap_or(u32::MAX));
    }
    (new_rp, new_ci)
}

fn build_normalized_csr(
    n_nodes: usize,
    row_ptr: &[u32],
    col_idx: &[u32],
    edge_weights: Option<&[f32]>,
    add_self_loops: bool,
) -> (Vec<u32>, Vec<u32>, Vec<f32>) {
    let mut new_rp = Vec::with_capacity(n_nodes + 1);
    let mut new_ci = Vec::with_capacity(col_idx.len() + n_nodes);
    let mut raw_val = Vec::with_capacity(col_idx.len() + n_nodes);
    let mut deg = vec![0.0_f32; n_nodes];

    new_rp.push(0_u32);
    for r in 0..n_nodes {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        let r_u32 = u32::try_from(r).unwrap_or(u32::MAX);
        let mut has_self = false;
        for e in start..end {
            let c = col_idx[e];
            let w = edge_weights.map_or(1.0_f32, |ew| ew[e]);
            if c == r_u32 {
                has_self = true;
            }
            new_ci.push(c);
            raw_val.push(w);
            deg[r] += w;
        }
        if add_self_loops && !has_self {
            new_ci.push(r_u32);
            raw_val.push(1.0_f32);
            deg[r] += 1.0_f32;
        }
        new_rp.push(u32::try_from(new_ci.len()).unwrap_or(u32::MAX));
    }

    let inv_sqrt: Vec<f32> = deg
        .iter()
        .map(|&d| if d > 0.0 { 1.0_f32 / d.sqrt() } else { 0.0_f32 })
        .collect();
    for r in 0..n_nodes {
        let start = new_rp[r] as usize;
        let end = new_rp[r + 1] as usize;
        for e in start..end {
            let c = new_ci[e] as usize;
            raw_val[e] *= inv_sqrt[r] * inv_sqrt[c];
        }
    }
    (new_rp, new_ci, raw_val)
}
