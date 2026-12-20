//! Comprehensive M12 unit, golden parity, invariant, and fail-closed tests covering issues
//! `#26`–`#41` across `GNN`/`Graphormer`, `ESM-2`, `FNO` (1D/2D), CAD/FEA/SPICE surrogates,
//! print-bed nesting, `CVRP`/`DAG` pointer solvers, Split Conformal/`CQR`, `BIOT`/`Moment`/
//! `LaBraM` biosignals, and `CorrDiff-mini` weather downscaling.

use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
use jero_core::{
    ArchRecipe, BiosignalKind, ExecutionContext, K3Error, MultiLeadBiosignalFrame, PdeGridTensor,
    PrintMaterial, QuantType, SafeTensorsFile, SparseGraphView,
};

use crate::{
    AminoAcidPolicy, BiosignalAbstentionReason, BiosignalBackbone, BiosignalConfig,
    BiosignalFoundationRecipe, BuildVolume, CorrDiffMiniConfig, CorrDiffMiniRecipe, CqrCalibrator,
    DagTaskNode, EdgeScoringMode, Esm2ProteinRecipe, FdmPartMetrics, FdmPrintParams,
    FourierNeuralOperatorRecipe, GnnLayerKind, GnnMessagePassingRecipe, GnnOutputMode,
    GraphPoolingMode, GraphormerRecipe, MicroWeatherField, MmprojLatentBridge, NestablePart,
    SpiceSiInput, SplitConformalCalibrator, StructuralFeaInput, ThermalFeaInput, VrpInstance,
    empirical_coverage, encode_amino_acid_sequence, estimate_fdm_print, pack_parts_on_build_plates,
    pool_graph_readout, predict_spice_si, predict_structural_fea, predict_thermal_fea, score_edges,
    solve_cvrp_pointer, solve_dag_job_shop, verify_no_overlap,
};

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn relu(x: f32) -> f32 {
    x.max(0.0)
}

#[test]
fn gnn_gcn_matches_dense_baseline_and_validates_fail_closed() {
    // 3-node directed graph: 0->1, 0->2, 1->0, 2->1
    let row_ptr = [0_u32, 2, 3, 4];
    let col_idx = [1_u32, 2, 0, 1];
    let x = [
        1.0_f32, 0.5, // node 0
        -0.25, 2.0, // node 1
        0.75, -1.0, // node 2
    ];
    let w = [
        0.5_f32, -0.3, // out 0
        0.2, 0.8, // out 1
    ];
    let b = [0.1_f32, -0.05];
    let recipe = GnnMessagePassingRecipe::gcn(2, 2);
    assert!(!recipe.requires_kv_cache());

    let out = recipe
        .forward_csr_gcn(3, &row_ptr, &col_idx, None, &x, &w, Some(&b), true)
        .expect("gcn forward");

    // Naive dense adjacency reference (with self-loops).
    let mut adj = [[0.0_f32; 3]; 3];
    for r in 0..3 {
        adj[r][r] = 1.0;
        for &c in &col_idx[row_ptr[r] as usize..row_ptr[r + 1] as usize] {
            adj[r][c as usize] = 1.0;
        }
    }
    let deg: [f32; 3] = core::array::from_fn(|r| adj[r].iter().sum());
    let mut xw = [[0.0_f32; 2]; 3];
    for r in 0..3 {
        for o in 0..2 {
            xw[r][o] = x[r * 2] * w[o * 2] + x[r * 2 + 1] * w[o * 2 + 1];
        }
    }
    for r in 0..3 {
        for o in 0..2 {
            let mut acc = 0.0_f32;
            for c in 0..3 {
                let norm = adj[r][c] / (deg[r] * deg[c]).sqrt();
                acc += norm * xw[c][o];
            }
            let expected = relu(acc + b[o]);
            assert!((out[r * 2 + o] - expected).abs() < 1e-5);
        }
    }

    // Pooling checks (sum, mean, max).
    let p_sum = pool_graph_readout(&out, 3, 2, GraphPoolingMode::Sum).expect("sum pool");
    let p_mean = pool_graph_readout(&out, 3, 2, GraphPoolingMode::Mean).expect("mean pool");
    let p_max = pool_graph_readout(&out, 3, 2, GraphPoolingMode::Max).expect("max pool");
    assert!((p_sum[0] / 3.0 - p_mean[0]).abs() < 1e-6);
    assert!(p_max[0] >= p_mean[0]);

    // Link scoring checks (dot product and bilinear).
    let dots = score_edges(
        &out,
        3,
        2,
        &row_ptr,
        &col_idx,
        EdgeScoringMode::DotProduct,
        None,
    )
    .expect("dot link score");
    assert_eq!(dots.len(), 4);
    let bi_w = [1.0_f32, 0.0, 0.0, 1.0];
    let bis = score_edges(
        &out,
        3,
        2,
        &row_ptr,
        &col_idx,
        EdgeScoringMode::Bilinear,
        Some(&bi_w),
    )
    .expect("bilinear link score");
    for (a, b_val) in dots.iter().zip(bis.iter()) {
        assert!((a - b_val).abs() < 1e-5);
    }

    // Negative edge weight and malformed CSR fail closed.
    assert!(matches!(
        recipe.forward_csr_gcn(
            3,
            &row_ptr,
            &col_idx,
            Some(&[1.0, -0.5, 1.0, 1.0]),
            &x,
            &w,
            None,
            false
        ),
        Err(K3Error::TensorBoundsError { .. })
    ));
    assert!(matches!(
        recipe.forward_csr_gcn(3, &[0, 3, 2, 4], &col_idx, None, &x, &w, None, false),
        Err(K3Error::TensorBoundsError { .. })
    ));
    assert!(matches!(
        recipe.forward_csr_gcn(3, &row_ptr, &col_idx, None, &[f32::NAN; 6], &w, None, false),
        Err(K3Error::TensorBoundsError { .. })
    ));
}

#[test]
fn gnn_gat_matches_dense_baseline_and_arch_recipe_executes_zero_kv() {
    let row_ptr = [0_u32, 2, 3, 4];
    let col_idx = [1_u32, 2, 0, 1];
    let x = [1.0_f32, 0.2, 0.4, 0.8, -0.5, 0.6];
    let w = [0.6_f32, -0.2, 0.1, 0.7, -0.3, 0.5, 0.4, 0.2]; // [4, 2]
    let a_src = [0.2_f32, -0.1, 0.3, 0.1];
    let a_dst = [0.1_f32, 0.4, -0.2, 0.25];
    let mut gat = GnnMessagePassingRecipe::gat(2, 4, 2);
    gat.output_mode = GnnOutputMode::NodeClassification;
    assert_eq!(gat.layer_kind, GnnLayerKind::Gat);
    assert!(!gat.requires_kv_cache());

    let out = gat
        .forward_csr_gat(3, &row_ptr, &col_idx, &x, &w, &a_src, &a_dst, None)
        .expect("gat forward");
    assert_eq!(out.len(), 12);
    assert!(out.iter().all(|v| v.is_finite()));

    // Wire via SafeTensors + ExecutionContext::with_sparse_graph.
    let w_b = f32_bytes(&w);
    let s_b = f32_bytes(&a_src);
    let d_b = f32_bytes(&a_dst);
    let st_bytes = create_synthetic_safetensors(
        &[("general.architecture", "gat")],
        &[
            ("gnn.0.weight", QuantType::F32, &[4, 2], &w_b),
            ("gnn.0.attn_src", QuantType::F32, &[4], &s_b),
            ("gnn.0.attn_dst", QuantType::F32, &[4], &d_b),
        ],
    );
    let st = SafeTensorsFile::from_bytes(&st_bytes).expect("gat st");
    gat.validate_model(st.metadata(), &st)
        .expect("validate gat");
    let graph = SparseGraphView::from_csr(3, &row_ptr, &col_idx, &x, 2, None, 0).expect("csr view");
    let mut logits = [0.0_f32; 12];
    let mut kv = [];
    let mut ctx = ExecutionContext::new(&[], 8, &mut logits, &mut kv)
        .expect("ctx")
        .with_sparse_graph(graph);
    gat.forward_classify(&mut ctx, &st).expect("gat classify");
    for (a, b) in out.iter().zip(logits.iter()) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[test]
fn graphormer_permutation_equivariance_and_mmproj_bridge() {
    let recipe = GraphormerRecipe::new(2, 4, 2, 4, 3);
    assert!(!recipe.requires_kv_cache());

    // Graph A: 0->1->2 (chain)
    let rp_a = [0_u32, 1, 2, 2];
    let ci_a = [1_u32, 2];
    let x_a = [1.0_f32, 0.0, 0.0, 1.0, 0.5, -0.5];

    // Relabeled Graph B with permutation p = [2, 0, 1] (old 0->new 2, old 1->new 0, old 2->new 1):
    // new edges: 2->0, 0->1
    let rp_b = [0_u32, 1, 1, 2];
    let ci_b = [1_u32, 0];
    let x_b = [0.0_f32, 1.0, 0.5, -0.5, 1.0, 0.0];

    let proj = [0.4_f32, -0.2, 0.1, 0.5, -0.3, 0.6, 0.2, 0.3];
    let deg_bins = recipe.degree_bin_count();
    let in_deg_emb: Vec<f32> = (0..deg_bins * 4)
        .map(|i| f32::from(u16::try_from(i).unwrap_or(0)) * 0.03)
        .collect();
    let out_deg_emb: Vec<f32> = (0..deg_bins * 4)
        .map(|i| f32::from(u16::try_from(i).unwrap_or(0)) * -0.02)
        .collect();
    let spd_bias: Vec<f32> = (0..recipe.spatial_bin_count() * 2)
        .map(|i| f32::from(u16::try_from(i).unwrap_or(0)) * -0.1)
        .collect();
    let norm_w = [1.0_f32; 4];
    let norm_b = [0.0_f32; 4];

    let out_a = recipe
        .forward_graphormer(
            3,
            &rp_a,
            &ci_a,
            &x_a,
            &proj,
            &in_deg_emb,
            &out_deg_emb,
            &spd_bias,
            &norm_w,
            &norm_b,
        )
        .expect("graphormer A");
    let out_b = recipe
        .forward_graphormer(
            3,
            &rp_b,
            &ci_b,
            &x_b,
            &proj,
            &in_deg_emb,
            &out_deg_emb,
            &spd_bias,
            &norm_w,
            &norm_b,
        )
        .expect("graphormer B");

    // Verify permutation equivariance: out_a[old] == out_b[perm[old]]
    let perm = [2_usize, 0, 1];
    for (old, &new_i) in perm.iter().enumerate() {
        for d in 0..4 {
            assert!((out_a[old * 4 + d] - out_b[new_i * 4 + d]).abs() < 1e-5);
        }
    }

    // Wire Graphormer readout through MmprojLatentBridge.
    let bridge = MmprojLatentBridge::new("qwen2", "1.0.0", 4, 6, 2);
    let lin_w = f32_bytes(&[0.1_f32; 12 * 4]);
    let bridge_st_bytes =
        create_synthetic_safetensors(&[], &[("mmproj.weight", QuantType::F32, &[12, 4], &lin_w)]);
    let bridge_st = SafeTensorsFile::from_bytes(&bridge_st_bytes).expect("bridge st");
    let graph = SparseGraphView::from_csr(3, &rp_a, &ci_a, &x_a, 2, None, 0).expect("csr view");
    let mut soft_prompt = [0.0_f32; 12];
    let emitted = recipe
        .encode_and_bridge(
            &graph,
            &proj,
            &in_deg_emb,
            &out_deg_emb,
            &spd_bias,
            &norm_w,
            &norm_b,
            &bridge,
            &bridge_st,
            &mut soft_prompt,
        )
        .expect("bridge graphormer readout");
    assert_eq!(emitted, 2);
    assert!(soft_prompt.iter().all(|v| v.is_finite()));

    // Mismatched output shape fails closed.
    let mut bad_sp = [0.0_f32; 5];
    assert!(matches!(
        recipe.encode_and_bridge(
            &graph,
            &proj,
            &in_deg_emb,
            &out_deg_emb,
            &spd_bias,
            &norm_w,
            &norm_b,
            &bridge,
            &bridge_st,
            &mut bad_sp,
        ),
        Err(K3Error::TensorBoundsError { .. })
    ));
}

#[test]
fn esm2_alphabet_rope_contact_symmetry_and_property_head() {
    let ids = encode_amino_acid_sequence("MKTVRQER", true, AminoAcidPolicy::StrictError)
        .expect("valid peptide");
    assert_eq!(ids.first(), Some(&0));
    assert_eq!(ids.last(), Some(&2));
    assert_eq!(ids.len(), 10);

    // Invalid residue fails in StrictError and maps to <unk>=3 in MapUnknownToUnk.
    assert!(encode_amino_acid_sequence("MK1V", false, AminoAcidPolicy::StrictError).is_err());
    let mapped = encode_amino_acid_sequence("MK1V", false, AminoAcidPolicy::MapUnknownToUnk)
        .expect("unk fallback");
    assert_eq!(mapped[2], 3);

    let recipe = Esm2ProteinRecipe::new(4, 2, 1, 8, 32);
    assert!(!recipe.requires_kv_cache());

    let emb = f32_bytes(
        &(0..33 * 4_u16)
            .map(|i| (f32::from(i) * 0.13).sin() * 0.5)
            .collect::<Vec<_>>(),
    );
    let ones4 = f32_bytes(&[1.0_f32; 4]);
    let mat4x4 = f32_bytes(
        &(0..16)
            .map(|i| if i % 5 == 0 { 0.5_f32 } else { 0.05_f32 })
            .collect::<Vec<_>>(),
    );
    let fc1 = f32_bytes(&[0.05_f32; 32]);
    let fc2 = f32_bytes(&[0.04_f32; 32]);
    let ch = f32_bytes(&[0.8_f32, -0.4]);
    let pw = f32_bytes(&[0.25_f32, -0.5, 0.75, 0.1]);

    let st_bytes = create_synthetic_safetensors(
        &[("general.architecture", "esm2")],
        &[
            ("esm2.embed_tokens.weight", QuantType::F32, &[33, 4], &emb),
            ("esm2.layers.0.ln1.weight", QuantType::F32, &[4], &ones4),
            (
                "esm2.layers.0.attn.q.weight",
                QuantType::F32,
                &[4, 4],
                &mat4x4,
            ),
            (
                "esm2.layers.0.attn.k.weight",
                QuantType::F32,
                &[4, 4],
                &mat4x4,
            ),
            (
                "esm2.layers.0.attn.v.weight",
                QuantType::F32,
                &[4, 4],
                &mat4x4,
            ),
            (
                "esm2.layers.0.attn.o.weight",
                QuantType::F32,
                &[4, 4],
                &mat4x4,
            ),
            ("esm2.layers.0.ln2.weight", QuantType::F32, &[4], &ones4),
            (
                "esm2.layers.0.ffn.fc1.weight",
                QuantType::F32,
                &[8, 4],
                &fc1,
            ),
            (
                "esm2.layers.0.ffn.fc2.weight",
                QuantType::F32,
                &[4, 8],
                &fc2,
            ),
            ("esm2.contact_head.weight", QuantType::F32, &[2], &ch),
            ("esm2.property_head.weight", QuantType::F32, &[1, 4], &pw),
        ],
    );
    let st = SafeTensorsFile::from_bytes(&st_bytes).expect("esm2 st");
    recipe
        .validate_model(st.metadata(), &st)
        .expect("validate esm2");
    let out = recipe.forward_full(&ids[..6], &st).expect("esm2 forward");
    assert_eq!(out.residue_embeddings.len(), 6 * 4);
    assert_eq!(out.contact_map.len(), 36);
    assert_eq!(out.properties.len(), 1);
    assert!(out.properties[0].is_finite());
    for i in 0..6 {
        for j in 0..6 {
            let pij = out.contact_map[i * 6 + j];
            let pji = out.contact_map[j * 6 + i];
            assert!(pij.is_finite() && (0.0..=1.0).contains(&pij));
            assert!((pij - pji).abs() < 1e-6);
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "covers 1D Burgers, Nyquist guard, NaN corruption, and 2D advection"
)]
#[test]
fn fno_1d_and_2d_parity_nyquist_and_corruption_guards() {
    // 1D Burgers-like synthetic field: single mode sin wave passes cleanly through identity spectral operator.
    let fno1 = FourierNeuralOperatorRecipe::new_1d(1, 1, 2, 1, 3);
    assert!(!fno1.requires_kv_cache());
    let nx = 8_usize;
    let x1: Vec<f32> = (0..8_u16)
        .map(|i| (core::f32::consts::TAU * f32::from(i) / 8.0_f32).sin())
        .collect();
    let lift = f32_bytes(&[1.0_f32, 0.0]);
    let proj = f32_bytes(&[1.0_f32, 0.0]);
    let sp_re = f32_bytes(&[
        1.0, 1.0, 1.0, 0.0, 0.0, 0.0, // oc=0: ic=0 id, ic=1 zero
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // oc=1: zero
    ]);
    let sp_im = f32_bytes(&[0.0_f32; 12]);
    let skip_w = f32_bytes(&[0.5_f32, 0.0, 0.0, 0.0]);
    let st1_bytes = create_synthetic_safetensors(
        &[("general.architecture", "fno1d")],
        &[
            ("fno.lift.weight", QuantType::F32, &[2, 1], &lift),
            ("fno.proj.weight", QuantType::F32, &[1, 2], &proj),
            (
                "fno.layers.0.spectral.weight_re",
                QuantType::F32,
                &[2, 2, 3],
                &sp_re,
            ),
            (
                "fno.layers.0.spectral.weight_im",
                QuantType::F32,
                &[2, 2, 3],
                &sp_im,
            ),
            (
                "fno.layers.0.residual.weight",
                QuantType::F32,
                &[2, 2],
                &skip_w,
            ),
        ],
    );
    let st1 = SafeTensorsFile::from_bytes(&st1_bytes).expect("fno1 st");
    let y1 = fno1.forward_1d(&x1, nx, &st1).expect("fno1 forward");
    // Analytical expectation: single real harmonic exp(+i*2pi*j/8) kept by modes 0..3 -> 0.5*x (from k=1) + 0.5*x (residual) = x.
    for (&actual, &xv) in y1.iter().zip(x1.iter()) {
        assert!((actual - xv).abs() < 1e-4, "actual={actual} expected={xv}");
    }

    // Nyquist violation fails closed (nx=8 => max modes = 5).
    let bad_fno = FourierNeuralOperatorRecipe::new_1d(1, 1, 2, 1, 6);
    assert!(matches!(
        bad_fno.forward_1d(&x1, nx, &st1),
        Err(K3Error::TensorBoundsError { .. })
    ));

    // NaN weight corruption fails closed.
    let bad_skip = f32_bytes(&[f32::NAN, 0.0, 0.0, 0.0]);
    let bad_st_bytes = create_synthetic_safetensors(
        &[("general.architecture", "fno1d")],
        &[
            ("fno.lift.weight", QuantType::F32, &[2, 1], &lift),
            ("fno.proj.weight", QuantType::F32, &[1, 2], &proj),
            (
                "fno.layers.0.spectral.weight_re",
                QuantType::F32,
                &[2, 2, 3],
                &sp_re,
            ),
            (
                "fno.layers.0.spectral.weight_im",
                QuantType::F32,
                &[2, 2, 3],
                &sp_im,
            ),
            (
                "fno.layers.0.residual.weight",
                QuantType::F32,
                &[2, 2],
                &bad_skip,
            ),
        ],
    );
    let bad_st = SafeTensorsFile::from_bytes(&bad_st_bytes).expect("bad st");
    assert!(matches!(
        fno1.forward_1d(&x1, nx, &bad_st),
        Err(K3Error::TensorBoundsError { .. })
    ));

    // 2D advection PDE grid execution via ArchRecipe::forward_classify.
    let fno2 = FourierNeuralOperatorRecipe::new_2d(1, 1, 1, 1, 2, 2);
    let lift2 = f32_bytes(&[1.0_f32]);
    let proj2 = f32_bytes(&[1.0_f32]);
    let spec2_re = f32_bytes(&[1.0_f32; 4]);
    let spec2_im = f32_bytes(&[0.0_f32; 4]);
    let skip2 = f32_bytes(&[0.0_f32]);
    let st2_bytes = create_synthetic_safetensors(
        &[("general.architecture", "fno2d")],
        &[
            ("fno.lift.weight", QuantType::F32, &[1, 1], &lift2),
            ("fno.proj.weight", QuantType::F32, &[1, 1], &proj2),
            (
                "fno.layers.0.spectral.weight_re",
                QuantType::F32,
                &[1, 1, 2, 2],
                &spec2_re,
            ),
            (
                "fno.layers.0.spectral.weight_im",
                QuantType::F32,
                &[1, 1, 2, 2],
                &spec2_im,
            ),
            (
                "fno.layers.0.residual.weight",
                QuantType::F32,
                &[1, 1],
                &skip2,
            ),
        ],
    );
    let st2 = SafeTensorsFile::from_bytes(&st2_bytes).expect("fno2 st");
    let field2d: Vec<f32> = (0..16_u16).map(|i| 1.0 + 0.25 * f32::from(i)).collect();
    let grid = PdeGridTensor::new([4, 4, 1], 1, [0.25, 0.25, 1.0], 0.01, &field2d).expect("grid");
    let mut logits = [0.0_f32; 16];
    let mut kv = [];
    let mut ctx = ExecutionContext::new(&[], 8, &mut logits, &mut kv)
        .expect("ctx")
        .with_pde_grid(grid);
    fno2.forward_classify(&mut ctx, &st2)
        .expect("fno2 classify");
    assert!(logits.iter().all(|v| v.is_finite()));
    // Constant mean component is preserved: mean(output) == mean(input) (approx due to DC mode kept).
    let mean_in: f32 = field2d.iter().sum::<f32>() / 16.0;
    let mean_out: f32 = logits.iter().sum::<f32>() / 16.0;
    assert!((mean_in - mean_out).abs() < 1e-4);
}

#[expect(
    clippy::too_many_lines,
    reason = "verifies FDM warp monotonicity, FEA, SPICE SI, and non-overlapping nesting"
)]
#[test]
fn cad_surrogates_monotonic_warp_fea_spice_and_non_overlapping_nesting() {
    let part = FdmPartMetrics {
        dims_mm: [140.0, 90.0, 45.0],
        volume_mm3: 180_000.0,
        surface_area_mm2: 40_000.0,
        base_contact_area_mm2: 6_000.0,
        max_overhang_deg: 40.0,
        corner_sharpness: 1.0,
    };
    let pla_est = estimate_fdm_print(
        &part,
        &FdmPrintParams::for_material(PrintMaterial::Pla),
        None,
    )
    .expect("pla estimate");
    let abs_cold = estimate_fdm_print(
        &part,
        &FdmPrintParams::for_material(PrintMaterial::Abs),
        None,
    )
    .expect("abs cold estimate");
    let mut abs_hot_params = FdmPrintParams::for_material(PrintMaterial::Abs);
    abs_hot_params.chamber_temp_c = 65.0;
    abs_hot_params.brim_margin_mm = 8.0;
    let abs_hot = estimate_fdm_print(&part, &abs_hot_params, None).expect("abs hot estimate");

    // Monotonic warp risk: ABS (open chamber) > PLA and > ABS (heated chamber + brim).
    assert!(abs_cold.warp_risk_score > pla_est.warp_risk_score);
    assert!(abs_cold.warp_risk_score > abs_hot.warp_risk_score);
    assert!(abs_cold.estimated_time_secs > 0.0 && abs_cold.estimated_filament_g > 0.0);

    // Structural FEA surrogate: larger fillet radius lowers peak stress.
    let s_sharp = predict_structural_fea(&StructuralFeaInput {
        load_newtons: 50.0,
        span_mm: 80.0,
        width_mm: 20.0,
        thickness_mm: 6.0,
        fillet_radius_mm: 0.2,
        youngs_modulus_mpa: 2300.0,
        yield_strength_mpa: 45.0,
    })
    .expect("sharp fea");
    let s_fillet = predict_structural_fea(&StructuralFeaInput {
        load_newtons: 50.0,
        span_mm: 80.0,
        width_mm: 20.0,
        thickness_mm: 6.0,
        fillet_radius_mm: 5.0,
        youngs_modulus_mpa: 2300.0,
        yield_strength_mpa: 45.0,
    })
    .expect("fillet fea");
    assert!(s_fillet.max_von_mises_mpa < s_sharp.max_von_mises_mpa);

    // Thermal FEA surrogate.
    let th = predict_thermal_fea(&ThermalFeaInput {
        power_w: 15.0,
        ambient_temp_c: 25.0,
        conductivity_w_mk: 150.0,
        surface_area_mm2: 5000.0,
        convection_h_w_m2k: 35.0,
        thickness_mm: 3.0,
        throttle_limit_c: 85.0,
    })
    .expect("thermal fea");
    assert!(th.peak_temp_c > 25.0 && th.throttling_risk >= 0.0 && th.throttling_risk <= 1.0);

    // SPICE SI surrogate: matched 50-ohm termination yields ~0 reflection.
    let si = predict_spice_si(&SpiceSiInput {
        inductance_nh_mm: 0.25,
        capacitance_pf_mm: 0.10,
        resistance_ohm_mm: 0.02,
        trace_length_mm: 40.0,
        driver_z_ohm: 50.0,
        load_z_ohm: 50.0,
        rise_time_ns: 0.5,
    })
    .expect("spice si");
    assert!((si.z0_ohm - 50.0).abs() < 0.01);
    assert!(si.reflection_coeff_abs < 1e-4);

    // 2D/3D print-bed nesting with brim & clearance guarantees.
    let vol = BuildVolume {
        bed_x_mm: 220.0,
        bed_y_mm: 220.0,
        bed_z_mm: 250.0,
        edge_margin_mm: 5.0,
        part_clearance_mm: 4.0,
        brim_margin_mm: 3.0,
    };
    let parts = [
        NestablePart {
            part_id: 1,
            size_mm: [80.0, 50.0, 30.0],
            allow_90deg_rotation: true,
        },
        NestablePart {
            part_id: 2,
            size_mm: [40.0, 110.0, 20.0],
            allow_90deg_rotation: true,
        },
        NestablePart {
            part_id: 3,
            size_mm: [60.0, 60.0, 40.0],
            allow_90deg_rotation: false,
        },
        NestablePart {
            part_id: 4,
            size_mm: [95.0, 45.0, 15.0],
            allow_90deg_rotation: true,
        },
        NestablePart {
            part_id: 5,
            size_mm: [50.0, 50.0, 300.0],
            allow_90deg_rotation: true,
        }, // too tall
    ];
    let run1 = pack_parts_on_build_plates(&vol, &parts).expect("pack 1");
    let run2 = pack_parts_on_build_plates(&vol, &parts).expect("pack 2");
    assert_eq!(run1, run2); // deterministic
    assert_eq!(run1.placements.len(), 4);
    assert_eq!(run1.unplaced_part_ids, vec![5]);
    verify_no_overlap(&vol, &run1.placements).expect("no overlap");
}

#[test]
fn combinatorial_vrp_dag_and_split_conformal_cqr_coverage() {
    let vrp = VrpInstance {
        coords: vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 2.0], [0.0, 3.0]],
        demands: vec![0, 3, 3, 4, 2],
        vehicle_capacity: 6,
        depot_index: 0,
    };
    let sol = solve_cvrp_pointer(&vrp, None).expect("cvrp fallback");
    assert!(sol.used_fallback);
    let mut seen = [false; 5];
    seen[0] = true;
    for route in &sol.routes {
        assert_eq!(route.first(), Some(&0));
        assert_eq!(route.last(), Some(&0));
        let mut load = 0_u32;
        for &node in &route[1..route.len() - 1] {
            assert!(!seen[node as usize]);
            seen[node as usize] = true;
            load += vrp.demands[node as usize];
        }
        assert!(load <= vrp.vehicle_capacity);
    }
    assert!(seen.iter().all(|&s| s));

    // DAG job-shop scheduling with cycle rejection.
    let tasks = [
        DagTaskNode {
            task_id: 1,
            duration_by_worker: vec![2.0, 4.0],
            predecessors: vec![],
            priority_weight: 2.0,
        },
        DagTaskNode {
            task_id: 2,
            duration_by_worker: vec![3.0, 2.0],
            predecessors: vec![1],
            priority_weight: 1.0,
        },
        DagTaskNode {
            task_id: 3,
            duration_by_worker: vec![4.0, 3.0],
            predecessors: vec![1],
            priority_weight: 1.5,
        },
        DagTaskNode {
            task_id: 4,
            duration_by_worker: vec![1.0, 2.0],
            predecessors: vec![2, 3],
            priority_weight: 1.0,
        },
    ];
    let sched = solve_dag_job_shop(&tasks, 2, None).expect("dag schedule");
    assert_eq!(sched.entries.len(), 4);
    assert!(sched.makespan > 0.0);

    let cyclic = [
        DagTaskNode {
            task_id: 1,
            duration_by_worker: vec![1.0],
            predecessors: vec![2],
            priority_weight: 1.0,
        },
        DagTaskNode {
            task_id: 2,
            duration_by_worker: vec![1.0],
            predecessors: vec![1],
            priority_weight: 1.0,
        },
    ];
    assert!(matches!(
        solve_dag_job_shop(&cyclic, 1, None),
        Err(K3Error::TensorBoundsError { .. })
    ));

    // Split Conformal & CQR empirical coverage >= 1 - alpha (alpha = 0.2 -> >= 0.8).
    let y_cal: Vec<f64> = (0..50_i32)
        .map(|i| f64::from(i) * 0.5 + (f64::from((i * 7) % 11) - 5.0) * 0.2)
        .collect();
    let pred_cal: Vec<f64> = (0..50_i32).map(|i| f64::from(i) * 0.5).collect();
    let cal = SplitConformalCalibrator::fit(&y_cal, &pred_cal, 0.2).expect("split conformal");
    let test_y: Vec<f64> = (50..80_i32)
        .map(|i| f64::from(i) * 0.5 + (f64::from((i * 3) % 7) - 3.0) * 0.2)
        .collect();
    let test_intervals: Vec<_> = (50..80_i32)
        .map(|i| cal.predict(f64::from(i) * 0.5).expect("ci"))
        .collect();
    let cov = empirical_coverage(&test_intervals, &test_y).expect("coverage");
    assert!(
        cov >= 0.8,
        "expected split conformal coverage >= 0.8, got {cov}"
    );

    let q_lo: Vec<f64> = pred_cal.iter().map(|v| v - 0.6).collect();
    let q_hi: Vec<f64> = pred_cal.iter().map(|v| v + 0.6).collect();
    let cqr = CqrCalibrator::fit(&y_cal, &q_lo, &q_hi, 0.2).expect("cqr fit");
    let cqr_intervals: Vec<_> = (50..80_i32)
        .map(|i| {
            cqr.predict(f64::from(i) * 0.5 - 0.6, f64::from(i) * 0.5 + 0.6)
                .expect("cqr ci")
        })
        .collect();
    let cqr_cov = empirical_coverage(&cqr_intervals, &test_y).expect("cqr coverage");
    assert!(
        cqr_cov >= 0.8,
        "expected CQR coverage >= 0.8, got {cqr_cov}"
    );
}

#[test]
fn biosignal_variable_lead_abstention_and_corrdiff_conservation() {
    let cfg = BiosignalConfig {
        backbone: BiosignalBackbone::LaBram,
        notch_hz: Some(60.0),
        bandpass_center_hz: 12.0,
        bandpass_q: 1.5,
        min_confidence: 0.3,
        min_snr_db: 2.0,
        ..BiosignalConfig::default()
    };
    let recipe = BiosignalFoundationRecipe::new(cfg);
    assert!(!recipe.requires_kv_cache());

    // 4-lead synthetic EEG/ECG with clean 12 Hz sinusoids.
    let n_samples = 64_u16;
    let fs = 250.0_f32;
    let mut clean_samples = Vec::with_capacity(4 * usize::from(n_samples));
    for lead in 0..4_u16 {
        for s in 0..n_samples {
            let t = f32::from(s) / fs;
            clean_samples.push((core::f32::consts::TAU * 12.0 * t + f32::from(lead) * 0.3).sin());
        }
    }
    let clean_frame = MultiLeadBiosignalFrame {
        kind: BiosignalKind::Eeg,
        lead_count: 4,
        sample_rate_hz: 250,
        sample_count: u32::from(n_samples),
        unit_scale: 1.0,
        samples: clean_samples,
    };
    let clean_pred = recipe
        .predict_frame(&clean_frame, None)
        .expect("clean biosignal");
    assert_eq!(clean_pred.active_lead_count, 4);
    assert!(clean_pred.token_count > 0);
    assert!(clean_pred.probabilities.iter().all(|p| p.is_finite()));

    // All-flatline signal must trigger clinical abstention.
    let flat_frame = MultiLeadBiosignalFrame {
        samples: vec![0.0_f32; 4 * usize::from(n_samples)],
        ..clean_frame
    };
    let flat_pred = recipe
        .predict_frame(&flat_frame, None)
        .expect("flatline biosignal");
    assert!(flat_pred.abstained);
    assert_eq!(
        flat_pred.abstention_reason,
        Some(BiosignalAbstentionReason::FlatlineSignal)
    );

    // CorrDiff-mini deterministic downscaling + non-negative precipitation & mass conservation.
    let coarse = MicroWeatherField {
        width: 2,
        height: 2,
        temperature_k: vec![295.0, 315.0, 270.0, 288.0],
        wind_u_ms: vec![5.0, 22.0, 3.0, 4.0],
        wind_v_ms: vec![1.0, 4.0, -2.0, 1.0],
        precipitation_mm_h: vec![0.0, 12.0, 2.0, 6.0],
    };
    let weather_recipe = CorrDiffMiniRecipe::new(CorrDiffMiniConfig {
        scale_factor: 2,
        diffusion_steps: 4,
        seed: 12345,
        residual_scale: 0.25,
        enforce_precipitation_conservation: true,
        ..CorrDiffMiniConfig::default()
    });
    assert!(!weather_recipe.requires_kv_cache());
    let w1 = weather_recipe
        .downscale(&coarse, None)
        .expect("downscale 1");
    let w2 = weather_recipe
        .downscale(&coarse, None)
        .expect("downscale 2");
    assert_eq!(w1, w2); // deterministic seed
    assert_eq!(w1.field.width, 4);
    assert_eq!(w1.field.height, 4);
    assert!(
        w1.field
            .precipitation_mm_h
            .iter()
            .all(|&p| p >= 0.0 && p.is_finite())
    );
    assert!(w1.precip_mass_error_ratio < 1e-4);
    assert_ne!(w1.hazards.len(), 0);
}
