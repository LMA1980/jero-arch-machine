//! Attention/pointer neural combinatorial solvers (Capacitated `VRP` & heterogeneous DAG
//! job-shop scheduling with deterministic classical fallbacks) and distribution-free Split
//! Conformal / Conformalized Quantile Regression (`CQR`) interval calibrators.
//!
//! Covers M12 issues `#35`, `#36`, and `#38`.

use std::collections::{BTreeMap, VecDeque};

use jero_core::{
    CombinatorialProblemKind, CombinatorialProblemSpec, ConformalPredictionInterval, K3Error,
    ModelWeights,
};

use crate::common::{bounds_err, dequantize_all_finite, dot_slice, softmax_inplace};

/// Capacitated Vehicle Routing Problem (`CVRP`) instance.
#[derive(Debug, Clone, PartialEq)]
pub struct VrpInstance {
    /// 2D node coordinates `[x, y]` (length `n`).
    pub coords: Vec<[f32; 2]>,
    /// Integer customer demands (depot demand must be `0`).
    pub demands: Vec<u32>,
    /// Per-vehicle maximum capacity (`> 0`).
    pub vehicle_capacity: u32,
    /// Depot node index (`< coords.len()`).
    pub depot_index: u32,
}

impl VrpInstance {
    /// Validates geometry, depot demand, finiteness, and capacity feasibility.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on invalid instance configuration.
    pub fn validate(&self) -> Result<(), K3Error> {
        let n = self.coords.len();
        if n < 2 || self.demands.len() != n || self.vehicle_capacity == 0 {
            return Err(bounds_err(
                "vrp_instance",
                n.max(2),
                self.demands.len(),
                "VRP requires >= 2 nodes, matching demands, and capacity > 0".to_owned(),
            ));
        }
        if (self.depot_index as usize) >= n {
            return Err(bounds_err(
                "vrp_depot",
                n,
                self.depot_index as usize,
                "depot_index out of bounds".to_owned(),
            ));
        }
        for (i, c) in self.coords.iter().enumerate() {
            if !c[0].is_finite() || !c[1].is_finite() {
                return Err(bounds_err(
                    "vrp_coords",
                    i,
                    0,
                    "VRP coordinates must be finite".to_owned(),
                ));
            }
        }
        for (i, &d) in self.demands.iter().enumerate() {
            if i != self.depot_index as usize && d > self.vehicle_capacity {
                return Err(bounds_err(
                    "vrp_demand",
                    self.vehicle_capacity as usize,
                    d as usize,
                    format!(
                        "node {i} demand {d} exceeds vehicle_capacity {}",
                        self.vehicle_capacity
                    ),
                ));
            }
        }
        let spec = CombinatorialProblemSpec {
            kind: CombinatorialProblemKind::Vrp,
            node_count: u32::try_from(n).unwrap_or(u32::MAX),
            edge_count: u32::try_from(n.saturating_mul(n.saturating_sub(1))).unwrap_or(u32::MAX),
            capacity_limit: Some(u64::from(self.vehicle_capacity)),
            objective_weights: vec![1.0],
            time_budget_ms: 1000,
        };
        spec.validate()?;
        Ok(())
    }
}

/// Solution emitted by [`solve_cvrp_pointer`].
#[derive(Debug, Clone, PartialEq)]
pub struct VrpSolution {
    /// Vehicle routes, each starting and ending at `depot_index`.
    pub routes: Vec<Vec<u32>>,
    /// Total Euclidean tour length across all routes.
    pub total_distance: f64,
    /// `true` when solved by deterministic nearest-neighbor fallback.
    pub used_fallback: bool,
}

/// Solves a capacitated VRP instance using an attention/pointer decoder when
/// `"combinatorial.vrp.pointer.weight"` is supplied (falling back to deterministic nearest-neighbor
/// if weights are absent or report low confidence).
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] if the instance or pointer weights are invalid.
pub fn solve_cvrp_pointer(
    instance: &VrpInstance,
    weights: Option<&dyn ModelWeights>,
) -> Result<VrpSolution, K3Error> {
    instance.validate()?;
    let n = instance.coords.len();
    let depot = instance.depot_index as usize;
    let pointer_w = match weights {
        Some(w) if w.contains_tensor("combinatorial.vrp.pointer.weight") => {
            Some(dequantize_all_finite(
                &w.tensor("combinatorial.vrp.pointer.weight")?,
                "combinatorial.vrp.pointer.weight",
            )?)
        }
        _ => None,
    };
    if let Some(ref pw) = pointer_w
        && pw.len() != 3
    {
        return Err(bounds_err(
            "combinatorial.vrp.pointer.weight",
            3,
            pw.len(),
            "expected 3-element VRP pointer score weight [dist, demand_ratio, remaining_cap]"
                .to_owned(),
        ));
    }

    let mut visited = vec![false; n];
    visited[depot] = true;
    let mut remaining_customers = n - 1;
    let mut routes = Vec::new();
    let mut total_distance = 0.0_f64;
    let mut used_fallback = pointer_w.is_none();

    while remaining_customers > 0 {
        let mut route = vec![instance.depot_index];
        let mut cur = depot;
        let mut cap_left = instance.vehicle_capacity;
        loop {
            let candidates: Vec<usize> = (0..n)
                .filter(|&j| !visited[j] && instance.demands[j] <= cap_left)
                .collect();
            if candidates.is_empty() {
                break;
            }
            let next = if let Some(ref pw) = pointer_w {
                let mut scores = Vec::with_capacity(candidates.len());
                for &j in &candidates {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "coordinate distance fits in f32 feature vector"
                    )]
                    let dist = euclid(instance.coords[cur], instance.coords[j]) as f32;
                    #[expect(clippy::cast_precision_loss, reason = "demands/capacity fit in f32")]
                    let feat = [
                        -dist,
                        (instance.demands[j] as f32) / (instance.vehicle_capacity as f32),
                        (cap_left.saturating_sub(instance.demands[j]) as f32)
                            / (instance.vehicle_capacity as f32),
                    ];
                    scores.push(dot_slice(pw, &feat));
                }
                softmax_inplace(&mut scores)?;
                let (best_pos, &best_prob) = scores
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap_or((0, &0.0));
                #[expect(clippy::cast_precision_loss, reason = "candidate count fits in f32")]
                let thresh = 1.0 / ((candidates.len() as f32) * 2.0).max(2.0);
                if best_prob < thresh {
                    used_fallback = true;
                    pick_nearest(instance, cur, &candidates)
                } else {
                    candidates[best_pos]
                }
            } else {
                pick_nearest(instance, cur, &candidates)
            };
            total_distance += euclid(instance.coords[cur], instance.coords[next]);
            visited[next] = true;
            cap_left -= instance.demands[next];
            remaining_customers -= 1;
            cur = next;
            route.push(u32::try_from(next).unwrap_or(u32::MAX));
        }
        total_distance += euclid(instance.coords[cur], instance.coords[depot]);
        route.push(instance.depot_index);
        routes.push(route);
    }

    Ok(VrpSolution {
        routes,
        total_distance,
        used_fallback,
    })
}

fn pick_nearest(instance: &VrpInstance, cur: usize, candidates: &[usize]) -> usize {
    *candidates
        .iter()
        .min_by(|&&a, &&b| {
            euclid(instance.coords[cur], instance.coords[a])
                .total_cmp(&euclid(instance.coords[cur], instance.coords[b]))
                .then_with(|| a.cmp(&b))
        })
        .unwrap_or(&candidates[0])
}

fn euclid(a: [f32; 2], b: [f32; 2]) -> f64 {
    let dx = f64::from(a[0]) - f64::from(b[0]);
    let dy = f64::from(a[1]) - f64::from(b[1]);
    (dx * dx + dy * dy).sqrt()
}

/// Task node in a heterogeneous precedence-constrained DAG job-shop problem.
#[derive(Debug, Clone, PartialEq)]
pub struct DagTaskNode {
    /// Unique task identifier.
    pub task_id: u32,
    /// Execution duration on each worker `[worker_0, ..., worker_{W-1}]` (all finite and `> 0`).
    pub duration_by_worker: Vec<f32>,
    /// Predecessor `task_id` values that must finish before this task starts.
    pub predecessors: Vec<u32>,
    /// Non-negative scheduling priority weight.
    pub priority_weight: f32,
}

/// Scheduled assignment of one DAG task onto a worker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DagScheduleEntry {
    /// Task identifier.
    pub task_id: u32,
    /// Assigned worker index (`0..num_workers`).
    pub worker_id: u32,
    /// Start timestamp (`>= 0`).
    pub start_time: f32,
    /// Completion timestamp (`start_time + duration`).
    pub end_time: f32,
}

/// Output from [`solve_dag_job_shop`].
#[derive(Debug, Clone, PartialEq)]
pub struct DagScheduleResult {
    /// Topologically ordered task assignments.
    pub entries: Vec<DagScheduleEntry>,
    /// Total schedule makespan (`max end_time`).
    pub makespan: f32,
    /// `true` when classical HEFT fallback was used.
    pub used_fallback: bool,
}

/// Schedules a heterogeneous precedence-constrained DAG onto `num_workers` machines using pointer
/// attention scoring (or deterministic HEFT fallback) after validating acyclicity via Kahn's
/// algorithm.
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] if the DAG is empty, contains cycles, references unknown
/// predecessors, has duplicate task IDs, or has invalid durations/weights.
#[expect(
    clippy::too_many_lines,
    reason = "validates DAG acyclicity, executes pointer/HEFT scheduling, and post-verifies precedence"
)]
pub fn solve_dag_job_shop(
    tasks: &[DagTaskNode],
    num_workers: u32,
    weights: Option<&dyn ModelWeights>,
) -> Result<DagScheduleResult, K3Error> {
    if tasks.is_empty() || num_workers == 0 {
        return Err(bounds_err(
            "dag_job_shop",
            1,
            0,
            "DAG tasks and num_workers must be non-empty / > 0".to_owned(),
        ));
    }
    let w_count = num_workers as usize;
    let mut id_to_idx = BTreeMap::new();
    for (idx, t) in tasks.iter().enumerate() {
        if id_to_idx.insert(t.task_id, idx).is_some() {
            return Err(bounds_err(
                "dag_task_id",
                idx,
                t.task_id as usize,
                format!("duplicate DAG task_id {}", t.task_id),
            ));
        }
        if t.duration_by_worker.len() != w_count
            || !t
                .duration_by_worker
                .iter()
                .all(|&d| d.is_finite() && d > 0.0)
            || !(t.priority_weight.is_finite() && t.priority_weight >= 0.0)
        {
            return Err(bounds_err(
                "dag_task",
                w_count,
                t.duration_by_worker.len(),
                format!("task {} has invalid duration or priority", t.task_id),
            ));
        }
    }

    let n = tasks.len();
    let mut in_deg = vec![0_usize; n];
    let mut adj = vec![Vec::<usize>::new(); n];
    let mut pred_indices = vec![Vec::<usize>::new(); n];
    for (idx, t) in tasks.iter().enumerate() {
        for &pid in &t.predecessors {
            let Some(&p_idx) = id_to_idx.get(&pid) else {
                return Err(bounds_err(
                    "dag_predecessor",
                    idx,
                    pid as usize,
                    format!("task {} references missing predecessor {pid}", t.task_id),
                ));
            };
            adj[p_idx].push(idx);
            pred_indices[idx].push(p_idx);
            in_deg[idx] += 1;
        }
    }

    // Kahn's topological cycle validation.
    let mut queue: VecDeque<usize> = in_deg
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (d == 0).then_some(i))
        .collect();
    let mut topo_count = 0_usize;
    let mut kahn_deg = in_deg.clone();
    while let Some(u) = queue.pop_front() {
        topo_count += 1;
        for &v in &adj[u] {
            kahn_deg[v] -= 1;
            if kahn_deg[v] == 0 {
                queue.push_back(v);
            }
        }
    }
    if topo_count != n {
        return Err(bounds_err(
            "dag_cycle",
            n,
            topo_count,
            "DAG contains a precedence cycle".to_owned(),
        ));
    }

    let pointer_w = match weights {
        Some(w) if w.contains_tensor("combinatorial.dag.pointer.weight") => {
            Some(dequantize_all_finite(
                &w.tensor("combinatorial.dag.pointer.weight")?,
                "combinatorial.dag.pointer.weight",
            )?)
        }
        _ => None,
    };
    if let Some(ref pw) = pointer_w
        && pw.len() != 3
    {
        return Err(bounds_err(
            "combinatorial.dag.pointer.weight",
            3,
            pw.len(),
            "expected 3-element DAG pointer weight [priority, -est_finish, -duration]".to_owned(),
        ));
    }
    let used_fallback = pointer_w.is_none();

    let mut ready: Vec<usize> = in_deg
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| (d == 0).then_some(i))
        .collect();
    let mut worker_free = vec![0.0_f32; w_count];
    let mut task_end = vec![0.0_f32; n];
    let mut entries = Vec::with_capacity(n);

    while !ready.is_empty() {
        ready.sort_by_key(|&i| tasks[i].task_id);
        let chosen_pos = if let Some(ref pw) = pointer_w {
            let mut scores = Vec::with_capacity(ready.len());
            for &t_idx in &ready {
                let earliest_pred = pred_indices[t_idx]
                    .iter()
                    .map(|&p| task_end[p])
                    .fold(0.0_f32, f32::max);
                let (best_finish, best_dur) = (0..w_count)
                    .map(|w| {
                        let start = earliest_pred.max(worker_free[w]);
                        let dur = tasks[t_idx].duration_by_worker[w];
                        (start + dur, dur)
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .unwrap_or((0.0, 0.0));
                scores.push(dot_slice(
                    pw,
                    &[tasks[t_idx].priority_weight, -best_finish, -best_dur],
                ));
            }
            softmax_inplace(&mut scores)?;
            scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i)
        } else {
            // Classical HEFT-like selection: highest priority, tie-break by lowest min finish time.
            ready
                .iter()
                .enumerate()
                .max_by(|&(_, &a), &(_, &b)| {
                    tasks[a]
                        .priority_weight
                        .total_cmp(&tasks[b].priority_weight)
                        .then_with(|| {
                            let avg_a: f32 = tasks[a].duration_by_worker.iter().sum::<f32>();
                            let avg_b: f32 = tasks[b].duration_by_worker.iter().sum::<f32>();
                            avg_a.total_cmp(&avg_b)
                        })
                })
                .map_or(0, |(i, _)| i)
        };

        let t_idx = ready.remove(chosen_pos);
        let earliest_pred = pred_indices[t_idx]
            .iter()
            .map(|&p| task_end[p])
            .fold(0.0_f32, f32::max);
        let (best_w, best_start, best_end) = (0..w_count)
            .map(|w| {
                let start = earliest_pred.max(worker_free[w]);
                let end = start + tasks[t_idx].duration_by_worker[w];
                (w, start, end)
            })
            .min_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)))
            .unwrap_or((0, earliest_pred, earliest_pred));

        worker_free[best_w] = best_end;
        task_end[t_idx] = best_end;
        entries.push(DagScheduleEntry {
            task_id: tasks[t_idx].task_id,
            worker_id: u32::try_from(best_w).unwrap_or(u32::MAX),
            start_time: best_start,
            end_time: best_end,
        });
        for &v in &adj[t_idx] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                ready.push(v);
            }
        }
    }

    // Strict post-validation of precedence feasibility.
    let end_by_id: BTreeMap<u32, f32> = entries.iter().map(|e| (e.task_id, e.end_time)).collect();
    for entry in &entries {
        let idx = id_to_idx[&entry.task_id];
        for &pid in &tasks[idx].predecessors {
            let p_end = end_by_id[&pid];
            if entry.start_time + 1e-5 < p_end {
                return Err(bounds_err(
                    "dag_precedence_violation",
                    entry.task_id as usize,
                    pid as usize,
                    "schedule violated precedence constraint".to_owned(),
                ));
            }
        }
    }
    let makespan = entries.iter().map(|e| e.end_time).fold(0.0_f32, f32::max);
    Ok(DagScheduleResult {
        entries,
        makespan,
        used_fallback,
    })
}

/// Distribution-free Split Conformal Prediction calibrator guaranteeing finite-sample marginal
/// coverage `>= 1 - alpha` under exchangeability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitConformalCalibrator {
    /// Target miscoverage rate strictly in `(0.0, 1.0)`.
    pub alpha: f64,
    /// Calibrated nonconformity quantile `Q`.
    pub quantile: f64,
    /// Number of calibration samples used.
    pub calibration_count: u32,
}

impl SplitConformalCalibrator {
    /// Fits a split-conformal quantile from paired `(y_cal, y_hat_cal)` arrays.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `alpha` is outside `(0, 1)`, arrays are empty or
    /// mismatched, or any value is non-finite.
    pub fn fit(y_cal: &[f64], y_hat_cal: &[f64], alpha: f64) -> Result<Self, K3Error> {
        let n = validate_conformal_alpha_and_len(alpha, y_cal.len(), y_hat_cal.len())?;
        let mut scores = Vec::with_capacity(n);
        for (&y, &yh) in y_cal.iter().zip(y_hat_cal.iter()) {
            if !y.is_finite() || !yh.is_finite() {
                return Err(bounds_err(
                    "split_conformal",
                    n,
                    0,
                    "calibration values must be finite".to_owned(),
                ));
            }
            scores.push((y - yh).abs());
        }
        let quantile = conformal_finite_sample_quantile(&mut scores, alpha)?;
        Ok(Self {
            alpha,
            quantile,
            calibration_count: u32::try_from(n).unwrap_or(u32::MAX),
        })
    }

    /// Wraps `point_estimate` into a validated [`ConformalPredictionInterval`].
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `point_estimate` is non-finite or invariant fails.
    pub fn predict(&self, point_estimate: f64) -> Result<ConformalPredictionInterval, K3Error> {
        let ci = ConformalPredictionInterval {
            alpha: self.alpha,
            lower: point_estimate - self.quantile,
            point_estimate,
            upper: point_estimate + self.quantile,
            calibration_sample_count: self.calibration_count,
            nonconformity_quantile: self.quantile,
        };
        ci.validate()?;
        Ok(ci)
    }
}

/// Conformalized Quantile Regression (`CQR`) calibrator producing heteroscedastic `(1 - alpha)`
/// intervals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CqrCalibrator {
    /// Target miscoverage rate strictly in `(0.0, 1.0)`.
    pub alpha: f64,
    /// Calibrated CQR adjustment quantile `Q` (may be positive or negative, stored clamped `>= 0`
    /// in `ConformalPredictionInterval::nonconformity_quantile`).
    pub quantile: f64,
    /// Number of calibration samples used.
    pub calibration_count: u32,
}

impl CqrCalibrator {
    /// Fits `CQR` nonconformity scores `E_i = max(q_lo_i - y_i, y_i - q_hi_i)` on held-out calibration data.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if `alpha` is invalid, arrays mismatch/empty, or contain
    /// non-finite values / inverted quantile pairs.
    pub fn fit(
        y_cal: &[f64],
        q_lo_cal: &[f64],
        q_hi_cal: &[f64],
        alpha: f64,
    ) -> Result<Self, K3Error> {
        let n = validate_conformal_alpha_and_len(alpha, y_cal.len(), q_lo_cal.len())?;
        if q_hi_cal.len() != n {
            return Err(bounds_err(
                "cqr_calibrator",
                n,
                q_hi_cal.len(),
                "q_hi_cal length mismatch".to_owned(),
            ));
        }
        let mut scores = Vec::with_capacity(n);
        for i in 0..n {
            let y = y_cal[i];
            let lo = q_lo_cal[i];
            let hi = q_hi_cal[i];
            if !y.is_finite() || !lo.is_finite() || !hi.is_finite() || lo > hi {
                return Err(bounds_err(
                    "cqr_calibrator",
                    i,
                    0,
                    "invalid or non-finite CQR calibration quantile pair".to_owned(),
                ));
            }
            scores.push((lo - y).max(y - hi));
        }
        let quantile = conformal_finite_sample_quantile(&mut scores, alpha)?;
        Ok(Self {
            alpha,
            quantile,
            calibration_count: u32::try_from(n).unwrap_or(u32::MAX),
        })
    }

    /// Produces a calibrated [`ConformalPredictionInterval`] from predicted `(q_lo, q_hi)` bounds.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if bounds are non-finite or inverted.
    pub fn predict(&self, q_lo: f64, q_hi: f64) -> Result<ConformalPredictionInterval, K3Error> {
        if !q_lo.is_finite() || !q_hi.is_finite() || q_lo > q_hi {
            return Err(bounds_err(
                "cqr_predict",
                1,
                0,
                "invalid predicted quantile bounds".to_owned(),
            ));
        }
        let lower = q_lo - self.quantile;
        let upper = q_hi + self.quantile;
        let (eff_lo, eff_hi) = if lower <= upper {
            (lower, upper)
        } else {
            let mid = f64::midpoint(q_lo, q_hi);
            (mid, mid)
        };
        let point = f64::midpoint(eff_lo, eff_hi);
        let ci = ConformalPredictionInterval {
            alpha: self.alpha,
            lower: eff_lo,
            point_estimate: point,
            upper: eff_hi,
            calibration_sample_count: self.calibration_count,
            nonconformity_quantile: self.quantile.max(0.0),
        };
        ci.validate()?;
        Ok(ci)
    }
}

/// Computes empirical coverage fraction `mean(lower <= y_true <= upper)`.
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] if slices are empty or mismatched.
pub fn empirical_coverage(
    intervals: &[ConformalPredictionInterval],
    y_true: &[f64],
) -> Result<f64, K3Error> {
    if intervals.is_empty() || intervals.len() != y_true.len() {
        return Err(bounds_err(
            "empirical_coverage",
            intervals.len().max(1),
            y_true.len(),
            "intervals and y_true must be non-empty and equal length".to_owned(),
        ));
    }
    let covered = intervals
        .iter()
        .zip(y_true.iter())
        .filter(|(ci, y)| **y >= ci.lower && **y <= ci.upper)
        .count();
    #[expect(
        clippy::cast_precision_loss,
        reason = "sample count fits cleanly in f64"
    )]
    Ok((covered as f64) / (intervals.len() as f64))
}

fn validate_conformal_alpha_and_len(
    alpha: f64,
    len_a: usize,
    len_b: usize,
) -> Result<usize, K3Error> {
    if !(alpha.is_finite() && alpha > 0.0 && alpha < 1.0) {
        return Err(bounds_err(
            "conformal_alpha",
            1,
            0,
            format!("alpha ({alpha}) must be strictly inside (0.0, 1.0)"),
        ));
    }
    if len_a == 0 || len_a != len_b {
        return Err(bounds_err(
            "conformal_len",
            len_a.max(1),
            len_b,
            "calibration slices must be non-empty and equal length".to_owned(),
        ));
    }
    Ok(len_a)
}

fn conformal_finite_sample_quantile(scores: &mut [f64], alpha: f64) -> Result<f64, K3Error> {
    scores.sort_by(f64::total_cmp);
    let n = scores.len();
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "finite-sample conformal rank ceil((n+1)*(1-alpha)) is clamped to 1..=n"
    )]
    let rank = (((n + 1) as f64) * (1.0 - alpha)).ceil() as usize;
    let idx = rank.saturating_sub(1).min(n - 1);
    let q = scores[idx];
    if !q.is_finite() {
        return Err(bounds_err(
            "conformal_quantile",
            idx,
            0,
            "non-finite conformal quantile".to_owned(),
        ));
    }
    Ok(q)
}
