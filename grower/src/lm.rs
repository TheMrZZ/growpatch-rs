//! Levenberg-Marquardt trust-region solve of one local problem. The loop follows `TrustRegionMinimizer` and
//! `LevenbergMarquardtStrategy` of Ceres 2.2 with the default options that GrowPatch uses: Jacobi column scaling, the
//! damping diagonal from the squared column norms clamped to [1e-6, 1e32], the radius update of Ceres, monotonic steps,
//! and the Ceres termination tests. The linear solve is a Cholesky factorisation of the damped normal equations.

use crate::chol::Envelope;
use crate::problem::{eval_term, Problem, Row, Window};
use ncp::fast::Ctx;
use ncp::grid::NormalGridVolume;
use ncp::harness::Kernel;
use rayon::prelude::*;

/// Set by the round order: large problems evaluate their terms on several threads.
pub static PAR_EVAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
const PAR_MIN_TERMS: usize = 1500;
/// Rejected steps with no accepted step after which a solve ends (docs/GATES.md, early stop). GR_NO_EARLY_STOP=1 gives the Ceres behaviour.
const EARLY_STOP_REJECTED: usize = 10;
/// Initial trust radius of the local solves in the round order. A start value of 10 was tested: its patches fell outside the
/// gate 2A bounds, so the Ceres default stays. GR_INIT_RADIUS remains as a test switch.
pub const ROUNDS_INITIAL_RADIUS: f64 = INITIAL_RADIUS;
pub static ROUNDS_MODE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn local_initial_radius() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let default = if ROUNDS_MODE.load(std::sync::atomic::Ordering::Relaxed) { ROUNDS_INITIAL_RADIUS } else { INITIAL_RADIUS };
        std::env::var("GR_INIT_RADIUS").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    })
}
fn early_stop_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("GR_NO_EARLY_STOP").map(|v| v != "1").unwrap_or(true))
}
/// TEST ONLY: steps of all solves: accepted, rejected, rejected before the first accepted step of their solve, solves.
pub static STEPS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// TEST ONLY: invalid steps: one-point solve with a failed factorisation or a non-finite step, one-point solve with a model
/// change that is not positive, local solve (the same two), solves that ended on 5 invalid steps in a row.
/// TEST ONLY histograms per solve class (0 one-point, 1 radius 1, 2 radius 3, 3 larger): [class][k] = solves whose first accepted
/// step came after k rejected steps (k capped at 23); END[class][reason] for solves with no accepted step: 0 function tolerance,
/// 1 minimum radius, 2 gradient, 3 iteration limit, 4 invalid steps; LASTREJ[class][k] = solves with no accepted step, k rejected steps.
pub static FIRST: [[std::sync::atomic::AtomicU64; 24]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 24] }; 4];
pub static END: [[std::sync::atomic::AtomicU64; 5]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 5] }; 4];
pub static LASTREJ: [[std::sync::atomic::AtomicU64; 24]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 24] }; 4];
pub static CLASS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
thread_local! {
    /// TEST ONLY: the class of the solve that runs on this thread (set by the caller).
    /// 0 one-point, 1 radius 1, 2 radius 3, 3 larger, 4 outside the solves.
    pub static SOLVE_CLASS: std::cell::Cell<usize> = const { std::cell::Cell::new(4) };
}
pub static INVALID: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
/// TEST ONLY: two arithmetic variants of a comparison with Ceres (GR_B1, GR_B2), read once.
fn variant(k: usize) -> bool {
    static V: std::sync::OnceLock<[bool; 2]> = std::sync::OnceLock::new();
    V.get_or_init(|| [std::env::var("GR_B1").map(|v| v == "1").unwrap_or(false), std::env::var("GR_B2").map(|v| v == "1").unwrap_or(false)])[k]
}

thread_local! {
    /// TEST ONLY: time of the first evaluation of each solve on this thread, in ns.
    pub static FIRST_EVAL_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

pub struct Options {
    pub max_iterations: usize,
    pub function_tolerance: f64,
}

pub const LOCAL: Options = Options { max_iterations: 1000, function_tolerance: 1e-6 };
pub const ONE_POINT: Options = Options { max_iterations: 200, function_tolerance: 1e-3 };

const GRADIENT_TOLERANCE: f64 = 1e-10;
const PARAMETER_TOLERANCE: f64 = 1e-8;
const INITIAL_RADIUS: f64 = 1e4;
const MAX_RADIUS: f64 = 1e16;
const MIN_RADIUS: f64 = 1e-32;
const MIN_RELATIVE_DECREASE: f64 = 1e-3;
const MIN_LM_DIAGONAL: f64 = 1e-6;
const MAX_LM_DIAGONAL: f64 = 1e32;
const MAX_INVALID_STEPS: usize = 5;

/// TEST ONLY: when Some, `solve` appends one line per iteration (the fields of the Ceres IterationSummary).
pub static ITER_LOG: std::sync::Mutex<Option<Vec<String>>> = std::sync::Mutex::new(None);
pub static ITER_LOG_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
macro_rules! log {
    ($($a:tt)*) => {
        if ITER_LOG_ON.load(std::sync::atomic::Ordering::Relaxed) {
            if let Some(v) = ITER_LOG.lock().unwrap().as_mut() {
                v.push($($a)*);
            }
        }
    };
}

pub struct Summary {
    pub final_cost: f64,
    pub iterations: usize,
    pub residual_blocks: usize,
    pub usable: bool,
    /// TEST records: cost and largest gradient entry at the start; of the first step: model cost change, cost change, step length.
    pub start: [f64; 5],
    /// TEST record: number of accepted steps.
    pub accepted: usize,
}

/// Cost (0.5 * sum of rho) at the points of the window, and the rows if `rows` is given.
fn evaluate<K: Kernel<Ctx = Ctx> + Send>(prob: &mut Problem<K>, pts: &[[f64; 3]], ctx: &mut Ctx, vol: &NormalGridVolume, rows: Option<&mut Vec<Row>>) -> f64 {
    // A large problem (the radius-8 solves, the whole-patch solve): the terms are evaluated on several threads, each
    // term by one thread; the rows keep the term order and the cost is summed in that order, so the values are the
    // values of the plain loop.
    if PAR_EVAL.load(std::sync::atomic::Ordering::Relaxed) && prob.terms.len() >= PAR_MIN_TERMS && rayon::current_num_threads() > 1 {
        let want = rows.is_some();
        let chunk = (prob.terms.len() / (4 * rayon::current_num_threads())).max(64);
        let out: Vec<Row> = prob
            .terms
            .par_chunks_mut(chunk)
            .flat_map_iter(|ch| {
                // A chunk can run on a thread that steals it; its allocations belong to the large solve.
                let before = SOLVE_CLASS.with(|c| c.replace(3));
                let mut c = K::ctx();
                c.use_shared_memo();
                let rows = ch.iter_mut().map(|t| eval_term(t, pts, &mut c, vol, want)).collect::<Vec<Row>>();
                SOLVE_CLASS.with(|c| c.set(before));
                rows
            })
            .collect();
        let mut cost = 0.0;
        for r in &out {
            cost += r.rho;
        }
        if let Some(rows) = rows {
            *rows = out;
        }
        return 0.5 * cost;
    }
    let mut cost = 0.0;
    match rows {
        Some(rows) => {
            rows.clear();
            for t in prob.terms.iter_mut() {
                let row = eval_term(t, pts, ctx, vol, true);
                cost += row.rho;
                rows.push(row);
            }
        }
        None => {
            for t in prob.terms.iter_mut() {
                cost += eval_term(t, pts, ctx, vol, false).rho;
            }
        }
    }
    0.5 * cost
}

/// Solves for the vertices `free` (window indices, in the order that fixes the unknown order). Every other vertex
/// of a term is constant. The window points are updated in place.
pub fn solve<K: Kernel<Ctx = Ctx> + Send>(win: &mut Window, prob: &mut Problem<K>, free: &[usize], opt: &Options, ctx: &mut Ctx, vol: &NormalGridVolume) -> Summary {
    let n = 3 * free.len();
    let mut summary = Summary { final_cost: 0.0, iterations: 1, residual_blocks: prob.terms.len(), usable: true, start: [f64::NAN; 5], accepted: 0 };
    // Unknown index of each window cell, or -1 for a constant vertex.
    let mut var = vec![-1i32; win.pts.len()];
    for (k, &c) in free.iter().enumerate() {
        var[c] = k as i32;
    }
    let mut rows: Vec<Row> = Vec::with_capacity(prob.terms.len());
    STEPS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tf = std::time::Instant::now();
    let mut x_cost = evaluate(prob, &win.pts, ctx, vol, Some(&mut rows));
    FIRST_EVAL_NS.with(|c| c.set(c.get() + tf.elapsed().as_nanos() as u64));
    summary.final_cost = x_cost;
    log!(format!("0 {:.17e} initial", x_cost));
    if n == 0 || prob.terms.is_empty() {
        return summary;
    }

    // Envelope of the normal equations: an unknown couples with the lowest unknown of every row it is in.
    let mut first: Vec<usize> = (0..n).collect();
    for row in &rows {
        let mut lo = usize::MAX;
        for i in 0..row.n as usize {
            let v = var[row.p[i] as usize];
            if v >= 0 {
                lo = lo.min(3 * v as usize);
            }
        }
        for i in 0..row.n as usize {
            let v = var[row.p[i] as usize];
            if v >= 0 {
                for k in 0..3 {
                    let u = 3 * v as usize + k;
                    first[u] = first[u].min(lo);
                }
            }
        }
    }

    // Unknown index (3 * vertex) of each point of each row, or -1 for a constant vertex. The rows keep their order and
    // their points over the whole solve.
    let uidx: Vec<[i32; 4]> = rows
        .iter()
        .map(|row| {
            let mut u = [-1i32; 4];
            for i in 0..row.n as usize {
                let v = var[row.p[i] as usize];
                if v >= 0 {
                    u[i] = 3 * v;
                }
            }
            u
        })
        .collect();
    let mut a = Envelope::new(first.clone());
    let mut scale = vec![0.0f64; n];
    let mut gradient = vec![0.0f64; n];
    let mut diagonal = vec![0.0f64; n];
    let mut step = vec![0.0f64; n];
    let mut delta = vec![0.0f64; n];
    let mut cand = win.pts.clone();
    // The one-point solve keeps the Ceres default. For the local solves GR_INIT_RADIUS can set another start (a test switch).
    let mut radius = if opt.max_iterations == ONE_POINT.max_iterations { INITIAL_RADIUS } else { local_initial_radius() };
    let mut decrease_factor = 2.0f64;
    let mut ata = vec![0.0f64; a.a.len()];
    let mut jtr = vec![0.0f64; n];
    let mut reuse_diagonal = false;
    let mut invalid_steps = 0usize;
    let mut first_evaluation = true;
    let mut any_successful = false;
    let mut rejected_first = 0usize;
    let mut end_reason = 3usize;

    // Scales the Jacobian columns (Jacobi scaling) and forms the gradient of the unscaled problem.
    // Returns the max norm of the gradient.
    let mut prepare = |rows: &mut Vec<Row>, scale: &mut Vec<f64>, gradient: &mut Vec<f64>, first_evaluation: &mut bool, var: &Vec<i32>| -> f64 {
        for g in gradient.iter_mut() {
            *g = 0.0;
        }
        for row in rows.iter() {
            for i in 0..row.n as usize {
                let v = var[row.p[i] as usize];
                if v >= 0 {
                    for k in 0..3 {
                        gradient[3 * v as usize + k] += row.j[i][k] * row.r;
                    }
                }
            }
        }
        if *first_evaluation {
            for s in scale.iter_mut() {
                *s = 0.0;
            }
            for row in rows.iter() {
                for i in 0..row.n as usize {
                    let v = var[row.p[i] as usize];
                    if v >= 0 {
                        for k in 0..3 {
                            scale[3 * v as usize + k] += row.j[i][k] * row.j[i][k];
                        }
                    }
                }
            }
            for s in scale.iter_mut() {
                *s = 1.0 / (1.0 + s.sqrt());
            }
            *first_evaluation = false;
        }
        for row in rows.iter_mut() {
            for i in 0..row.n as usize {
                let v = var[row.p[i] as usize];
                if v >= 0 {
                    for k in 0..3 {
                        row.j[i][k] *= scale[3 * v as usize + k];
                    }
                }
            }
        }
        gradient.iter().fold(0.0f64, |m, g| m.max(g.abs()))
    };

    let mut gradient_max = prepare(&mut rows, &mut scale, &mut gradient, &mut first_evaluation, &var);
    summary.start[0] = x_cost;
    summary.start[1] = gradient_max;
    if gradient_max <= GRADIENT_TOLERANCE {
        return summary;
    }
    let x_norm_of = |pts: &[[f64; 3]]| -> f64 { free.iter().map(|&c| pts[c][0] * pts[c][0] + pts[c][1] * pts[c][1] + pts[c][2] * pts[c][2]).sum::<f64>().sqrt() };
    let mut x_norm = x_norm_of(&win.pts);

    loop {
        // FinalizeIterationAndCheckIfMinimizerCanContinue
        if summary.iterations > opt.max_iterations {
            break;
        }
        if gradient_max <= GRADIENT_TOLERANCE {
            end_reason = 2;
            break;
        }
        if radius < MIN_RADIUS {
            end_reason = 1;
            break;
        }
        summary.iterations += 1;

        // LevenbergMarquardtStrategy::ComputeStep on the scaled Jacobian.
        if !reuse_diagonal {
            for d in diagonal.iter_mut() {
                *d = 0.0;
            }
            for row in rows.iter() {
                for i in 0..row.n as usize {
                    let v = var[row.p[i] as usize];
                    if v >= 0 {
                        for k in 0..3 {
                            diagonal[3 * v as usize + k] += row.j[i][k] * row.j[i][k];
                        }
                    }
                }
            }
            for d in diagonal.iter_mut() {
                *d = d.max(MIN_LM_DIAGONAL).min(MAX_LM_DIAGONAL);
            }
        }
        // (JᵀJ + D²) y = Jᵀ r, D² = diagonal / radius; step = -y.
        // After a rejected or an invalid step the rows are the rows of the pass before: the assembled matrix and the
        // right-hand side are kept (the same values), only the damping changes.
        if reuse_diagonal {
            a.a.copy_from_slice(&ata);
            step.copy_from_slice(&jtr);
        } else {
            a.a.fill(0.0);
            for s in step.iter_mut() {
                *s = 0.0;
            }
            // The same products in the same order as the plain loop over (point, coordinate, point, coordinate).
            for (row, u) in rows.iter().zip(uidx.iter()) {
                let nb = row.n as usize;
                for i in 0..nb {
                    if u[i] < 0 {
                        continue;
                    }
                    for ki in 0..3 {
                        let ui = u[i] as usize + ki;
                        let ji = row.j[i][ki];
                        step[ui] += ji * row.r;
                        let base = a.start[ui] - a.first[ui];
                        for l in 0..nb {
                            if u[l] < 0 {
                                continue;
                            }
                            let ul0 = u[l] as usize;
                            let jl = &row.j[l];
                            if ul0 + 2 <= ui {
                                let t = &mut a.a[base + ul0..base + ul0 + 3];
                                t[0] += ji * jl[0];
                                t[1] += ji * jl[1];
                                t[2] += ji * jl[2];
                            } else {
                                for kl in 0..3 {
                                    let ul = ul0 + kl;
                                    if ul <= ui {
                                        a.a[base + ul] += ji * jl[kl];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            ata.copy_from_slice(&a.a);
            jtr.copy_from_slice(&step);
        }
        for u in 0..n {
            // Ceres adds the damping as rows sqrt(d / r), so its normal matrix gets sqrt(d / r)^2 (item B2 of the Ceres comparison); GR_B2=1 takes that form for a test.
            *a.at(u, u) += if variant(1) {
                let s = (diagonal[u] / radius).sqrt();
                s * s
            } else {
                diagonal[u] / radius
            };
        }
        let mut step_ok = a.factor();
        let mut invalid_kind = if step_ok { 1 } else { 0 };
        if step_ok {
            a.solve(&mut step);
            for s in step.iter_mut() {
                *s = -*s;
            }
            step_ok = step.iter().all(|s| s.is_finite());
        }
        if !step_ok {
            invalid_kind = 0;
        }
        // Model cost change: -(J step) . (r + J step / 2).
        let mut model_cost_change = 0.0;
        if step_ok {
            for row in rows.iter() {
                let mut m = 0.0;
                for i in 0..row.n as usize {
                    let v = var[row.p[i] as usize];
                    if v >= 0 {
                        for k in 0..3 {
                            m += row.j[i][k] * step[3 * v as usize + k];
                        }
                    }
                }
                model_cost_change -= m * (row.r + m / 2.0);
            }
            if !(model_cost_change > 0.0) {
                step_ok = false;
            }
        }
        if !step_ok {
            // HandleInvalidStep
            let one_point = opt.max_iterations == ONE_POINT.max_iterations;
            INVALID[if one_point { 0 } else { 2 } + invalid_kind].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            invalid_steps += 1;
            if invalid_steps >= MAX_INVALID_STEPS {
                INVALID[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                end_reason = 4;
                summary.usable = false;
                break;
            }
            // Ceres: StepIsInvalid() = StepRejected(0): the radius is divided by the decrease factor, and the factor doubles.
            // (Before 2026-11-28 this loop halved the radius and kept the factor; item A1 of the Ceres comparison.)
            radius /= decrease_factor;
            decrease_factor *= 2.0;
            reuse_diagonal = true;
            log!(format!("{} invalid step, radius {:.9e}", summary.iterations - 1, radius));
            continue;
        }
        invalid_steps = 0;
        for u in 0..n {
            delta[u] = step[u] * scale[u];
        }
        cand.copy_from_slice(&win.pts);
        for (k, &c) in free.iter().enumerate() {
            for d in 0..3 {
                cand[c][d] += delta[3 * k + d];
            }
        }
        let cand_cost = evaluate(prob, &cand, ctx, vol, None);

        // ParameterToleranceReached, then FunctionToleranceReached: both end the solve at the current point.
        let step_norm = free.iter().map(|&c| (0..3).map(|d| (win.pts[c][d] - cand[c][d]) * (win.pts[c][d] - cand[c][d])).sum::<f64>()).sum::<f64>().sqrt();
        // Ceres tests the parameter tolerance only after at least one successful step.
        if any_successful && step_norm <= PARAMETER_TOLERANCE * (x_norm + PARAMETER_TOLERANCE) {
            summary.iterations -= 1; // Ceres does not record the pass that ends on this test
            break;
        }
        let cost_change = x_cost - cand_cost;
        if cost_change.abs() <= opt.function_tolerance * x_cost {
            summary.iterations -= 1; // Ceres does not record the pass that ends on this test
            end_reason = 0;
            break;
        }

        if summary.start[2].is_nan() {
            summary.start[2] = model_cost_change;
            summary.start[3] = cost_change;
            summary.start[4] = step_norm;
        }
        let relative_decrease = cost_change / model_cost_change;
        if relative_decrease > MIN_RELATIVE_DECREASE {
            // HandleSuccessfulStep
            if !any_successful {
                FIRST[SOLVE_CLASS.with(|c| c.get()).min(3)][rejected_first.min(23)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            any_successful = true;
            summary.accepted += 1;
            STEPS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            win.pts.copy_from_slice(&cand);
            x_norm = x_norm_of(&win.pts);
            x_cost = evaluate(prob, &win.pts, ctx, vol, Some(&mut rows));
            gradient_max = prepare(&mut rows, &mut scale, &mut gradient, &mut first_evaluation, &var);
            let q = 2.0 * relative_decrease - 1.0;
            // Ceres writes pow(2q - 1, 3) (item B1 of the Ceres comparison); GR_B1=1 takes that form for a test.
            let q3 = if variant(0) { q.powf(3.0) } else { q * q * q };
            radius = radius / (1.0f64 / 3.0).max(1.0 - q3);
            radius = radius.min(MAX_RADIUS);
            decrease_factor = 2.0;
            reuse_diagonal = false;
            log!(format!("{} {:.17e} {:.9e} {:.9e} {:.9e} {:.9e} 1 {:.9e} model {:.9e}", summary.iterations - 1, x_cost, cost_change, step_norm, relative_decrease, radius, gradient_max, model_cost_change));
        } else {
            // HandleUnsuccessfulStep
            STEPS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if !any_successful {
                STEPS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                rejected_first += 1;
            }
            // Deviation from Ceres (docs/GATES.md, early stop): 10 rejected steps and no accepted step end the solve at its start point.
            if !any_successful && rejected_first >= EARLY_STOP_REJECTED && early_stop_on() {
                end_reason = 1;
                break;
            }
            radius /= decrease_factor;
            decrease_factor *= 2.0;
            reuse_diagonal = true;
            log!(format!("{} {:.17e} {:.9e} {:.9e} {:.9e} {:.9e} 0 {:.9e} model {:.9e} cand {:.17e}", summary.iterations - 1, x_cost, cost_change, step_norm, relative_decrease, radius, gradient_max, model_cost_change, cand_cost));
        }
    }
    if !any_successful {
        let c = SOLVE_CLASS.with(|c| c.get()).min(3);
        END[c][end_reason].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        LASTREJ[c][rejected_first.min(23)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    summary.final_cost = x_cost;
    summary
}
