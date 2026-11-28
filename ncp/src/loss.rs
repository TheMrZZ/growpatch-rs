//! Port of `NormalConstraintPlane` (villa `CostFunctions.hpp`, with the shared query, the span boxes and the
//! per-segment values made at fill time). `f32` where the C++ code uses `float` / `cv::Point2f`, `f64` where it
//! uses `double`, the same order of operations.

use crate::dual::{Dual, Real};
use crate::harness::{Kernel, Obj};
use crate::grid::{GridStore, NormalGridVolume, Pt, QueryPaths};
use std::sync::Arc;

type P2 = (f32, f32);

#[inline]
fn p2(p: Pt) -> P2 {
    (p.x as f32, p.y as f32)
}

#[derive(Clone, Copy)]
struct SegGeom {
    mid: P2,
    normal: P2,
}

#[derive(Default)]
struct PathPayload {
    paths: Vec<Vec<Pt>>,
    segs: Vec<SegGeom>,
}

#[derive(Clone, Copy)]
struct SnapPayload {
    best_path_idx: i32,
    best_seg_idx: i32,
    best_is_next: bool,
}

/// `PointPairCache`: a payload that is valid near the edge it was made for, on the same slice object.
struct PairCache<T> {
    p1: P2,
    p2: P2,
    payload: T,
    grid: Option<Arc<GridStore>>,
}

impl<T> PairCache<T> {
    fn new(payload: T) -> Self {
        PairCache { p1: (-1.0, -1.0), p2: (-1.0, -1.0), payload, grid: None }
    }
    #[inline]
    fn valid(&self, p1: P2, p2: P2, th: f32, current: &Arc<GridStore>) -> bool {
        match &self.grid {
            Some(g) if Arc::ptr_eq(g, current) => {}
            _ => return false,
        }
        let d1 = (p1.0 - self.p1.0, p1.1 - self.p1.1);
        let d2 = (p2.0 - self.p2.0, p2.1 - self.p2.1);
        ((d1.0 * d1.0 + d1.1 * d1.1) + (d2.0 * d2.0 + d2.1 * d2.1)) < th * th
    }
    fn put(&mut self, p1: P2, p2: P2, payload: T, current: &Arc<GridStore>) {
        self.p1 = p1;
        self.p2 = p2;
        self.payload = payload;
        self.grid = Some(current.clone());
    }
}

const CACHE_RADIUS_NORMAL: f32 = 16.0;
const CACHE_RADIUS_SNAP: f32 = 1.0;
const ROI_RADIUS: f32 = 64.0;
const QUERY_RADIUS: f32 = ROI_RADIUS + 16.0;
const SNAP_TRIG_TH: f64 = 4.0;
const SNAP_SEARCH_RANGE: f64 = 16.0;

const NO_SNAP: SnapPayload = SnapPayload { best_path_idx: -1, best_seg_idx: -1, best_is_next: false };

pub struct NormalConstraintPlane {
    plane_idx: i32,
    w_normal: f64,
    w_snap: f64,
    direction_aware: bool,
    z_min: i32,
    z_max: i32,
    invert_dir: bool,
    path_cache: PairCache<PathPayload>,
    snap_cache: PairCache<SnapPayload>,
}

/// `seg_dist_sq_appx` with the middle of the edge given.
#[inline]
fn mid_dist_sq(p: P2, p3: P2, p4: P2) -> f32 {
    let s = ((0.5f64 * (p3.0 + p4.0) as f64) as f32, (0.5f64 * (p3.1 + p4.1) as f64) as f32);
    let d = (p.0 - s.0, p.1 - s.1);
    d.0 * d.0 + d.1 * d.1
}

#[inline]
fn point_dist_sq(p: P2, s: P2) -> f32 {
    let d = (p.0 - s.0, p.1 - s.1);
    d.0 * d.0 + d.1 * d.1
}

#[inline]
fn edge_mid(p1: P2, p2: P2) -> P2 {
    ((0.5f64 * (p1.0 + p2.0) as f64) as f32, (0.5f64 * (p1.1 + p2.1) as f64) as f32)
}

/// `point_line_dist_sq` (float).
fn point_line_dist_sq(p: P2, a: P2, b: P2) -> f32 {
    let ab = (b.0 - a.0, b.1 - a.1);
    let ap = (p.0 - a.0, p.1 - a.1);
    let ab_len_sq = ab.0 * ab.0 + ab.1 * ab.1;
    if (ab_len_sq as f64) < 1e-9 {
        return ap.0 * ap.0 + ap.1 * ap.1;
    }
    let mut t = (ap.0 * ab.0 + ap.1 * ab.1) / ab_len_sq;
    t = 0.0f32.max(1.0f32.min(t));
    let proj = (a.0 + ab.0 * t, a.1 + ab.1 * t);
    let d = (p.0 - proj.0, p.1 - proj.1);
    d.0 * d.0 + d.1 * d.1
}

/// `point_line_dist_sq_differentiable`.
fn point_line_dist_sq_diff<T: Real>(p: [T; 2], a: P2, b: P2) -> T {
    let ab_x = T::c((b.0 - a.0) as f64);
    let ab_y = T::c((b.1 - a.1) as f64);
    let ap_x = p[0] - T::c(a.0 as f64);
    let ap_y = p[1] - T::c(a.1 as f64);
    let ab_len_sq = ab_x * ab_x + ab_y * ab_y;
    if ab_len_sq.a() < 1e-9 {
        return ap_x * ap_x + ap_y * ap_y;
    }
    let mut t = (ap_x * ab_x + ap_y * ab_y) / ab_len_sq;
    if t.a() < 0.0 {
        t = T::c(0.0);
    }
    if t.a() > 1.0 {
        t = T::c(1.0);
    }
    let proj_x = T::c(a.0 as f64) + t * ab_x;
    let proj_y = T::c(a.1 as f64) + t * ab_y;
    let dx = p[0] - proj_x;
    let dy = p[1] - proj_y;
    dx * dx + dy * dy
}

/// `filter_paths`: the segments whose middle lies within the query radius of the middle of the edge,
/// as runs of consecutive segments of one path, with the per-segment values.
fn filter_paths(raw: &QueryPaths, p1: P2, p2_: P2, query_radius: f32) -> PathPayload {
    let mut filtered = PathPayload::default();
    let mid = edge_mid(p1, p2_);
    let radius_sq = query_radius * query_radius;
    let skip_sq = (query_radius as f64 + 1.0) * (query_radius as f64 + 1.0);

    let mut run: Vec<Pt> = Vec::with_capacity(64);
    let mut path_idx = u32::MAX;
    let mut path: &[Pt] = &[];
    for span in &raw.spans {
        if span.path != path_idx {
            if run.len() > 1 {
                filtered.paths.push(run.clone());
            }
            run.clear();
            path_idx = span.path;
            path = &raw.paths[path_idx as usize];
        }
        let dx = (span.min_x as f64 - mid.0 as f64).max(0.0).max(mid.0 as f64 - span.max_x as f64);
        let dy = (span.min_y as f64 - mid.1 as f64).max(0.0).max(mid.1 as f64 - span.max_y as f64);
        if dx * dx + dy * dy > skip_sq {
            if run.len() > 1 {
                filtered.paths.push(run.clone());
            }
            run.clear();
            continue;
        }
        for i in span.begin as usize..span.end as usize {
            let p_a = path[i];
            let p_b = path[i + 1];
            if mid_dist_sq(mid, p2(p_a), p2(p_b)) <= radius_sq {
                if run.is_empty() {
                    run.push(p_a);
                }
                run.push(p_b);
            } else {
                if run.len() > 1 {
                    filtered.paths.push(run.clone());
                }
                run.clear();
            }
        }
    }
    if run.len() > 1 {
        filtered.paths.push(run.clone());
    }

    let num_segs: usize = filtered.paths.iter().map(|k| k.len() - 1).sum();
    filtered.segs.reserve(num_segs);
    for kept in &filtered.paths {
        for i in 0..kept.len() - 1 {
            let p_a = p2(kept[i]);
            let p_b = p2(kept[i + 1]);
            let mut tangent = (p_b.0 - p_a.0, p_b.1 - p_a.1);
            // cv::norm of a Point2f: the square root in double of the products in double, then to float.
            let length = ((tangent.0 as f64 * tangent.0 as f64 + tangent.1 as f64 * tangent.1 as f64).sqrt()) as f32;
            if length > 0.0 {
                tangent = (tangent.0 / length, tangent.1 / length);
            }
            filtered.segs.push(SegGeom { mid: ((0.5f64 * (p_a.0 + p_b.0) as f64) as f32, (0.5f64 * (p_a.1 + p_b.1) as f64) as f32), normal: (-tangent.1, tangent.0) });
        }
    }
    filtered
}

impl NormalConstraintPlane {
    #[allow(clippy::too_many_arguments)]
    pub fn new(plane_idx: i32, w_normal: f64, w_snap: f64, direction_aware: bool, z_min: i32, z_max: i32, invert_dir: bool) -> Self {
        NormalConstraintPlane {
            plane_idx,
            w_normal,
            w_snap,
            direction_aware,
            z_min,
            z_max,
            invert_dir,
            path_cache: PairCache::new(PathPayload::default()),
            snap_cache: PairCache::new(NO_SNAP),
        }
    }

    /// `operator()`: the residual for the four points A, B1, B2, C. Returns (return value, residual).
    pub fn eval<T: Real>(&mut self, vol: &NormalGridVolume, p: &[[T; 3]; 4]) -> (bool, T) {
        let zero = T::c(0.0);
        let (pa, pb1, pb2, pc) = (&p[0], &p[1], &p[2], &p[3]);
        let normal_axis = (2 - self.plane_idx) as usize;
        let a_coord = pa[normal_axis];
        let b1_rel = pb1[normal_axis] - a_coord;
        let b2_rel = pb2[normal_axis] - a_coord;
        let c_rel = pc[normal_axis] - a_coord;

        if (b1_rel.a() > 0.0 && b2_rel.a() > 0.0 && c_rel.a() > 0.0) || (b1_rel.a() < 0.0 && b2_rel.a() < 0.0 && c_rel.a() < 0.0) {
            return (true, zero);
        }

        let mut bn: Option<(&[T; 3], T)> = None;
        if c_rel.abs().a() < 1e-9 {
            if b1_rel.abs().a() > 1e-9 {
                bn = Some((pb1, b1_rel));
            } else if b2_rel.abs().a() > 1e-9 {
                bn = Some((pb2, b2_rel));
            }
        } else if c_rel.a() > 0.0 {
            if b1_rel.a() <= 0.0 {
                bn = Some((pb1, b1_rel));
            } else if b2_rel.a() <= 0.0 {
                bn = Some((pb2, b2_rel));
            }
        } else if b1_rel.a() >= 0.0 {
            bn = Some((pb1, b1_rel));
        } else if b2_rel.a() >= 0.0 {
            bn = Some((pb2, b2_rel));
        }
        let (pbn, bn_rel) = match bn {
            Some(v) => v,
            None => return (true, zero),
        };

        let denominator = bn_rel - c_rel;
        if denominator.abs().a() < 1e-9 {
            return (true, zero);
        }
        let t = -c_rel / denominator;
        let pe = [pc[0] + t * (pbn[0] - pc[0]), pc[1] + t * (pbn[1] - pc[1]), pc[2] + t * (pbn[2] - pc[2])];

        let (pa_2d, pe_2d) = match self.plane_idx {
            0 => ([pa[0], pa[1]], [pe[0], pe[1]]),
            1 => ([pa[0], pa[2]], [pe[0], pe[2]]),
            _ => ([pa[1], pa[2]], [pe[1], pe[2]]),
        };
        // The coordinate scale of the published grids is 1: no scaling step (the C++ code skips it too).

        let query_point = [pa[0].a() as f32, pa[1].a() as f32, pa[2].a() as f32];
        if self.z_min != -1 && query_point[2] < self.z_min as f32 {
            return (true, zero);
        }
        if self.z_max != -1 && query_point[2] > self.z_max as f32 {
            return (true, zero);
        }

        let grid = match vol.query_nearest(query_point, self.plane_idx) {
            Some(g) => g,
            None => return (true, zero),
        };

        let loss = if self.invert_dir { self.snapping_loss(pe_2d, pa_2d, &grid) } else { self.snapping_loss(pa_2d, pe_2d, &grid) };

        let mut v1 = [0.0f64; 3];
        let mut v2 = [0.0f64; 3];
        for i in 0..3 {
            v1[i] = pbn[i].a() - pa[i].a();
            v2[i] = pbn[i].a() - pc[i].a();
        }
        let mut cross = [v1[1] * v2[2] - v1[2] * v2[1], v1[2] * v2[0] - v1[0] * v2[2], v1[0] * v2[1] - v1[1] * v2[0]];
        let cross_len_sq = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
        let cross_len = cross_len_sq.sqrt();
        if cross_len_sq < 1e-18 {
            return (true, zero);
        }
        cross[0] /= cross_len;
        cross[1] /= cross_len;
        cross[2] /= cross_len;
        let w_x = 1.0 - cross[0] * cross[0];
        let w_y = 1.0 - cross[1] * cross[1];
        let w_z = 1.0 - cross[2] * cross[2];
        let angle_weight = match self.plane_idx {
            0 => 0.5 * w_z,
            1 => 0.5 * w_y,
            _ => 0.5 * w_x,
        };
        (true, loss * T::c(angle_weight))
    }

    /// `calculate_normal_snapping_loss`.
    fn snapping_loss<T: Real>(&mut self, p1: [T; 2], p2_: [T; 2], grid: &Arc<GridStore>) -> T {
        let edge_vec_x = p2_[0] - p1[0];
        let edge_vec_y = p2_[1] - p1[1];
        let edge_len_sq = edge_vec_x * edge_vec_x + edge_vec_y * edge_vec_y;
        let edge_len = edge_len_sq.sqrt();
        let edge_normal_x = edge_vec_y / edge_len;
        let edge_normal_y = -edge_vec_x / edge_len;

        let p1_cv: P2 = (p1[0].a() as f32, p1[1].a() as f32);
        let p2_cv: P2 = (p2_[0].a() as f32, p2_[1].a() as f32);

        if !self.path_cache.valid(p1_cv, p2_cv, CACHE_RADIUS_NORMAL, grid) {
            let midpoint = (0.5f32 * (p1_cv.0 + p2_cv.0), 0.5f32 * (p1_cv.1 + p2_cv.1));
            let raw = grid.get_shared(midpoint, QUERY_RADIUS);
            let filtered = filter_paths(&raw, p1_cv, p2_cv, QUERY_RADIUS);
            self.path_cache.put(p1_cv, p2_cv, filtered, grid);
            self.snap_cache = PairCache::new(NO_SNAP);
        }
        let nearby = &self.path_cache.payload;
        if nearby.paths.is_empty() {
            return T::c(0.0);
        }

        let mut total_weighted_dot_loss = T::c(0.0);
        let mut total_weight = T::c(0.0);
        let mid = edge_mid(p1_cv, p2_cv);
        for seg in &nearby.segs {
            let mut dist_sq = point_dist_sq(mid, seg.mid);
            if dist_sq > ROI_RADIUS * ROI_RADIUS {
                continue;
            }
            dist_sq = 10.0f32.max(dist_sq);
            let weight_n = T::c(1.0 / dist_sq as f64);
            let mut dot_product = edge_normal_x * T::c(seg.normal.0 as f64) + edge_normal_y * T::c(seg.normal.1 as f64);
            if !self.direction_aware {
                dot_product = dot_product.abs();
            }
            total_weighted_dot_loss = total_weighted_dot_loss + weight_n * (T::c(1.0) - dot_product);
            total_weight = total_weight + weight_n;
        }
        let mut normal_loss = T::c(0.0);
        if total_weight.a() > 1e-9 {
            normal_loss = total_weighted_dot_loss / total_weight;
        }

        if self.w_snap == 0.0 {
            return T::c(self.w_normal) * normal_loss;
        }

        if !self.snap_cache.valid(p1_cv, p2_cv, CACHE_RADIUS_SNAP, grid) {
            let mut payload = NO_SNAP;
            let mut closest_dist_norm = f32::MAX;
            for (path_idx, path) in nearby.paths.iter().enumerate() {
                if path.len() < 2 {
                    continue;
                }
                for i in 0..path.len() - 1 {
                    let d2_sq = point_line_dist_sq(p2_cv, p2(path[i]), p2(path[i + 1]));
                    if d2_sq as f64 >= SNAP_TRIG_TH * SNAP_TRIG_TH {
                        continue;
                    }
                    if i + 2 < path.len() {
                        let d1_sq = point_line_dist_sq(p1_cv, p2(path[i + 1]), p2(path[i + 2]));
                        if (d1_sq as f64) < SNAP_SEARCH_RANGE * SNAP_SEARCH_RANGE {
                            let dist_norm = (0.5f32 as f64 * (d1_sq.sqrt() as f64 / SNAP_SEARCH_RANGE + d2_sq.sqrt() as f64 / SNAP_TRIG_TH)) as f32;
                            if dist_norm < closest_dist_norm {
                                closest_dist_norm = dist_norm;
                                payload = SnapPayload { best_path_idx: path_idx as i32, best_seg_idx: i as i32, best_is_next: true };
                            }
                        }
                    }
                    if i > 0 {
                        let d1_sq = point_line_dist_sq(p1_cv, p2(path[i - 1]), p2(path[i]));
                        if (d1_sq as f64) < SNAP_SEARCH_RANGE * SNAP_SEARCH_RANGE {
                            let dist_norm = (0.5f32 as f64 * (d1_sq.sqrt() as f64 / SNAP_SEARCH_RANGE + d2_sq.sqrt() as f64 / SNAP_TRIG_TH)) as f32;
                            if dist_norm < closest_dist_norm {
                                closest_dist_norm = dist_norm;
                                payload = SnapPayload { best_path_idx: path_idx as i32, best_seg_idx: i as i32, best_is_next: false };
                            }
                        }
                    }
                }
            }
            self.snap_cache.put(p1_cv, p2_cv, payload, grid);
        }

        let snap = self.snap_cache.payload;
        let snapping_loss = if snap.best_path_idx != -1 {
            let best = &self.path_cache.payload.paths[snap.best_path_idx as usize];
            let s = snap.best_seg_idx as usize;
            let seg2_p1 = p2(best[s]);
            let seg2_p2 = p2(best[s + 1]);
            let (seg1_p1, seg1_p2) = if snap.best_is_next { (p2(best[s + 1]), p2(best[s + 2])) } else { (p2(best[s - 1]), p2(best[s])) };
            let d1_sq = point_line_dist_sq_diff(p1, seg1_p1, seg1_p2);
            let d2_sq = point_line_dist_sq_diff(p2_, seg2_p1, seg2_p2);
            let d1_norm = if d1_sq.a() < 1e-9 { d1_sq / T::c(SNAP_SEARCH_RANGE) } else { d1_sq.sqrt() / T::c(SNAP_SEARCH_RANGE) };
            let d2_norm = if d2_sq.a() < 1e-9 { d2_sq / T::c(SNAP_TRIG_TH) } else { d2_sq.sqrt() / T::c(SNAP_TRIG_TH) };
            d1_norm * (T::c(1.0) - d2_norm) + d2_norm
        } else {
            T::c(1.0)
        };
        T::c(self.w_normal) * normal_loss + T::c(self.w_snap) * snapping_loss
    }
}

impl Kernel for NormalConstraintPlane {
    type Ctx = ();
    fn ctx() {}
    fn new(o: &Obj) -> Self {
        NormalConstraintPlane::new(o.plane, o.w_normal, o.w_snap, o.direction_aware, o.z_min, o.z_max, o.invert_dir)
    }
    fn eval(&mut self, _ctx: &mut (), vol: &NormalGridVolume, x: &[f64; 12], want_jac: bool) -> (bool, f64, [f64; 12]) {
        if !want_jac {
            let p = [[x[0], x[1], x[2]], [x[3], x[4], x[5]], [x[6], x[7], x[8]], [x[9], x[10], x[11]]];
            let (ret, r) = NormalConstraintPlane::eval::<f64>(self, vol, &p);
            (ret, r, [0.0; 12])
        } else {
            let mut p = [[Dual::c(0.0); 3]; 4];
            for i in 0..4 {
                for k in 0..3 {
                    p[i][k] = Dual::var(x[3 * i + k], 3 * i + k);
                }
            }
            let (ret, r) = NormalConstraintPlane::eval::<Dual>(self, vol, &p);
            (ret, r.a, r.v)
        }
    }
}
