//! The three small loss terms of GrowPatch (villa `CostFunctions.hpp`), in the order of operations of the C++ code,
//! differentiated with `DualN` as Ceres does with `Jet`.

use ncp::dual::Real;
use ncp::fast::DualN;

/// `DistLoss`: two vertices keep the distance `d`.
#[inline]
pub fn dist_loss<T: Real>(a: &[T; 3], b: &[T; 3], d0: f64, w: f64) -> T {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dist_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    let d_sq = T::c(d0) * T::c(d0);
    if dist_sq.a() <= 0.0 {
        T::c(w) * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] - T::c(1.0))
    } else {
        let dist = dist_sq.sqrt();
        if dist_sq.a() < d_sq.a() {
            T::c(w) * (T::c(d0) / dist - T::c(1.0))
        } else {
            T::c(w) * (dist / T::c(d0) - T::c(1.0))
        }
    }
}

const STRAIGHT_COS: f64 = 0.86602540378443864676;

/// `StraightLoss`: three vertices in a line. `w` is a float in the C++ code, and `w * 8` is a float product.
#[inline]
pub fn straight_loss<T: Real>(a: &[T; 3], b: &[T; 3], c: &[T; 3], w: f32) -> T {
    let d1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let d2 = [c[0] - b[0], c[1] - b[1], c[2] - b[2]];
    let l1_sq = d1[0] * d1[0] + d1[1] * d1[1] + d1[2] * d1[2];
    let l2_sq = d2[0] * d2[0] + d2[1] * d2[1] + d2[2] * d2[2];
    if l1_sq.a() <= 1e-24 || l2_sq.a() <= 1e-24 {
        return T::c(0.0);
    }
    let dot = (d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]) / (l1_sq.sqrt() * l2_sq.sqrt());
    if dot.a() <= STRAIGHT_COS {
        let penalty = T::c(STRAIGHT_COS) - dot;
        T::c(w as f64) * (T::c(1.0) - dot) + T::c((w * 8.0) as f64) * penalty * penalty
    } else {
        T::c(w as f64) * (T::c(1.0) - dot)
    }
}

/// `SymmetricDirichletLoss` with the default cell directions (du = (0,1), dv = (1,0)).
#[inline]
pub fn sdir_loss<T: Real>(p: &[T; 3], pu: &[T; 3], pv: &[T; 3], unit: f64, w: f64, eps_abs: f64, eps_rel: f64) -> T {
    for i in 0..3 {
        let (x, y, z) = (p[i].a(), pu[i].a(), pv[i].a());
        if !x.is_finite() || !y.is_finite() || !z.is_finite() || x == -1.0 || y == -1.0 || z == -1.0 {
            return T::c(0.0);
        }
    }
    let inv_unit = T::c(1.0) / T::c(unit);
    let eu = [(pu[0] - p[0]) * inv_unit, (pu[1] - p[1]) * inv_unit, (pu[2] - p[2]) * inv_unit];
    let ev = [(pv[0] - p[0]) * inv_unit, (pv[1] - p[1]) * inv_unit, (pv[2] - p[2]) * inv_unit];
    let a = eu[0] * eu[0] + eu[1] * eu[1] + eu[2] * eu[2];
    let c = ev[0] * ev[0] + ev[1] * ev[1] + ev[2] * ev[2];
    let b = eu[0] * ev[0] + eu[1] * ev[1] + eu[2] * ev[2];
    if !a.a().is_finite() || !b.a().is_finite() || !c.a().is_finite() {
        return T::c(0.0);
    }
    let (du0, du1, dv0, dv1) = (0.0f64, 1.0f64, 1.0f64, 0.0f64);
    let ea = T::c(du0 * du0 + du1 * du1);
    let ec = T::c(dv0 * dv0 + dv1 * dv1);
    let eb = T::c(du0 * dv0 + du1 * dv1);
    let e_det = ea * ec - eb * eb;
    if e_det.a() <= 1e-12 {
        return T::c(0.0);
    }
    let m00 = (ec * a - eb * b) / e_det;
    let m11 = (-eb * b + ea * c) / e_det;
    let m01 = (ec * b - eb * c) / e_det;
    let m10 = (-eb * a + ea * b) / e_det;
    let tr_g = m00 + m11;
    let det_g = m00 * m11 - m01 * m10;
    let det_safe = det_g + T::c(eps_abs) + T::c(eps_rel) * tr_g.abs();
    let e = tr_g + tr_g / det_safe;
    if !e.a().is_finite() {
        return T::c(0.0);
    }
    T::c(w) * (e - T::c(4.0))
}

/// Three points as dual numbers with `N` partials, the point `i` on the partials `3 i .. 3 i + 3`.
#[inline]
pub fn seed<const N: usize>(p: &[f64; 3], i: usize) -> [DualN<N>; 3] {
    [DualN::var(p[0], 3 * i), DualN::var(p[1], 3 * i + 1), DualN::var(p[2], 3 * i + 2)]
}
