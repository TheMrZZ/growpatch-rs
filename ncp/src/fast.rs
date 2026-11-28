//! The fast kernel of the normal-grid loss, with compile-time switches:
//! - step 1 (`FastKernel<false, false, false, false>`): fixed sizes as compile-time constants. The payload of the path
//!   cache lives in fixed-capacity inline buffers (no heap block per run), and the dual number is `DualN<N>`.
//! - step 2 (`SOA`, `MEMO`): the per-segment values in a structure of arrays, and a cache of filtered paths that
//!   lives across loss objects (exact key: the slice object and the bits of the edge).
//! - step 2b (`RED`): the inner loss differentiates in the 4 coordinates of the 2-D edge, then the chain rule gives the
//!   12 partials. Same mathematics, another order of operations: not bit-equal to the 12-partial form.
//! - step 3 (`SIMD`): the segment loop in lanes (crate `wide`), sums added in the same order as the scalar loop.
//! The mathematics and, except for step 2b, the order of operations are those of `loss.rs` (step 0).

use crate::dual::Real;
use crate::grid::{GridStore, NormalGridVolume, Pt, QueryPaths};
use crate::harness::{Kernel, Obj};
use std::collections::HashMap;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::Arc;
use wide::{f32x8, f64x4, CmpLe};

// ---------------------------------------------------------------------------------------------------------------
// Dual number with N partials, N a compile-time constant (formulas and order of ceres 2.2 jet.h).

#[derive(Clone, Copy, Debug)]
pub struct DualN<const N: usize> {
    pub a: f64,
    pub v: [f64; N],
}

impl<const N: usize> DualN<N> {
    #[inline(always)]
    pub fn var(a: f64, k: usize) -> Self {
        let mut v = [0.0; N];
        v[k] = 1.0;
        DualN { a, v }
    }
}

impl<const N: usize> Real for DualN<N> {
    #[inline(always)]
    fn c(v: f64) -> Self {
        DualN { a: v, v: [0.0; N] }
    }
    #[inline(always)]
    fn a(self) -> f64 {
        self.a
    }
    #[inline(always)]
    fn sqrt(self) -> Self {
        let tmp = self.a.sqrt();
        let two_a_inverse = 1.0 / (2.0 * tmp);
        DualN { a: tmp, v: {
            let mut v = [0.0; N];
            for i in 0..N {
                v[i] = self.v[i] * two_a_inverse;
            }
            v
        } }
    }
    #[inline(always)]
    fn abs(self) -> Self {
        let s = 1.0f64.copysign(self.a);
        DualN { a: self.a.abs(), v: {
            let mut v = [0.0; N];
            for i in 0..N {
                v[i] = s * self.v[i];
            }
            v
        } }
    }
}

impl<const N: usize> Add for DualN<N> {
    type Output = Self;
    #[inline(always)]
    fn add(self, g: Self) -> Self {
        DualN { a: self.a + g.a, v: {
            let mut v = [0.0; N];
            for i in 0..N {
                v[i] = self.v[i] + g.v[i];
            }
            v
        } }
    }
}
impl<const N: usize> Sub for DualN<N> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, g: Self) -> Self {
        DualN { a: self.a - g.a, v: {
            let mut v = [0.0; N];
            for i in 0..N {
                v[i] = self.v[i] - g.v[i];
            }
            v
        } }
    }
}
impl<const N: usize> Neg for DualN<N> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        DualN { a: -self.a, v: {
            let mut v = [0.0; N];
            for i in 0..N {
                v[i] = -self.v[i];
            }
            v
        } }
    }
}
impl<const N: usize> Mul for DualN<N> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, g: Self) -> Self {
        DualN { a: self.a * g.a, v: {
            let mut v = [0.0; N];
            for i in 0..N {
                v[i] = self.a * g.v[i] + self.v[i] * g.a;
            }
            v
        } }
    }
}
impl<const N: usize> Div for DualN<N> {
    type Output = Self;
    #[inline(always)]
    fn div(self, g: Self) -> Self {
        let g_a_inverse = 1.0 / g.a;
        let f_a_by_g_a = self.a * g_a_inverse;
        DualN { a: f_a_by_g_a, v: {
            let mut v = [0.0; N];
            for i in 0..N {
                v[i] = (self.v[i] - f_a_by_g_a * g.v[i]) * g_a_inverse;
            }
            v
        } }
    }
}

/// A scalar that can be built from a value and a linear combination of the derivative parts of two others:
/// value `a`, derivative `cx * ex' + cy * ey'` (step 3).
pub trait Lin: Real {
    fn lin(a: f64, ex: Self, cx: f64, ey: Self, cy: f64) -> Self;
}
impl Lin for f64 {
    #[inline(always)]
    fn lin(a: f64, _ex: f64, _cx: f64, _ey: f64, _cy: f64) -> f64 {
        a
    }
}
impl<const N: usize> Lin for DualN<N> {
    #[inline(always)]
    fn lin(a: f64, ex: Self, cx: f64, ey: Self, cy: f64) -> Self {
        let mut v = [0.0; N];
        for i in 0..N {
            v[i] = cx * ex.v[i] + cy * ey.v[i];
        }
        DualN { a, v }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// A vector with a compile-time inline capacity; it moves to the heap only beyond that capacity.

#[derive(Clone)]
pub struct Inline<T: Copy + Default, const CAP: usize> {
    len: usize,
    buf: [T; CAP],
    spill: Vec<T>,
}

impl<T: Copy + Default, const CAP: usize> Inline<T, CAP> {
    #[inline]
    pub fn new() -> Self {
        Inline { len: 0, buf: [T::default(); CAP], spill: Vec::new() }
    }
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        self.spill.clear();
    }
    #[inline]
    pub fn push(&mut self, v: T) {
        if self.spill.is_empty() && self.len < CAP {
            self.buf[self.len] = v;
        } else {
            if self.spill.is_empty() {
                self.spill.extend_from_slice(&self.buf[..self.len]);
            }
            self.spill.push(v);
        }
        self.len += 1;
    }
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.spill.is_empty() {
            &self.buf[..self.len]
        } else {
            &self.spill
        }
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
}

// ---------------------------------------------------------------------------------------------------------------

type P2 = (f32, f32);

#[inline(always)]
fn p2(p: Pt) -> P2 {
    (p.x as f32, p.y as f32)
}

#[derive(Clone, Copy, Default)]
struct SegGeom {
    mid: P2,
    normal: P2,
}

// Sizes from the recorded calls: at most 13 runs, 83 points and 72 segments in one payload.
const CAP_RUN: usize = 32;
const CAP_PT: usize = 192;
const CAP_SEG: usize = 128;

/// The filtered paths of one fill: the points of all runs in one buffer, with the end index of each run.
#[derive(Clone)]
struct Payload {
    pts: Inline<Pt, CAP_PT>,
    run_end: Inline<u32, CAP_RUN>,
    // Step 1: array of structures. Only the step-1 kernel (array layout) fills it; the grower kernels use the arrays below,
    // so this is a heap vector that stays empty for them (2,048 bytes less per payload than an inline buffer; same values).
    segs: Vec<SegGeom>,
    // Step 2: structure of arrays (padded to a multiple of 8 for the lanes of step 3; a padded segment is out of range).
    mid_x: Inline<f32, CAP_SEG>,
    mid_y: Inline<f32, CAP_SEG>,
    n_x: Inline<f32, CAP_SEG>,
    n_y: Inline<f32, CAP_SEG>,
    num_segs: usize,
}

impl Payload {
    fn new() -> Self {
        Payload { pts: Inline::new(), run_end: Inline::new(), segs: Vec::new(), mid_x: Inline::new(), mid_y: Inline::new(), n_x: Inline::new(), n_y: Inline::new(), num_segs: 0 }
    }
    #[inline]
    fn run(&self, r: usize) -> &[Pt] {
        let ends = self.run_end.as_slice();
        let begin = if r == 0 { 0 } else { ends[r - 1] as usize };
        &self.pts.as_slice()[begin..ends[r] as usize]
    }
}

#[derive(Clone, Copy)]
struct SnapPayload {
    best_path_idx: i32,
    best_seg_idx: i32,
    best_is_next: bool,
}
const NO_SNAP: SnapPayload = SnapPayload { best_path_idx: -1, best_seg_idx: -1, best_is_next: false };

const CACHE_RADIUS_NORMAL: f32 = 16.0;
const CACHE_RADIUS_SNAP: f32 = 1.0;
const ROI_RADIUS: f32 = 64.0;
const QUERY_RADIUS: f32 = ROI_RADIUS + 16.0;
const SNAP_TRIG_TH: f64 = 4.0;
const SNAP_SEARCH_RANGE: f64 = 16.0;

#[inline(always)]
fn mid_dist_sq(p: P2, p3: P2, p4: P2) -> f32 {
    let s = ((0.5f64 * (p3.0 + p4.0) as f64) as f32, (0.5f64 * (p3.1 + p4.1) as f64) as f32);
    let d = (p.0 - s.0, p.1 - s.1);
    d.0 * d.0 + d.1 * d.1
}
#[inline(always)]
fn point_dist_sq(p: P2, s: P2) -> f32 {
    let d = (p.0 - s.0, p.1 - s.1);
    d.0 * d.0 + d.1 * d.1
}
#[inline(always)]
fn edge_mid(p1: P2, p2: P2) -> P2 {
    ((0.5f64 * (p1.0 + p2.0) as f64) as f32, (0.5f64 * (p1.1 + p2.1) as f64) as f32)
}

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

#[inline(always)]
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

/// The filter of step 0, into the fixed-capacity payload.
fn filter_paths<const SOA: bool>(raw: &QueryPaths, p1: P2, p2_: P2, query_radius: f32, out: &mut Payload) {
    out.pts.clear();
    out.run_end.clear();
    out.segs.clear();
    out.mid_x.clear();
    out.mid_y.clear();
    out.n_x.clear();
    out.n_y.clear();
    let mid = edge_mid(p1, p2_);
    let radius_sq = query_radius * query_radius;
    let skip_sq = (query_radius as f64 + 1.0) * (query_radius as f64 + 1.0);

    // The current run is the tail of `pts` from `run_begin`; a run of one point never exists.
    let mut run_begin = 0usize;
    let mut path_idx = u32::MAX;
    let mut path: &[Pt] = &[];
    macro_rules! close_run {
        () => {
            if out.pts.len() > run_begin {
                out.run_end.push(out.pts.len() as u32);
                run_begin = out.pts.len();
            }
        };
    }
    for span in &raw.spans {
        if span.path != path_idx {
            close_run!();
            path_idx = span.path;
            path = &raw.paths[path_idx as usize];
        }
        let dx = (span.min_x as f64 - mid.0 as f64).max(0.0).max(mid.0 as f64 - span.max_x as f64);
        let dy = (span.min_y as f64 - mid.1 as f64).max(0.0).max(mid.1 as f64 - span.max_y as f64);
        if dx * dx + dy * dy > skip_sq {
            close_run!();
            continue;
        }
        for i in span.begin as usize..span.end as usize {
            let p_a = path[i];
            let p_b = path[i + 1];
            if mid_dist_sq(mid, p2(p_a), p2(p_b)) <= radius_sq {
                if out.pts.len() == run_begin {
                    out.pts.push(p_a);
                }
                out.pts.push(p_b);
            } else {
                close_run!();
            }
        }
    }
    close_run!();

    let mut num_segs = 0;
    for r in 0..out.run_end.len() {
        let ends = out.run_end.as_slice();
        let begin = if r == 0 { 0 } else { ends[r - 1] as usize };
        let end = ends[r] as usize;
        for i in begin..end - 1 {
            let p_a = p2(out.pts.as_slice()[i]);
            let p_b = p2(out.pts.as_slice()[i + 1]);
            let mut tangent = (p_b.0 - p_a.0, p_b.1 - p_a.1);
            let length = ((tangent.0 as f64 * tangent.0 as f64 + tangent.1 as f64 * tangent.1 as f64).sqrt()) as f32;
            if length > 0.0 {
                tangent = (tangent.0 / length, tangent.1 / length);
            }
            let g = SegGeom { mid: ((0.5f64 * (p_a.0 + p_b.0) as f64) as f32, (0.5f64 * (p_a.1 + p_b.1) as f64) as f32), normal: (-tangent.1, tangent.0) };
            if SOA {
                out.mid_x.push(g.mid.0);
                out.mid_y.push(g.mid.1);
                out.n_x.push(g.normal.0);
                out.n_y.push(g.normal.1);
            } else {
                out.segs.push(g);
            }
            num_segs += 1;
        }
    }
    out.num_segs = num_segs;
    if SOA {
        // Padding for the lanes: a segment far away, which the range test drops.
        while out.mid_x.len() % 8 != 0 {
            out.mid_x.push(f32::MAX);
            out.mid_y.push(f32::MAX);
            out.n_x.push(0.0);
            out.n_y.push(0.0);
        }
    }
}

/// State of one thread across loss objects: the payloads of earlier fills, by exact key (step 2).
pub struct Ctx {
    memo: HashMap<MemoKey, Arc<Payload>>,
    /// Use the memo that all threads share (a pure cache: a payload is a function of its key).
    shared: bool,
    scratch: Payload,
    pub memo_hits: u64,
    pub memo_misses: u64,
}

const MEMO_MAX: usize = 1 << 16;

type MemoKey = (usize, u32, u32, u32, u32);
/// TEST ONLY counters over all threads: payload cache hits, misses, time of the misses in ns.
pub static PROF: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// TEST ONLY: parts of the miss time in ns: slice query (get_shared), path filter, copy and store of the payload.
pub static PROF_PARTS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
const SHARDS: usize = 256;
/// The memo of all threads: shards with a reader-writer lock each. A full shard is emptied.
static SHARED_MEMO: std::sync::OnceLock<Vec<std::sync::RwLock<HashMap<MemoKey, Arc<Payload>>>>> = std::sync::OnceLock::new();
fn shard_of(k: &MemoKey) -> &'static std::sync::RwLock<HashMap<MemoKey, Arc<Payload>>> {
    let shards = SHARED_MEMO.get_or_init(|| (0..SHARDS).map(|_| std::sync::RwLock::new(HashMap::new())).collect());
    let h = (k.1 ^ k.2.rotate_left(7) ^ k.3.rotate_left(15) ^ k.4.rotate_left(23)).wrapping_mul(0x9E3779B1) ^ (k.0 as u32).wrapping_mul(0x85EBCA6B);
    &shards[(h >> 16) as usize % SHARDS]
}
impl Ctx {
    /// From now on this context reads and fills the memo that all threads share.
    pub fn use_shared_memo(&mut self) {
        self.shared = true;
    }
}

pub struct FastKernel<const SOA: bool, const MEMO: bool, const RED: bool, const SIMD: bool> {
    plane_idx: i32,
    w_normal: f64,
    w_snap: f64,
    direction_aware: bool,
    z_min: i32,
    z_max: i32,
    invert_dir: bool,
    // path cache
    path_p1: P2,
    path_p2: P2,
    path_grid: Option<Arc<GridStore>>,
    payload: Arc<Payload>,
    // snap cache
    snap_p1: P2,
    snap_p2: P2,
    snap_valid: bool,
    snap: SnapPayload,
    // Step 2: the slice of the last evaluation, so that the volume is asked only when the slice index changes
    // (the idea of villa PR #2602).
    last_slice: Option<(i32, Option<Arc<GridStore>>)>,
}

#[inline(always)]
fn near(p1: P2, p2: P2, q1: P2, q2: P2, th: f32) -> bool {
    let d1 = (p1.0 - q1.0, p1.1 - q1.1);
    let d2 = (p2.0 - q2.0, p2.1 - q2.1);
    ((d1.0 * d1.0 + d1.1 * d1.1) + (d2.0 * d2.0 + d2.1 * d2.1)) < th * th
}

impl<const SOA: bool, const MEMO: bool, const RED: bool, const SIMD: bool> FastKernel<SOA, MEMO, RED, SIMD> {
    /// The sums of the normal loss over the segments in range: (total weighted loss, total weight).
    #[inline(always)]
    fn sums<T: Real>(&self, edge_normal_x: T, edge_normal_y: T, mid: P2) -> (T, T) {
        let mut total_weighted_dot_loss = T::c(0.0);
        let mut total_weight = T::c(0.0);
        let roi_sq = ROI_RADIUS * ROI_RADIUS;
        let pl = &*self.payload;
        if SOA {
            let (mx, my, nx, ny) = (pl.mid_x.as_slice(), pl.mid_y.as_slice(), pl.n_x.as_slice(), pl.n_y.as_slice());
            {
                for i in 0..pl.num_segs {
                    let mut dist_sq = point_dist_sq(mid, (mx[i], my[i]));
                    if dist_sq > roi_sq {
                        continue;
                    }
                    dist_sq = 10.0f32.max(dist_sq);
                    let weight_n = T::c(1.0 / dist_sq as f64);
                    let mut dot_product = edge_normal_x * T::c(nx[i] as f64) + edge_normal_y * T::c(ny[i] as f64);
                    if !self.direction_aware {
                        dot_product = dot_product.abs();
                    }
                    total_weighted_dot_loss = total_weighted_dot_loss + weight_n * (T::c(1.0) - dot_product);
                    total_weight = total_weight + weight_n;
                }
            }
        } else {
            for seg in pl.segs.iter() {
                let mut dist_sq = point_dist_sq(mid, seg.mid);
                if dist_sq > roi_sq {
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
        }
        (total_weighted_dot_loss, total_weight)
    }

    /// Step 3: the sums over the segments in range, 8 segments per pass: (sum of w (1 - |d|), sum of w, sum of w s n_x,
    /// sum of w s n_y), with d = n . n_i, s = sign(d) (1 if the loss is direction aware, then the term is 1 - d).
    /// The lanes are added at the end, so the order of the additions is not that of the scalar loop.
    #[inline(always)]
    fn lane_sums(&self, enx: f64, eny: f64, mid: P2) -> (f64, f64, f64, f64) {
        let pl = &*self.payload;
        let (mx, my, nx, ny) = (pl.mid_x.as_slice(), pl.mid_y.as_slice(), pl.n_x.as_slice(), pl.n_y.as_slice());
        let (px, py) = (f32x8::splat(mid.0), f32x8::splat(mid.1));
        let roi = f32x8::splat(ROI_RADIUS * ROI_RADIUS);
        let ten = f32x8::splat(10.0);
        let (venx, veny) = (f64x4::splat(enx), f64x4::splat(eny));
        let one = f64x4::splat(1.0);
        let (mut s_loss, mut s_w, mut s_bx, mut s_by) = (f64x4::ZERO, f64x4::ZERO, f64x4::ZERO, f64x4::ZERO);
        let mut i = 0;
        while i < mx.len() {
            let sx = f32x8::from(<[f32; 8]>::try_from(&mx[i..i + 8]).unwrap());
            let sy = f32x8::from(<[f32; 8]>::try_from(&my[i..i + 8]).unwrap());
            let dx = px - sx;
            let dy = py - sy;
            let dist = dx * dx + dy * dy;
            let in_range = dist.cmp_le(roi);
            if in_range.move_mask() != 0 {
                // Weight 1 / max(10, dist) in double, 0 for a segment out of range.
                let d: [f32; 8] = dist.max(ten).into();
                let m: [f32; 8] = in_range.blend(f32x8::splat(1.0), f32x8::ZERO).into();
                let nxa: [f32; 8] = <[f32; 8]>::try_from(&nx[i..i + 8]).unwrap();
                let nya: [f32; 8] = <[f32; 8]>::try_from(&ny[i..i + 8]).unwrap();
                for h in 0..2 {
                    let o = 4 * h;
                    let w = f64x4::from([m[o] as f64, m[o + 1] as f64, m[o + 2] as f64, m[o + 3] as f64]) / f64x4::from([d[o] as f64, d[o + 1] as f64, d[o + 2] as f64, d[o + 3] as f64]);
                    let vnx = f64x4::from([nxa[o] as f64, nxa[o + 1] as f64, nxa[o + 2] as f64, nxa[o + 3] as f64]);
                    let vny = f64x4::from([nya[o] as f64, nya[o + 1] as f64, nya[o + 2] as f64, nya[o + 3] as f64]);
                    let dot = venx * vnx + veny * vny;
                    if self.direction_aware {
                        s_loss += w * (one - dot);
                        s_bx += w * vnx;
                        s_by += w * vny;
                    } else {
                        // The sign as ceres::abs takes it: the sign bit, also for a zero (copysign(1, d)).
                        let bits = dot.move_mask();
                        let sg = |l: i32| if bits & (1 << l) != 0 { -1.0 } else { 1.0 };
                        let sign = f64x4::from([sg(0), sg(1), sg(2), sg(3)]);
                        s_loss += w * (one - dot.abs());
                        s_bx += w * sign * vnx;
                        s_by += w * sign * vny;
                    }
                    s_w += w;
                }
            }
            i += 8;
        }
        (s_loss.reduce_add(), s_w.reduce_add(), s_bx.reduce_add(), s_by.reduce_add())
    }

    /// `calculate_normal_snapping_loss`.
    #[inline(always)]
    fn snapping_loss<T: Lin>(&mut self, ctx: &mut Ctx, p1: [T; 2], p2_: [T; 2], grid: &Arc<GridStore>) -> T {
        let edge_vec_x = p2_[0] - p1[0];
        let edge_vec_y = p2_[1] - p1[1];
        let edge_len_sq = edge_vec_x * edge_vec_x + edge_vec_y * edge_vec_y;
        let edge_len = edge_len_sq.sqrt();
        let edge_normal_x = edge_vec_y / edge_len;
        let edge_normal_y = -edge_vec_x / edge_len;

        let p1_cv: P2 = (p1[0].a() as f32, p1[1].a() as f32);
        let p2_cv: P2 = (p2_[0].a() as f32, p2_[1].a() as f32);

        let same_grid = matches!(&self.path_grid, Some(g) if Arc::ptr_eq(g, grid));
        if !(same_grid && near(p1_cv, p2_cv, self.path_p1, self.path_p2, CACHE_RADIUS_NORMAL)) {
            let key = (Arc::as_ptr(grid) as usize, p1_cv.0.to_bits(), p1_cv.1.to_bits(), p2_cv.0.to_bits(), p2_cv.1.to_bits());
            let cached = if !MEMO {
                None
            } else if ctx.shared {
                shard_of(&key).read().unwrap().get(&key).cloned()
            } else {
                ctx.memo.get(&key).cloned()
            };
            self.payload = match cached {
                Some(p) => {
                    ctx.memo_hits += 1;
                    PROF[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    p
                }
                None => {
                    ctx.memo_misses += 1;
                    let prof_t = std::time::Instant::now();
                    let midpoint = (0.5f32 * (p1_cv.0 + p2_cv.0), 0.5f32 * (p1_cv.1 + p2_cv.1));
                    let raw = grid.get_shared(midpoint, QUERY_RADIUS);
                    let prof_a = prof_t.elapsed().as_nanos() as u64;
                    filter_paths::<SOA>(&raw, p1_cv, p2_cv, QUERY_RADIUS, &mut ctx.scratch);
                    let prof_b = prof_t.elapsed().as_nanos() as u64;
                    let p = Arc::new(ctx.scratch.clone());
                    let filled = if MEMO && ctx.shared {
                        // A full shard is emptied; its payloads are freed after the lock is released.
                        let mut old = None;
                        let kept = {
                            let mut m = shard_of(&key).write().unwrap();
                            if m.len() >= MEMO_MAX / SHARDS {
                                old = Some(std::mem::take(&mut *m));
                            }
                            // Another thread may have filled the key first; both payloads are equal, the first one stays.
                            m.entry(key).or_insert_with(|| p.clone()).clone()
                        };
                        drop(old);
                        kept
                    } else {
                        if MEMO {
                            if ctx.memo.len() >= MEMO_MAX {
                                ctx.memo.clear();
                            }
                            ctx.memo.insert(key, p.clone());
                        }
                        p
                    };
                    PROF[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let prof_c = prof_t.elapsed().as_nanos() as u64;
                    PROF[2].fetch_add(prof_c, std::sync::atomic::Ordering::Relaxed);
                    PROF_PARTS[0].fetch_add(prof_a, std::sync::atomic::Ordering::Relaxed);
                    PROF_PARTS[1].fetch_add(prof_b - prof_a, std::sync::atomic::Ordering::Relaxed);
                    PROF_PARTS[2].fetch_add(prof_c - prof_b, std::sync::atomic::Ordering::Relaxed);
                    filled
                }
            };
            self.path_p1 = p1_cv;
            self.path_p2 = p2_cv;
            self.path_grid = Some(grid.clone());
            self.snap_valid = false;
        }
        if self.payload.run_end.len() == 0 {
            return T::c(0.0);
        }

        let mid = edge_mid(p1_cv, p2_cv);
        let mut normal_loss = T::c(0.0);
        if SIMD {
            // Sums of scalars in lanes; the derivative of the normal loss is linear in the derivative of the edge normal:
            // d(sum of w (1 - |n.n_i|)) = -(sum of w s n_i) . dn, with s the sign of n.n_i and w constant.
            let (sum_loss, sum_w, sum_bx, sum_by) = self.lane_sums(edge_normal_x.a(), edge_normal_y.a(), mid);
            if sum_w > 1e-9 {
                normal_loss = T::lin(sum_loss / sum_w, edge_normal_x, -sum_bx / sum_w, edge_normal_y, -sum_by / sum_w);
            }
        } else {
            let (total_weighted_dot_loss, total_weight) = self.sums(edge_normal_x, edge_normal_y, mid);
            if total_weight.a() > 1e-9 {
                normal_loss = total_weighted_dot_loss / total_weight;
            }
        }
        if self.w_snap == 0.0 {
            return T::c(self.w_normal) * normal_loss;
        }

        if !(self.snap_valid && near(p1_cv, p2_cv, self.snap_p1, self.snap_p2, CACHE_RADIUS_SNAP)) {
            let pl = &*self.payload;
            let mut payload = NO_SNAP;
            let mut closest_dist_norm = f32::MAX;
            for path_idx in 0..pl.run_end.len() {
                let path = pl.run(path_idx);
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
            self.snap = payload;
            self.snap_p1 = p1_cv;
            self.snap_p2 = p2_cv;
            self.snap_valid = true;
        }

        let snap = self.snap;
        let snapping_loss = if snap.best_path_idx != -1 {
            let best = self.payload.run(snap.best_path_idx as usize);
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

    /// The geometry of `operator()` up to the 2-D edge: the points A and E in the plane, and the point Bn.
    /// Returns None for the early returns with residual 0.
    #[inline(always)]
    fn edge<'a, T: Real>(&self, p: &'a [[T; 3]; 4]) -> Option<([T; 2], [T; 2], &'a [T; 3])> {
        let (pa, pb1, pb2, pc) = (&p[0], &p[1], &p[2], &p[3]);
        let normal_axis = (2 - self.plane_idx) as usize;
        let a_coord = pa[normal_axis];
        let b1_rel = pb1[normal_axis] - a_coord;
        let b2_rel = pb2[normal_axis] - a_coord;
        let c_rel = pc[normal_axis] - a_coord;
        if (b1_rel.a() > 0.0 && b2_rel.a() > 0.0 && c_rel.a() > 0.0) || (b1_rel.a() < 0.0 && b2_rel.a() < 0.0 && c_rel.a() < 0.0) {
            return None;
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
        let (pbn, bn_rel) = bn?;
        let denominator = bn_rel - c_rel;
        if denominator.abs().a() < 1e-9 {
            return None;
        }
        let t = -c_rel / denominator;
        let pe = [pc[0] + t * (pbn[0] - pc[0]), pc[1] + t * (pbn[1] - pc[1]), pc[2] + t * (pbn[2] - pc[2])];
        let (pa_2d, pe_2d) = match self.plane_idx {
            0 => ([pa[0], pa[1]], [pe[0], pe[1]]),
            1 => ([pa[0], pa[2]], [pe[0], pe[2]]),
            _ => ([pa[1], pa[2]], [pe[1], pe[2]]),
        };
        Some((pa_2d, pe_2d, pbn))
    }

    /// The slice for the point A, or None for the early returns.
    #[inline(always)]
    fn slice(&mut self, vol: &NormalGridVolume, a: [f64; 3]) -> Option<Arc<GridStore>> {
        let query_point = [a[0] as f32, a[1] as f32, a[2] as f32];
        if self.z_min != -1 && query_point[2] < self.z_min as f32 {
            return None;
        }
        if self.z_max != -1 && query_point[2] > self.z_max as f32 {
            return None;
        }
        if MEMO {
            let idx = vol.nearest_slice_index(query_point, self.plane_idx)?;
            match &self.last_slice {
                Some((i, g)) if *i == idx => g.clone(),
                _ => {
                    let g = vol.get_grid(self.plane_idx, idx);
                    self.last_slice = Some((idx, g.clone()));
                    g
                }
            }
        } else {
            vol.query_nearest(query_point, self.plane_idx)
        }
    }

    /// The angular weight, or None when the three points are in one line.
    #[inline(always)]
    fn angle_weight(&self, a: [f64; 3], bn: [f64; 3], c: [f64; 3]) -> Option<f64> {
        let v1 = [bn[0] - a[0], bn[1] - a[1], bn[2] - a[2]];
        let v2 = [bn[0] - c[0], bn[1] - c[1], bn[2] - c[2]];
        let mut cross = [v1[1] * v2[2] - v1[2] * v2[1], v1[2] * v2[0] - v1[0] * v2[2], v1[0] * v2[1] - v1[1] * v2[0]];
        let cross_len_sq = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
        let cross_len = cross_len_sq.sqrt();
        if cross_len_sq < 1e-18 {
            return None;
        }
        cross[0] /= cross_len;
        cross[1] /= cross_len;
        cross[2] /= cross_len;
        let w_x = 1.0 - cross[0] * cross[0];
        let w_y = 1.0 - cross[1] * cross[1];
        let w_z = 1.0 - cross[2] * cross[2];
        Some(match self.plane_idx {
            0 => 0.5 * w_z,
            1 => 0.5 * w_y,
            _ => 0.5 * w_x,
        })
    }

    /// `operator()` with the same scalar type for the whole computation (steps 0 to 2).
    #[inline(always)]
    fn eval_t<T: Lin>(&mut self, ctx: &mut Ctx, vol: &NormalGridVolume, p: &[[T; 3]; 4]) -> T {
        let zero = T::c(0.0);
        let (pa_2d, pe_2d, pbn) = match self.edge(p) {
            Some(v) => v,
            None => return zero,
        };
        let a = [p[0][0].a(), p[0][1].a(), p[0][2].a()];
        let grid = match self.slice(vol, a) {
            Some(g) => g,
            None => return zero,
        };
        let loss = if self.invert_dir { self.snapping_loss(ctx, pe_2d, pa_2d, &grid) } else { self.snapping_loss(ctx, pa_2d, pe_2d, &grid) };
        let bn = [pbn[0].a(), pbn[1].a(), pbn[2].a()];
        let c = [p[3][0].a(), p[3][1].a(), p[3][2].a()];
        match self.angle_weight(a, bn, c) {
            Some(w) => loss * T::c(w),
            None => zero,
        }
    }

    /// Step 2b: the loss differentiated in the 4 coordinates of the 2-D edge, then the chain rule to the 12 inputs.
    #[inline(always)]
    fn eval_reduced(&mut self, ctx: &mut Ctx, vol: &NormalGridVolume, p: &[[DualN<12>; 3]; 4]) -> DualN<12> {
        let zero = DualN::<12>::c(0.0);
        let (pa_2d, pe_2d, pbn) = match self.edge(p) {
            Some(v) => v,
            None => return zero,
        };
        let a = [p[0][0].a, p[0][1].a, p[0][2].a];
        let grid = match self.slice(vol, a) {
            Some(g) => g,
            None => return zero,
        };
        let (q1, q2) = if self.invert_dir { (pe_2d, pa_2d) } else { (pa_2d, pe_2d) };
        let i1 = [DualN::<4>::var(q1[0].a, 0), DualN::<4>::var(q1[1].a, 1)];
        let i2 = [DualN::<4>::var(q2[0].a, 2), DualN::<4>::var(q2[1].a, 3)];
        let loss4 = self.snapping_loss(ctx, i1, i2, &grid);
        let bn = [pbn[0].a, pbn[1].a, pbn[2].a];
        let c = [p[3][0].a, p[3][1].a, p[3][2].a];
        let w = match self.angle_weight(a, bn, c) {
            Some(w) => w,
            None => return zero,
        };
        let g = loss4.v;
        let mut v = [0.0f64; 12];
        for i in 0..12 {
            v[i] = (((g[0] * q1[0].v[i] + g[1] * q1[1].v[i]) + g[2] * q2[0].v[i]) + g[3] * q2[1].v[i]) * w;
        }
        DualN { a: loss4.a * w, v }
    }
}

impl<const SOA: bool, const MEMO: bool, const RED: bool, const SIMD: bool> Kernel for FastKernel<SOA, MEMO, RED, SIMD> {
    type Ctx = Ctx;
    fn ctx() -> Ctx {
        Ctx { memo: HashMap::new(), shared: false, scratch: Payload::new(), memo_hits: 0, memo_misses: 0 }
    }
    fn new(o: &Obj) -> Self {
        thread_local! {
            static EMPTY: Arc<Payload> = Arc::new(Payload::new());
        }
        FastKernel {
            plane_idx: o.plane,
            w_normal: o.w_normal,
            w_snap: o.w_snap,
            direction_aware: o.direction_aware,
            z_min: o.z_min,
            z_max: o.z_max,
            invert_dir: o.invert_dir,
            path_p1: (-1.0, -1.0),
            path_p2: (-1.0, -1.0),
            path_grid: None,
            payload: EMPTY.with(|e| e.clone()),
            snap_p1: (-1.0, -1.0),
            snap_p2: (-1.0, -1.0),
            snap_valid: false,
            snap: NO_SNAP,
            last_slice: None,
        }
    }
    fn eval(&mut self, ctx: &mut Ctx, vol: &NormalGridVolume, x: &[f64; 12], want_jac: bool) -> (bool, f64, [f64; 12]) {
        if !want_jac {
            let p = [[x[0], x[1], x[2]], [x[3], x[4], x[5]], [x[6], x[7], x[8]], [x[9], x[10], x[11]]];
            (true, self.eval_t::<f64>(ctx, vol, &p), [0.0; 12])
        } else {
            let v = |k: usize| DualN::<12>::var(x[k], k);
            let p = [[v(0), v(1), v(2)], [v(3), v(4), v(5)], [v(6), v(7), v(8)], [v(9), v(10), v(11)]];
            let r = if RED { self.eval_reduced(ctx, vol, &p) } else { self.eval_t::<DualN<12>>(ctx, vol, &p) };
            (true, r.a, r.v)
        }
    }
}

pub type Step1 = FastKernel<false, false, false, false>;
pub type Step2 = FastKernel<true, true, false, false>;
pub type Step2b = FastKernel<true, true, true, false>;
pub type Step3 = FastKernel<true, true, true, true>;

#[cfg(test)]
mod payload_size {
    #[test]
    fn sizes() {
        println!("size_of Payload = {} bytes", std::mem::size_of::<super::Payload>());
    }
}
