//! The least-squares problem of one local solve: a window of the work grid, its loss terms (built in the order of
//! `add_missing_losses` / `add_losses` of GrowPatch.cpp), and the evaluation of residuals and Jacobians.

use crate::losses::{dist_loss, sdir_loss, seed, straight_loss};
use ncp::fast::{Ctx, DualN};
use ncp::grid::NormalGridVolume;
use ncp::harness::{Kernel, Obj};

pub const STATE_LOC_VALID: u8 = 1;
pub const STATE_PROCESSING: u8 = 2;
pub const STATE_COORD_VALID: u8 = 4;

#[inline]
pub fn coord_valid(s: u8) -> bool {
    s & (STATE_COORD_VALID | STATE_LOC_VALID) != 0
}

/// Loss weights (`LossSettings` defaults) and limits.
#[derive(Clone)]
pub struct Settings {
    pub w_dist: f32,
    pub w_straight: f32,
    pub w_snap: f32,
    pub w_normal: f32,
    pub w_sdir: f32,
    pub unit: f32,
    pub z_min: i32,
    pub z_max: i32,
    pub y_min: i32,
    pub y_max: i32,
    pub x_min: i32,
    pub x_max: i32,
}

/// A copy of a rectangle of the work grid: points and state. Cell (y, x) of the grid is (y - y0, x - x0) here.
pub struct Window {
    pub y0: i32,
    pub x0: i32,
    pub h: i32,
    pub w: i32,
    pub rows: i32, // size of the whole work grid
    pub cols: i32,
    pub pts: Vec<[f64; 3]>,
    pub state: Vec<u8>,
}

impl Window {
    #[inline]
    pub fn idx(&self, y: i32, x: i32) -> usize {
        ((y - self.y0) * self.w + (x - self.x0)) as usize
    }
    #[inline]
    pub fn inside(&self, y: i32, x: i32) -> bool {
        y >= self.y0 && y < self.y0 + self.h && x >= self.x0 && x < self.x0 + self.w
    }
    #[inline]
    fn valid(&self, y: i32, x: i32) -> bool {
        self.inside(y, x) && coord_valid(self.state[self.idx(y, x)])
    }
    #[inline]
    fn pt_valid(&self, i: usize) -> bool {
        self.pts[i][0] != -1.0
    }
}

pub enum Term<K> {
    Dist { a: usize, b: usize, d: f64, w: f64 },
    Straight { a: usize, b: usize, c: usize, w: f32 },
    Sdir { p: usize, pu: usize, pv: usize, unit: f64, w: f64 },
    Normal { k: K, p: [usize; 4] },
}

pub struct Problem<K> {
    pub terms: Vec<Term<K>>,
    status: Vec<u16>,
}

fn norm3(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    ((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]) + (b[2] - a[2]) * (b[2] - a[2])).sqrt()
}

/// `lower_p`: the cell that keeps the status bit of a pair.
fn lower_p(p: (i32, i32), off: (i32, i32)) -> (i32, i32) {
    if off.0 == 0 {
        if off.1 < 0 {
            (p.0 + off.0, p.1 + off.1)
        } else {
            p
        }
    } else if off.0 < 0 {
        (p.0 + off.0, p.1 + off.1)
    } else {
        p
    }
}

const STRAIGHT: [(u16, (i32, i32), (i32, i32), (i32, i32)); 12] = [
    (0, (0, -2), (0, -1), (0, 0)),
    (0, (0, -1), (0, 0), (0, 1)),
    (0, (0, 0), (0, 1), (0, 2)),
    (1, (-2, 0), (-1, 0), (0, 0)),
    (1, (-1, 0), (0, 0), (1, 0)),
    (1, (0, 0), (1, 0), (2, 0)),
    (12, (-2, -2), (-1, -1), (0, 0)),
    (12, (-1, -1), (0, 0), (1, 1)),
    (12, (0, 0), (1, 1), (2, 2)),
    (13, (-2, 2), (-1, 1), (0, 0)),
    (13, (-1, 1), (0, 0), (1, -1)),
    (13, (0, 0), (1, -1), (2, -2)),
];

impl<K: Kernel<Ctx = Ctx>> Problem<K> {
    pub fn new(win: &Window) -> Self {
        Problem { terms: Vec::new(), status: vec![0; win.pts.len()] }
    }

    fn gen_straight(&mut self, win: &Window, p: (i32, i32), o1: (i32, i32), o2: (i32, i32), o3: (i32, i32), s: &Settings) -> bool {
        let q = [(p.0 + o1.0, p.1 + o1.1), (p.0 + o2.0, p.1 + o2.1), (p.0 + o3.0, p.1 + o3.1)];
        for c in q {
            if !win.valid(c.0, c.1) {
                return false;
            }
        }
        let i = [win.idx(q[0].0, q[0].1), win.idx(q[1].0, q[1].1), win.idx(q[2].0, q[2].1)];
        if !win.pt_valid(i[0]) || !win.pt_valid(i[1]) || !win.pt_valid(i[2]) {
            return false;
        }
        if norm3(&win.pts[i[0]], &win.pts[i[1]]) < 1e-6 || norm3(&win.pts[i[1]], &win.pts[i[2]]) < 1e-6 {
            return false;
        }
        self.terms.push(Term::Straight { a: i[0], b: i[1], c: i[2], w: s.w_straight });
        true
    }

    fn gen_dist(&mut self, win: &Window, p: (i32, i32), off: (i32, i32), s: &Settings) -> bool {
        let q = (p.0 + off.0, p.1 + off.1);
        if !win.valid(p.0, p.1) || !win.valid(q.0, q.1) {
            return false;
        }
        let (a, b) = (win.idx(p.0, p.1), win.idx(q.0, q.1));
        if win.pts[a][0] == -1.0 || win.pts[b][0] == -1.0 {
            return false;
        }
        // DistLoss(float d, float w): unit * |off| as a float.
        let d = (s.unit as f64 * ((off.0 * off.0 + off.1 * off.1) as f64).sqrt()) as f32;
        self.terms.push(Term::Dist { a, b, d: d as f64, w: s.w_dist as f64 });
        true
    }

    fn gen_sdir(&mut self, win: &Window, p: (i32, i32), s: &Settings) -> bool {
        if p.0 < 0 || p.1 < 0 || p.0 >= win.rows - 1 || p.1 >= win.cols - 1 {
            return false;
        }
        let (pu, pv) = ((p.0, p.1 + 1), (p.0 + 1, p.1));
        if !win.valid(p.0, p.1) || !win.valid(pu.0, pu.1) || !win.valid(pv.0, pv.1) {
            return false;
        }
        let (i, iu, iv) = (win.idx(p.0, p.1), win.idx(pu.0, pu.1), win.idx(pv.0, pv.1));
        if !win.pt_valid(i) || !win.pt_valid(iu) || !win.pt_valid(iv) {
            return false;
        }
        if norm3(&win.pts[i], &win.pts[iu]) < 1e-6 || norm3(&win.pts[i], &win.pts[iv]) < 1e-6 {
            return false;
        }
        if s.w_sdir <= 0.0 {
            return false;
        }
        self.terms.push(Term::Sdir { p: i, pu: iu, pv: iv, unit: s.unit as f64, w: s.w_sdir as f64 });
        true
    }

    fn gen_normal(&mut self, win: &Window, p: (i32, i32), s: &Settings) -> bool {
        let br = (p.0 + 1, p.1 + 1);
        if !win.valid(p.0, p.1) || !win.valid(p.0, br.1) || !win.valid(br.0, p.1) || !win.valid(br.0, br.1) {
            return false;
        }
        let a = win.idx(p.0, p.1);
        let b1 = win.idx(p.0, p.1 + 1); // top right
        let b2 = win.idx(p.0 + 1, p.1); // bottom left
        let c = win.idx(br.0, br.1);
        if !win.pt_valid(a) || !win.pt_valid(b1) || !win.pt_valid(b2) || !win.pt_valid(c) {
            return false;
        }
        for plane in 0..3 {
            let o = Obj { plane, w_normal: s.w_normal as f64, w_snap: s.w_snap as f64, direction_aware: false, z_min: s.z_min, z_max: s.z_max, invert_dir: false };
            self.terms.push(Term::Normal { k: K::new(&o), p: [a, b1, b2, c] });
            self.terms.push(Term::Normal { k: K::new(&o), p: [c, b2, b1, a] });
            self.terms.push(Term::Normal { k: K::new(&o), p: [b1, c, a, b2] });
            self.terms.push(Term::Normal { k: K::new(&o), p: [b2, a, c, b1] });
        }
        true
    }

    #[inline]
    fn has(&self, win: &Window, bit: u16, key: (i32, i32)) -> bool {
        self.status[win.idx(key.0, key.1)] & (1 << bit) != 0
    }
    #[inline]
    fn set(&mut self, win: &Window, bit: u16, key: (i32, i32)) {
        let i = win.idx(key.0, key.1);
        self.status[i] |= 1 << bit;
    }

    /// `add_missing_losses` for the vertex `p`: every term around `p` that the problem does not hold yet.
    pub fn add_missing(&mut self, win: &Window, p: (i32, i32), s: &Settings) {
        for (bit, o1, o2, o3) in STRAIGHT {
            let key = (p.0 + o2.0, p.1 + o2.1);
            if !self.has(win, bit, key) && self.gen_straight(win, p, o1, o2, o3, s) {
                self.set(win, bit, key);
            }
        }
        for (bit, off) in [(2u16, (0, -1)), (2, (0, 1)), (3, (-1, 0)), (3, (1, 0)), (4, (1, -1)), (4, (-1, 1)), (5, (1, 1)), (5, (-1, -1))] {
            let key = lower_p(p, off);
            if !self.has(win, bit, key) && self.gen_dist(win, p, off, s) {
                self.set(win, bit, key);
            }
        }
        for q in [p, (p.0 - 1, p.1), (p.0, p.1 - 1)] {
            if !self.has(win, 6, q) && self.gen_sdir(win, q, s) {
                self.set(win, 6, q);
            }
        }
        for q in [p, (p.0 - 1, p.1 - 1), (p.0, p.1 - 1), (p.0 - 1, p.1)] {
            if !self.has(win, 10, q) && self.gen_normal(win, q, s) {
                self.set(win, 10, q);
            }
        }
    }

    /// `add_losses` with the flags LOSS_DIST | LOSS_STRAIGHT (the one-point solve of a candidate): not keyed.
    pub fn add_dist_straight(&mut self, win: &Window, p: (i32, i32), s: &Settings) {
        for (_, o1, o2, o3) in STRAIGHT {
            self.gen_straight(win, p, o1, o2, o3, s);
        }
        for off in [(0, -1), (0, 1), (-1, 0), (1, 0), (1, -1), (-1, 1), (1, 1), (-1, -1)] {
            self.gen_dist(win, p, off, s);
        }
    }
}

/// One row of the Jacobian: a residual and its derivative with respect to up to four vertices (window indices).
#[derive(Clone, Copy)]
pub struct Row {
    pub r: f64,
    pub n: u8,
    pub p: [u32; 4],
    pub j: [[f64; 3]; 4],
    /// Cauchy-corrected: the cost of the row is 0.5 * rho, not 0.5 * r².
    pub rho: f64,
}

/// Evaluates one term at the points `pts`. With `want_jac` false only `r` and `rho` are filled.
#[inline]
pub fn eval_term<K: Kernel<Ctx = Ctx>>(t: &mut Term<K>, pts: &[[f64; 3]], ctx: &mut Ctx, vol: &NormalGridVolume, want_jac: bool) -> Row {
    let mut row = Row { r: 0.0, n: 0, p: [0; 4], j: [[0.0; 3]; 4], rho: 0.0 };
    match t {
        Term::Dist { a, b, d, w } => {
            row.n = 2;
            row.p = [*a as u32, *b as u32, 0, 0];
            if want_jac {
                let r = dist_loss::<DualN<6>>(&seed(&pts[*a], 0), &seed(&pts[*b], 1), *d, *w);
                row.r = r.a;
                row.j[0] = [r.v[0], r.v[1], r.v[2]];
                row.j[1] = [r.v[3], r.v[4], r.v[5]];
            } else {
                row.r = dist_loss::<f64>(&pts[*a], &pts[*b], *d, *w);
            }
            row.rho = row.r * row.r;
        }
        Term::Straight { a, b, c, w } => {
            row.n = 3;
            row.p = [*a as u32, *b as u32, *c as u32, 0];
            if want_jac {
                let r = straight_loss::<DualN<9>>(&seed(&pts[*a], 0), &seed(&pts[*b], 1), &seed(&pts[*c], 2), *w);
                row.r = r.a;
                for i in 0..3 {
                    row.j[i] = [r.v[3 * i], r.v[3 * i + 1], r.v[3 * i + 2]];
                }
            } else {
                row.r = straight_loss::<f64>(&pts[*a], &pts[*b], &pts[*c], *w);
            }
            row.rho = row.r * row.r;
        }
        Term::Sdir { p, pu, pv, unit, w } => {
            row.n = 3;
            row.p = [*p as u32, *pu as u32, *pv as u32, 0];
            if want_jac {
                let r = sdir_loss::<DualN<9>>(&seed(&pts[*p], 0), &seed(&pts[*pu], 1), &seed(&pts[*pv], 2), *unit, *w, 1e-8, 1e-2);
                row.r = r.a;
                for i in 0..3 {
                    row.j[i] = [r.v[3 * i], r.v[3 * i + 1], r.v[3 * i + 2]];
                }
            } else {
                row.r = sdir_loss::<f64>(&pts[*p], &pts[*pu], &pts[*pv], *unit, *w, 1e-8, 1e-2);
            }
            // CauchyLoss(1.0) as the Ceres corrector applies it: rho = log(1 + s), rho' = 1 / (1 + s), rho'' < 0, so the
            // residual and its Jacobian are scaled by sqrt(rho').
            let s = row.r * row.r;
            let sum = 1.0 + s;
            let inv = 1.0 / sum;
            row.rho = sum.ln();
            let sqrt_rho1 = inv.max(f64::MIN_POSITIVE).sqrt();
            row.r *= sqrt_rho1;
            for i in 0..3 {
                for k in 0..3 {
                    row.j[i][k] *= sqrt_rho1;
                }
            }
        }
        Term::Normal { k, p } => {
            row.n = 4;
            row.p = [p[0] as u32, p[1] as u32, p[2] as u32, p[3] as u32];
            let mut x = [0.0f64; 12];
            for i in 0..4 {
                x[3 * i..3 * i + 3].copy_from_slice(&pts[p[i]]);
            }
            let (_, r, j) = k.eval(ctx, vol, &x, want_jac);
            row.r = r;
            if want_jac {
                for i in 0..4 {
                    row.j[i] = [j[3 * i], j[3 * i + 1], j[3 * i + 2]];
                }
            }
            row.rho = r * r;
        }
    }
    row
}
