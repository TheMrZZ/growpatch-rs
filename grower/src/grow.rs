//! The grower: work grid, seed, generation loop, in the order of `tracer()` of GrowPatch.cpp (seed mode, normal grid).

use crate::lm::{self, Summary};
use crate::problem::{coord_valid, Problem, Settings, Term, Window, STATE_COORD_VALID, STATE_LOC_VALID, STATE_PROCESSING};
use ncp::fast::Ctx;
use ncp::grid::NormalGridVolume;
use ncp::harness::Kernel;
use rayon::prelude::*;
use std::io::Write;

/// `std::mt19937` and `std::uniform_real_distribution<double>` as libstdc++ and libc++ implement them
/// (two 32-bit draws per double), for the compatibility mode of gate 1.
pub struct Mt19937 {
    s: [u32; 624],
    i: usize,
}

impl Mt19937 {
    pub fn new(seed: u32) -> Self {
        let mut s = [0u32; 624];
        s[0] = seed;
        for i in 1..624 {
            s[i] = 1812433253u32.wrapping_mul(s[i - 1] ^ (s[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Mt19937 { s, i: 624 }
    }
    fn next_u32(&mut self) -> u32 {
        if self.i >= 624 {
            for k in 0..624 {
                let y = (self.s[k] & 0x8000_0000) | (self.s[(k + 1) % 624] & 0x7fff_ffff);
                let mut v = self.s[(k + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.s[k] = v;
            }
            self.i = 0;
        }
        let mut y = self.s[self.i];
        self.i += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }
    /// `uniform_real_distribution<double>(a, b)(rng)`.
    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        let r = 4294967296.0f64;
        let lo = self.next_u32() as f64;
        let hi = self.next_u32() as f64;
        let mut u = (lo + hi * r) / (r * r);
        if u >= 1.0 {
            u = 1.0 - f64::EPSILON / 2.0;
        }
        (b - a) * u + a
    }
}

pub struct Grid {
    pub w: i32,
    pub h: i32,
    pub pts: Vec<[f64; 3]>,
    pub state: Vec<u8>,
    pub gen: Vec<u16>,
}

impl Grid {
    #[inline]
    pub fn idx(&self, y: i32, x: i32) -> usize {
        (y * self.w + x) as usize
    }
    fn window(&self, cy: i32, cx: i32, half: i32) -> Window {
        let y0 = (cy - half).max(0);
        let x0 = (cx - half).max(0);
        let y1 = (cy + half).min(self.h - 1);
        let x1 = (cx + half).min(self.w - 1);
        let (wh, ww) = (y1 - y0 + 1, x1 - x0 + 1);
        let mut pts = Vec::with_capacity((wh * ww) as usize);
        let mut state = Vec::with_capacity((wh * ww) as usize);
        for y in y0..=y1 {
            let a = self.idx(y, x0);
            pts.extend_from_slice(&self.pts[a..a + ww as usize]);
            state.extend_from_slice(&self.state[a..a + ww as usize]);
        }
        Window { y0, x0, h: wh, w: ww, rows: self.h, cols: self.w, pts, state }
    }
}

/// The result of one solve: the moved vertices (grid cell, new point) and the solver summary.
pub struct SolveResult {
    pub moved: Vec<(usize, [f64; 3])>,
    pub summary: Summary,
}

#[inline]
fn within(cy: i32, cx: i32, y: i32, x: i32, radius: i32) -> bool {
    (((cy - y) * (cy - y) + (cx - x) * (cx - x)) as f64).sqrt() <= radius as f64
}

fn finish<K: Kernel<Ctx = Ctx> + Send>(mut win: Window, mut prob: Problem<K>, cy: i32, cx: i32, radius: i32, opt: &lm::Options, ctx: &mut Ctx, vol: &NormalGridVolume, only: Option<(i32, i32)>) -> SolveResult {
    // The free vertices: every vertex of a term that lies within the radius (or the one candidate), row by row.
    let mut used = vec![false; win.pts.len()];
    for t in &prob.terms {
        match t {
            Term::Dist { a, b, .. } => {
                used[*a] = true;
                used[*b] = true;
            }
            Term::Straight { a, b, c, .. } => {
                used[*a] = true;
                used[*b] = true;
                used[*c] = true;
            }
            Term::Sdir { p, pu, pv, .. } => {
                used[*p] = true;
                used[*pu] = true;
                used[*pv] = true;
            }
            Term::Normal { p, .. } => {
                for i in p {
                    used[*i] = true;
                }
            }
        }
    }
    let mut free = Vec::new();
    for y in win.y0..win.y0 + win.h {
        for x in win.x0..win.x0 + win.w {
            let i = win.idx(y, x);
            if !used[i] {
                continue;
            }
            let is_free = match only {
                Some(p) => (y, x) == p,
                None => within(cy, cx, y, x, radius),
            };
            if is_free {
                free.push(i);
            }
        }
    }
    let summary = lm::solve(&mut win, &mut prob, &free, opt, ctx, vol);
    let moved = free
        .iter()
        .map(|&i| {
            let y = win.y0 + (i as i32) / win.w;
            let x = win.x0 + (i as i32) % win.w;
            ((y * win.cols + x) as usize, win.pts[i])
        })
        .collect();
    SolveResult { moved, summary }
}

/// TEST ONLY state files: lines "y x X Y Z" for every valid vertex.
pub fn write_state(grid: &Grid, path: &str, moved: &[(usize, [f64; 3])]) {
    let mut pts = grid.pts.clone();
    for (i, p) in moved {
        pts[*i] = *p;
    }
    let mut out = String::new();
    for y in 0..grid.h {
        for x in 0..grid.w {
            let i = grid.idx(y, x);
            if grid.state[i] & STATE_LOC_VALID != 0 {
                out.push_str(&format!("{} {} {:.17e} {:.17e} {:.17e}\n", y, x, pts[i][0], pts[i][1], pts[i][2]));
            }
        }
    }
    std::fs::write(path, out).unwrap();
}
pub fn read_state(path: &str) -> Vec<(i32, i32, [f64; 3])> {
    std::fs::read_to_string(path).expect("state file").lines().filter(|l| !l.trim().is_empty()).map(|l| {
        let f: Vec<f64> = l.split_whitespace().map(|v| v.parse().unwrap()).collect();
        (f[0] as i32, f[1] as i32, [f[2], f[3], f[4]])
    }).collect()
}

/// TEST ONLY: the cost of each term type (0.5 * rho, fresh terms, one evaluation) of the local problem at a state.
pub fn term_costs<K: Kernel<Ctx = Ctx> + Send>(grid: &Grid, cy: i32, cx: i32, radius: i32, s: &Settings, vol: &NormalGridVolume) -> ([f64; 4], [usize; 4]) {
    let mut ctx = K::ctx();
    let win = grid.window(cy, cx, radius + 3);
    let mut prob: Problem<K> = Problem::new(&win);
    for oy in (cy - radius).max(2)..=(cy + radius).min(grid.h - 3) {
        for ox in (cx - radius).max(2)..=(cx + radius).min(grid.w - 3) {
            if within(cy, cx, oy, ox, radius) {
                prob.add_missing(&win, (oy, ox), s);
            }
        }
    }
    let (mut c, mut n) = ([0.0; 4], [0usize; 4]);
    for t in prob.terms.iter_mut() {
        let k = match t {
            Term::Dist { .. } => 0,
            Term::Straight { .. } => 1,
            Term::Sdir { .. } => 2,
            Term::Normal { .. } => 3,
        };
        c[k] += 0.5 * crate::problem::eval_term(t, &win.pts, &mut ctx, vol, false).rho;
        n[k] += 1;
    }
    (c, n)
}

static SOLVE_COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `local_optimization(radius, p)`: all terms around the vertices within `radius` of `p`; those vertices move.
/// TEST ONLY: GR_DIAG_SOLVE=<k> GR_DIAG_OUT=<prefix> [GR_INJECT=<state file>] as the C++ hook GP_DIAG_SOLVE.
pub fn local_solve<K: Kernel<Ctx = Ctx> + Send>(grid: &Grid, cy: i32, cx: i32, radius: i32, s: &Settings, ctx: &mut Ctx, vol: &NormalGridVolume) -> SolveResult {
    static DIAG: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let diag = *DIAG.get_or_init(|| std::env::var("GR_DIAG_SOLVE").ok().and_then(|v| v.parse::<usize>().ok()));
    if diag.is_none() {
        return local_solve_inner::<K>(grid, cy, cx, radius, s, ctx, vol);
    }
    let k = SOLVE_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if diag == Some(k) {
        let pre = std::env::var("GR_DIAG_OUT").expect("GR_DIAG_OUT");
        let mut g = Grid { w: grid.w, h: grid.h, pts: grid.pts.clone(), state: grid.state.clone(), gen: grid.gen.clone() };
        if let Ok(inj) = std::env::var("GR_INJECT") {
            for (y, x, p) in read_state(&inj) {
                let i = g.idx(y, x);
                g.pts[i] = p;
            }
        }
        write_state(&g, &format!("{pre}.before.state"), &[]);
        *lm::ITER_LOG.lock().unwrap() = Some(Vec::new());
        lm::ITER_LOG_ON.store(true, std::sync::atomic::Ordering::Relaxed);
        let r = local_solve_inner::<K>(&g, cy, cx, radius, s, ctx, vol);
        lm::ITER_LOG_ON.store(false, std::sync::atomic::Ordering::Relaxed);
        let lines = lm::ITER_LOG.lock().unwrap().take().unwrap();
        std::fs::write(format!("{pre}.iters"), format!("# radius {} at {} {}; final {:.17e}; residual blocks {}\n# iter cost cost_change step_norm relative_decrease radius ok gradient_max\n{}\n", radius, cy, cx, r.summary.final_cost, r.summary.residual_blocks, lines.join("\n"))).unwrap();
        write_state(&g, &format!("{pre}.after.state"), &r.moved);
        return r;
    }
    local_solve_inner::<K>(grid, cy, cx, radius, s, ctx, vol)
}

/// Time and count per solve class (radius 1, 3, 8, other, one-point), in nanoseconds; summed over threads.
pub static STATS: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];
/// Rounds: number of rounds and items for the candidates (0, 1) and the radius-8 solves (2, 3).
pub static ROUNDS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
fn stat(class: usize, t0: std::time::Instant) {
    STATS[2 * class].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    STATS[2 * class + 1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

fn local_solve_inner<K: Kernel<Ctx = Ctx> + Send>(grid: &Grid, cy: i32, cx: i32, radius: i32, s: &Settings, ctx: &mut Ctx, vol: &NormalGridVolume) -> SolveResult {
    let t0 = std::time::Instant::now();
    let r = local_solve_timed::<K>(grid, cy, cx, radius, s, ctx, vol);
    stat(match radius { 1 => 0, 3 => 1, 8 => 2, _ => 3 }, t0);
    r
}

fn local_solve_timed<K: Kernel<Ctx = Ctx> + Send>(grid: &Grid, cy: i32, cx: i32, radius: i32, s: &Settings, ctx: &mut Ctx, vol: &NormalGridVolume) -> SolveResult {
    local_solve_win::<K>(grid.window(cy, cx, radius + 3), cy, cx, radius, s, ctx, vol)
}

/// The local solve on a copied window (half size radius + 3) of the grid.
/// TEST ONLY: time inside the local solves, in ns, summed over threads: problem build, first evaluation, the rest.
pub static SPLIT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn local_solve_win<K: Kernel<Ctx = Ctx> + Send>(win: Window, cy: i32, cx: i32, radius: i32, s: &Settings, ctx: &mut Ctx, vol: &NormalGridVolume) -> SolveResult {
    lm::SOLVE_CLASS.with(|c| c.set(match radius { 1 => 1, 3 => 2, _ => 3 }));
    let tb = std::time::Instant::now();
    let mut prob: Problem<K> = Problem::new(&win);
    for oy in (cy - radius).max(2)..=(cy + radius).min(win.rows - 3) {
        for ox in (cx - radius).max(2)..=(cx + radius).min(win.cols - 3) {
            if within(cy, cx, oy, ox, radius) {
                prob.add_missing(&win, (oy, ox), s);
            }
        }
    }
    SPLIT[0].fetch_add(tb.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    let ts = std::time::Instant::now();
    let f0 = lm::FIRST_EVAL_NS.with(|c| c.get());
    let r = finish(win, prob, cy, cx, radius, &lm::LOCAL, ctx, vol, None);
    let first = lm::FIRST_EVAL_NS.with(|c| c.get()) - f0;
    SPLIT[1].fetch_add(first, std::sync::atomic::Ordering::Relaxed);
    SPLIT[2].fetch_add(ts.elapsed().as_nanos() as u64 - first, std::sync::atomic::Ordering::Relaxed);
    lm::SOLVE_CLASS.with(|c| c.set(4));
    r
}

/// The one-point solve of a candidate: distance and straight terms, only the candidate moves.
pub fn one_point_solve<K: Kernel<Ctx = Ctx> + Send>(grid: &Grid, py: i32, px: i32, s: &Settings, ctx: &mut Ctx, vol: &NormalGridVolume) -> SolveResult {
    let t0 = std::time::Instant::now();
    let r = one_point_timed::<K>(grid, py, px, s, ctx, vol);
    stat(4, t0);
    r
}

fn one_point_timed<K: Kernel<Ctx = Ctx> + Send>(grid: &Grid, py: i32, px: i32, s: &Settings, ctx: &mut Ctx, vol: &NormalGridVolume) -> SolveResult {
    one_point_win::<K>(grid.window(py, px, 3), py, px, s, ctx, vol)
}

fn one_point_win<K: Kernel<Ctx = Ctx> + Send>(win: Window, py: i32, px: i32, s: &Settings, ctx: &mut Ctx, vol: &NormalGridVolume) -> SolveResult {
    lm::SOLVE_CLASS.with(|c| c.set(0));
    let mut prob: Problem<K> = Problem::new(&win);
    prob.add_dist_straight(&win, (py, px), s);
    let r = finish(win, prob, py, px, 0, &lm::ONE_POINT, ctx, vol, Some((py, px)));
    lm::SOLVE_CLASS.with(|c| c.set(4));
    r
}

/// One solve of a C++ trace: kind ('L' or 'C'), the header fields, the vertices after the solve.
pub struct Event {
    pub kind: char,
    pub head: Vec<f64>,
    pub pts: Vec<(i32, i32, [f64; 3])>,
}

/// Follow mode: every Rust solve starts from the state of the C++ run, and its result is compared with the C++ result.
pub struct Follow {
    pub events: Vec<Event>,
    pub at: usize,
    /// Per solve: kind, radius, max vertex difference, cost Rust, cost C++, iterations Rust, iterations C++.
    pub report: Vec<(char, i32, f64, f64, f64, usize, usize)>,
}

pub fn read_trace(path: &str) -> Vec<Event> {
    let mut ev: Vec<Event> = Vec::new();
    for line in std::fs::read_to_string(path).expect("trace").lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        let num = |i: usize| f[i].parse::<f64>().unwrap();
        match f[0] {
            "L" | "C" => ev.push(Event { kind: f[0].chars().next().unwrap(), head: (1..f.len()).map(num).collect(), pts: Vec::new() }),
            "P" => ev.last_mut().unwrap().pts.push((num(1) as i32, num(2) as i32, [num(3), num(4), num(5)])),
            _ => {}
        }
    }
    ev
}

pub struct Config {
    /// Round order with rayon (the default of the tool); false = the C++ one-thread order with the C++ random sequence.
    pub rounds: bool,
    pub follow: Option<Follow>,
    pub generations: i32,
    pub settings: Settings,
    pub rng_seed: u32,
    pub trace: Option<std::fs::File>,
}

pub struct Grown {
    pub grid: Grid,
    pub used: (i32, i32, i32, i32), // x, y, width, height
    pub succ: usize,
    pub max_gen: i32,
}

const NEIGHS: [(i32, i32); 8] = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)];

fn commit(grid: &mut Grid, r: &SolveResult) {
    for (i, p) in &r.moved {
        grid.pts[*i] = *p;
    }
}

/// Follow mode after a local solve: compare with the C++ solve, then take the C++ vertices.
fn follow_local(follow: &mut Option<Follow>, grid: &mut Grid, radius: i32, cy: i32, cx: i32, r: &SolveResult) {
    if let Some(fl) = follow {
        let ev = &fl.events[fl.at];
        assert!(ev.kind == 'L' && ev.head[0] as i32 == radius && ev.head[1] as i32 == cy && ev.head[2] as i32 == cx, "trace out of step at event {}", fl.at);
        let mut m = 0.0f64;
        for (y, x, p) in &ev.pts {
            let i = grid.idx(*y, *x);
            for d in 0..3 {
                m = m.max((grid.pts[i][d] - p[d]).abs());
            }
            grid.pts[i] = *p;
        }
        fl.report.push(('L', radius, m, r.summary.final_cost, ev.head[3], r.summary.iterations, ev.head[4] as usize));
        fl.at += 1;
    }
}

fn trace_local(trace: &mut Option<std::fs::File>, grid: &Grid, radius: i32, cy: i32, cx: i32, r: &SolveResult) {
    if let Some(f) = trace {
        writeln!(f, "L {} {} {} {:.17e} {} {} {}", radius, cy, cx, r.summary.final_cost, r.summary.iterations, r.summary.residual_blocks, r.summary.usable as i32).unwrap();
        for oy in (cy - radius).max(2)..=(cy + radius).min(grid.h - 3) {
            for ox in (cx - radius).max(2)..=(cx + radius).min(grid.w - 3) {
                let i = grid.idx(oy, ox);
                if within(cy, cx, oy, ox, radius) && grid.state[i] & STATE_LOC_VALID != 0 {
                    writeln!(f, "P {} {} {:.17e} {:.17e} {:.17e}", oy, ox, grid.pts[i][0], grid.pts[i][1], grid.pts[i][2]).unwrap();
                }
            }
        }
    }
}

thread_local! {
    /// One kernel context per worker thread, kept across rounds (its memo holds only values that are functions of their key).
    static TCTX: std::cell::RefCell<Option<Ctx>> = const { std::cell::RefCell::new(None) };
}
fn with_ctx<K: Kernel<Ctx = Ctx> + Send, R>(f: impl FnOnce(&mut Ctx) -> R) -> R {
    // The context leaves the thread slot while it is in use: a task that this thread takes over inside `f` (work
    // stealing during a parallel evaluation) finds the slot empty and makes its own context.
    let mut ctx = TCTX.with(|c| c.borrow_mut().take()).unwrap_or_else(|| {
        let mut ctx = K::ctx();
        ctx.use_shared_memo();
        ctx
    });
    let r = f(&mut ctx);
    TCTX.with(|c| *c.borrow_mut() = Some(ctx));
    r
}

/// TEST ONLY (GR_R8_LOG): one line per radius-8 solve after a generation.
pub static R8_LOG_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static R8_LOG: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// TEST ONLY (GR_SCHED_LOG): task records (reach, ready, start, end) and phase records (reach, begin, end, items), in ns.
pub static SCHED_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static SCHED_TASKS: std::sync::Mutex<Vec<[u64; 4]>> = std::sync::Mutex::new(Vec::new());
pub static SCHED_PHASES: std::sync::Mutex<Vec<[u64; 4]>> = std::sync::Mutex::new(Vec::new());
static SCHED_T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
pub fn sched_now() -> u64 {
    SCHED_T0.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

/// Runs `work` once for every item, in parallel, with the result of a sequential run in one fixed order.
/// Two items conflict when they are at most `reach` cells apart (Chebyshev): one may write a vertex that the other reads.
/// The fixed order is the tile order: the grid is cut into square tiles of `reach + 1` cells; the order is (tile colour,
/// tile row, tile column, list position), with the colour (row parity, column parity). So the items of one tile keep
/// their list order, each next to the one before, and two tiles of one colour never conflict. An item starts when
/// every conflicting item before it in that order is done, so it sees the writes of exactly those items, as in a
/// sequential run in that order. Returns the order (indices into `list`) and the results in that order. Independent
/// of the thread count.
/// (An order that interleaves single items by colour gives wider parallel work, but its patches agree less well with
/// C++: gate 2 part A failed with it on one workload. See docs/GATES.md, gate 2A.)
fn run_ordered<T: Send>(list: &[(i32, i32)], reach: i32, work: impl Fn((i32, i32)) -> T + Sync) -> (Vec<usize>, Vec<T>) {
    let n = list.len();
    let conflict = |a: (i32, i32), b: (i32, i32)| (a.0 - b.0).abs().max((a.1 - b.1).abs()) <= reach;
    let tile = reach + 1;
    let key = |i: usize| {
        let (ty, tx) = (list[i].0.div_euclid(tile), list[i].1.div_euclid(tile));
        ((ty & 1) * 2 + (tx & 1), ty, tx, i)
    };
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| key(i));
    // Position k of the order: its conflicting predecessors (count) and successors.
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    let waiting: Vec<std::sync::atomic::AtomicUsize> = (0..n).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect();
    for k in 0..n {
        for l in 0..k {
            if conflict(list[order[k]], list[order[l]]) {
                succ[l].push(k);
                waiting[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    let results: Vec<std::sync::Mutex<Option<T>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    struct Dag<'a, T, W> {
        list: &'a [(i32, i32)],
        order: &'a [usize],
        succ: &'a [Vec<usize>],
        waiting: &'a [std::sync::atomic::AtomicUsize],
        results: &'a [std::sync::Mutex<Option<T>>],
        work: &'a W,
        reach: i32,
    }
    fn go<'a, 's, T: Send, W: Fn((i32, i32)) -> T + Sync>(d: &'a Dag<'a, T, W>, s: &rayon::Scope<'s>, k: usize)
    where
        'a: 's,
    {
        let log = SCHED_ON.load(std::sync::atomic::Ordering::Relaxed);
        let ready = if log { sched_now() } else { 0 };
        s.spawn(move |s| {
            let start = if log { sched_now() } else { 0 };
            let r = (d.work)(d.list[d.order[k]]);
            if log {
                SCHED_TASKS.lock().unwrap().push([d.reach as u64, ready, start, sched_now()]);
            }
            *d.results[k].lock().unwrap() = Some(r);
            for &j in &d.succ[k] {
                if d.waiting[j].fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
                    go(d, s, j);
                }
            }
        });
    }
    let dag = Dag { list, order: &order, succ: &succ, waiting: &waiting, results: &results, work: &work, reach };
    let phase_begin = sched_now();
    let ready: Vec<usize> = (0..n).filter(|&k| waiting[k].load(std::sync::atomic::Ordering::Relaxed) == 0).collect();
    rayon::scope(|s| {
        for &k in &ready {
            go(&dag, s, k);
        }
    });
    if SCHED_ON.load(std::sync::atomic::Ordering::Relaxed) {
        SCHED_PHASES.lock().unwrap().push([reach as u64, phase_begin, sched_now(), n as u64]);
    }
    let out = results.into_iter().map(|m| m.into_inner().unwrap().expect("every item ran")).collect();
    (order, out)
}

/// The general form of `run_ordered`: `n` items that are already in their fixed order; `conflict(i, j)` says if two items
/// share a vertex that one of them writes; `kind(i)` is only a label for the time records. An item starts when every
/// conflicting item before it is done. Returns the results in item order. Independent of the thread count.
fn run_dag<T: Send>(n: usize, conflict: impl Fn(usize, usize) -> bool, kind: impl Fn(usize) -> u64 + Sync, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    let waiting: Vec<std::sync::atomic::AtomicUsize> = (0..n).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect();
    for k in 0..n {
        for l in 0..k {
            if conflict(k, l) {
                succ[l].push(k);
                waiting[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    let results: Vec<std::sync::Mutex<Option<T>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
    struct Dag<'a, T, W, Kd> {
        succ: &'a [Vec<usize>],
        waiting: &'a [std::sync::atomic::AtomicUsize],
        results: &'a [std::sync::Mutex<Option<T>>],
        work: &'a W,
        kind: &'a Kd,
    }
    fn go<'a, 's, T: Send, W: Fn(usize) -> T + Sync, Kd: Fn(usize) -> u64 + Sync>(d: &'a Dag<'a, T, W, Kd>, s: &rayon::Scope<'s>, k: usize)
    where
        'a: 's,
    {
        let log = SCHED_ON.load(std::sync::atomic::Ordering::Relaxed);
        let ready = if log { sched_now() } else { 0 };
        s.spawn(move |s| {
            let start = if log { sched_now() } else { 0 };
            let r = (d.work)(k);
            if log {
                SCHED_TASKS.lock().unwrap().push([(d.kind)(k), ready, start, sched_now()]);
            }
            *d.results[k].lock().unwrap() = Some(r);
            for &j in &d.succ[k] {
                if d.waiting[j].fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
                    go(d, s, j);
                }
            }
        });
    }
    let dag = Dag { succ: &succ, waiting: &waiting, results: &results, work: &work, kind: &kind };
    let phase_begin = sched_now();
    let ready: Vec<usize> = (0..n).filter(|&k| waiting[k].load(std::sync::atomic::Ordering::Relaxed) == 0).collect();
    rayon::scope(|s| {
        for &k in &ready {
            go(&dag, s, k);
        }
    });
    if SCHED_ON.load(std::sync::atomic::Ordering::Relaxed) {
        SCHED_PHASES.lock().unwrap().push([0, phase_begin, sched_now(), n as u64]);
    }
    results.into_iter().map(|m| m.into_inner().unwrap().expect("every item ran")).collect()
}

/// The fixed order of `run_ordered` for a list and a reach: indices sorted by (tile colour, tile row, tile column, list position).
fn tile_order(list: &[(i32, i32)], reach: i32) -> Vec<usize> {
    let tile = reach + 1;
    let mut order: Vec<usize> = (0..list.len()).collect();
    order.sort_by_key(|&i| {
        let (ty, tx) = (list[i].0.div_euclid(tile), list[i].1.div_euclid(tile));
        ((ty & 1) * 2 + (tx & 1), ty, tx, i)
    });
    order
}

/// A uniform number in [-0.05, 0.05) from a counter-based hash of (seed, generation, cell, coordinate): no stream, no order.
fn counter_offset(seed: u32, generation: i32, y: i32, x: i32, d: u64) -> f64 {
    let mut z = (seed as u64) << 32 ^ (generation as u64) << 48 ^ ((y as u64) << 24) ^ ((x as u64) << 4) ^ d;
    for _ in 0..2 {
        z = z.wrapping_add(0x9E3779B97F4A7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
    }
    ((z >> 11) as f64 / (1u64 << 53) as f64) * 0.1 - 0.05
}

/// Places one candidate on the shared grid: start point, one-point solve, local solves of radius 1 and 3. Each solve
/// copies its window under the read lock, runs without a lock and writes its result under the write lock.
/// Returns false when the candidate is skipped.
fn place<K: Kernel<Ctx = Ctx> + Send>(lock: &std::sync::RwLock<Grid>, p: (i32, i32), s: &Settings, seed: u32, generation: i32, ctx: &mut Ctx, vol: &NormalGridVolume) -> bool {
    place_decide::<K>(lock, p, s, seed, generation, ctx, vol, |_| {})
}

/// `place` with a call of `decided(placed)` at the moment when it is known if the candidate is placed or skipped
/// (before its solves).
#[allow(clippy::too_many_arguments)]
fn place_decide<K: Kernel<Ctx = Ctx> + Send>(lock: &std::sync::RwLock<Grid>, p: (i32, i32), s: &Settings, seed: u32, generation: i32, ctx: &mut Ctx, vol: &NormalGridVolume, decided: impl FnOnce(bool)) -> bool {
    let init = {
        let grid = lock.read().unwrap();
        let (w, h) = (grid.w, grid.h);
        let pi = grid.idx(p.0, p.1);
        if grid.state[pi] & (STATE_LOC_VALID | STATE_COORD_VALID) != 0 {
            drop(grid);
            decided(false);
            return false;
        }
        let mut ref_count = 0;
        let mut avg = [0.0f64; 3];
        let mut srcs: Vec<(i32, i32)> = Vec::new();
        for oy in (p.0 - 1).max(0)..=(p.0 + 1).min(h - 1) {
            for ox in (p.1 - 1).max(0)..=(p.1 + 1).min(w - 1) {
                let i = grid.idx(oy, ox);
                if grid.state[i] & STATE_LOC_VALID != 0 {
                    ref_count += 1;
                    for d in 0..3 {
                        avg[d] += grid.pts[i][d];
                    }
                    srcs.push((oy, ox));
                }
            }
        }
        let mut best_l = srcs[0];
        let mut best_ref_l = -1;
        for &l in &srcs {
            let mut ref_l = 0;
            for oy in (l.0 - 1).max(0)..=(l.0 + 1).min(h - 1) {
                for ox in (l.1 - 1).max(0)..=(l.1 + 1).min(w - 1) {
                    if grid.state[grid.idx(oy, ox)] & STATE_LOC_VALID != 0 {
                        ref_l += 1;
                    }
                }
            }
            if ref_l > best_ref_l {
                best_l = l;
                best_ref_l = ref_l;
            }
        }
        for d in 0..3 {
            avg[d] /= ref_count as f64;
        }
        if avg[2] < s.z_min as f64 || avg[2] > s.z_max as f64 || avg[1] < s.y_min as f64 || avg[1] > s.y_max as f64 || avg[0] < s.x_min as f64 || avg[0] > s.x_max as f64 {
            drop(grid);
            decided(false);
            return false;
        }
        let b = grid.pts[grid.idx(best_l.0, best_l.1)];
        [b[0] + counter_offset(seed, generation, p.0, p.1, 0), b[1] + counter_offset(seed, generation, p.0, p.1, 1), b[2] + counter_offset(seed, generation, p.0, p.1, 2)]
    };
    {
        let mut grid = lock.write().unwrap();
        let pi = grid.idx(p.0, p.1);
        grid.pts[pi] = init;
        grid.state[pi] = STATE_LOC_VALID | STATE_COORD_VALID;
    }
    decided(true);
    let win = lock.read().unwrap().window(p.0, p.1, 3);
    let t0 = std::time::Instant::now();
    let r = one_point_win::<K>(win, p.0, p.1, s, ctx, vol);
    stat(4, t0);
    commit(&mut lock.write().unwrap(), &r);
    for radius in [1, 3] {
        let win = lock.read().unwrap().window(p.0, p.1, radius + 3);
        let t0 = std::time::Instant::now();
        let r = local_solve_win::<K>(win, p.0, p.1, radius, s, ctx, vol);
        stat(if radius == 1 { 0 } else { 1 }, t0);
        commit(&mut lock.write().unwrap(), &r);
    }
    true
}

/// One radius-8 solve after a generation, on the shared grid.
fn radius8_task<K: Kernel<Ctx = Ctx> + Send>(lock: &std::sync::RwLock<Grid>, p: (i32, i32), generation: i32, s: &Settings, ctx: &mut Ctx, vol: &NormalGridVolume) {
    let win = lock.read().unwrap().window(p.0, p.1, 11);
    let t0 = std::time::Instant::now();
    let r = local_solve_win::<K>(win, p.0, p.1, 8, s, ctx, vol);
    stat(2, t0);
    let ns = t0.elapsed().as_nanos() as u64;
    let mut grid = lock.write().unwrap();
    if R8_LOG_ON.load(std::sync::atomic::Ordering::Relaxed) {
        // generation, cell, iterations, solve time, vertices, and the moves (largest, mean, count over 0.01 / 0.1 / 1 voxel)
        let d: Vec<f64> = r.moved.iter().map(|(i, q)| ((q[0] - grid.pts[*i][0]).powi(2) + (q[1] - grid.pts[*i][1]).powi(2) + (q[2] - grid.pts[*i][2]).powi(2)).sqrt()).collect();
        let over = |b: f64| d.iter().filter(|x| **x > b).count();
        R8_LOG.lock().unwrap().push(format!("{} {} {} {} {} {} {:.6e} {:.6e} {} {} {} {:.9e} {:.9e} {:.6e} {:.6e} {:.6e} {:.6e} {}", generation, p.0, p.1, r.summary.iterations, ns, d.len(), d.iter().cloned().fold(0.0, f64::max), d.iter().sum::<f64>() / d.len().max(1) as f64, over(0.01), over(0.1), over(1.0), r.summary.final_cost, r.summary.start[0], r.summary.start[1], r.summary.start[2], r.summary.start[3], r.summary.start[4], r.summary.accepted));
    }
    commit(&mut grid, &r);
}

/// The candidate list of a generation, as the C++ code builds it: the 8 neighbours of the new points of the generation
/// before (or, while the used rectangle has holes, of every valid point inside it), two cells inside the work grid, not
/// valid and not listed before. Sets the "listed" flag of each candidate.
fn candidate_list(grid: &mut Grid, used: (i32, i32, i32, i32), fringe: &[(i32, i32)]) -> Vec<(i32, i32)> {
    let (w, h) = (grid.w, grid.h);
    let contains = |u: (i32, i32, i32, i32), y: i32, x: i32| x >= u.0 && x < u.0 + u.2 && y >= u.1 && y < u.1 + u.3;
    let mut cands: Vec<(i32, i32)> = Vec::new();
    let mut used_fully_valid = true;
    'scan: for j in used.1..used.1 + used.3 {
        for i in used.0..used.0 + used.2 {
            if grid.state[grid.idx(j, i)] & STATE_LOC_VALID == 0 {
                used_fully_valid = false;
                break 'scan;
            }
        }
    }
    let mut append = |grid: &mut Grid, cands: &mut Vec<(i32, i32)>, p: (i32, i32)| {
        if !(p.1 >= 2 && p.1 < w - 2 && p.0 >= 2 && p.0 < h - 2) {
            return;
        }
        let i = grid.idx(p.0, p.1);
        if grid.state[i] & STATE_PROCESSING != 0 || grid.state[i] & STATE_LOC_VALID != 0 {
            return;
        }
        grid.state[i] |= STATE_PROCESSING;
        cands.push(p);
    };
    if !used_fully_valid {
        for j in used.1..used.1 + used.3 {
            for i in used.0..used.0 + used.2 {
                if grid.state[grid.idx(j, i)] & STATE_LOC_VALID == 0 {
                    continue;
                }
                for n in NEIGHS {
                    let c = (j + n.0, i + n.1);
                    if contains(used, c.0, c.1) {
                        append(grid, &mut cands, c);
                    }
                }
            }
        }
    } else {
        for p in fringe {
            for n in NEIGHS {
                append(grid, &mut cands, (p.0 + n.0, p.1 + n.1));
            }
        }
    }
    cands
}

/// One task of the pipeline: a candidate or a radius-8 solve.
struct Node {
    cell: (i32, i32),
    radius8: bool,
    /// Index of the candidate in the tile order of its generation (for a radius-8 solve: of its candidate).
    idx: usize,
    gen: std::sync::Arc<GenData>,
    /// (done, tasks that wait for this one)
    st: std::sync::Mutex<(bool, Vec<std::sync::Arc<Node>>)>,
    waiting: std::sync::atomic::AtomicUsize,
}

/// What the tasks of one generation share.
struct GenData {
    generation: i32,
    /// The candidates in their tile order.
    cands: Vec<(i32, i32)>,
    /// Per candidate: 0 not decided, 1 skipped, 2 placed.
    decided: Vec<std::sync::atomic::AtomicU8>,
    undecided: std::sync::atomic::AtomicUsize,
    unfinished: std::sync::atomic::AtomicUsize,
}

struct PipeShared<'a> {
    lock: &'a std::sync::RwLock<Grid>,
    s: &'a Settings,
    seed: u32,
    vol: &'a NormalGridVolume,
    progress: &'a (std::sync::Mutex<()>, std::sync::Condvar),
}

fn pipe_notify(sh: &PipeShared) {
    let _g = sh.progress.0.lock().unwrap();
    sh.progress.1.notify_all();
}

fn pipe_spawn<'s, K: Kernel<Ctx = Ctx> + Send>(sc: &rayon::Scope<'s>, node: std::sync::Arc<Node>, sh: &'s PipeShared<'s>) {
    let log = SCHED_ON.load(std::sync::atomic::Ordering::Relaxed);
    let ready = if log { sched_now() } else { 0 };
    sc.spawn(move |sc| {
        let start = if log { sched_now() } else { 0 };
        let gd = &node.gen;
        with_ctx::<K, _>(|ctx| {
            if !node.radius8 {
                place_decide::<K>(sh.lock, node.cell, sh.s, sh.seed, gd.generation, ctx, sh.vol, |ok| {
                    gd.decided[node.idx].store(1 + ok as u8, std::sync::atomic::Ordering::Release);
                    gd.undecided.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                    pipe_notify(sh);
                });
            } else {
                let state = gd.decided[node.idx].load(std::sync::atomic::Ordering::Acquire);
                assert!(state != 0, "a radius-8 solve started before its candidate");
                if state == 2 {
                    radius8_task::<K>(sh.lock, node.cell, gd.generation, sh.s, ctx, sh.vol);
                }
            }
        });
        if log {
            SCHED_TASKS.lock().unwrap().push([if node.radius8 { 18 } else { 8 }, ready, start, sched_now()]);
        }
        let waiters = {
            let mut st = node.st.lock().unwrap();
            st.0 = true;
            std::mem::take(&mut st.1)
        };
        for w in waiters {
            if w.waiting.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
                pipe_spawn::<K>(sc, w, sh);
            }
        }
        gd.unfinished.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        pipe_notify(sh);
    });
}

/// The growth from generation 12 on (2b stage B): the generations overlap. The meaning is the fixed sequence
/// "candidates of g in tile order, radius-8 solves of g in tile order, candidates of g + 1, ...". A task starts when
/// every task before it in that sequence that shares a vertex with it is done: candidate and candidate within 8 cells,
/// candidate and radius-8 solve within 14, two radius-8 solves within 18. The candidate list of generation g + 1 is
/// built when every candidate of g has decided (placed or skipped; the list reads only those flags) and every task of
/// g - 1 is done; so a new task can only share vertices with tasks of its own generation and of the one before.
/// The bookkeeping (new points, used rectangle, counters) is merged in tile order. Independent of the thread count.
#[allow(clippy::too_many_arguments)]
fn pipeline<K: Kernel<Ctx = Ctx> + Send>(grid: Grid, mut generation: i32, stop_gen: i32, mut fringe: Vec<(i32, i32)>, mut used: (i32, i32, i32, i32), mut succ: usize, s: &Settings, seed: u32, vol: &NormalGridVolume) -> (Grid, i32, (i32, i32, i32, i32), usize) {
    use std::sync::atomic::Ordering::{AcqRel, Acquire};
    use std::sync::Arc;
    let lock = std::sync::RwLock::new(grid);
    let progress = (std::sync::Mutex::new(()), std::sync::Condvar::new());
    let sh = PipeShared { lock: &lock, s, seed, vol, progress: &progress };
    let contains = |u: (i32, i32, i32, i32), y: i32, x: i32| x >= u.0 && x < u.0 + u.2 && y >= u.1 && y < u.1 + u.3;
    let cheb = |a: (i32, i32), b: (i32, i32)| (a.0 - b.0).abs().max((a.1 - b.1).abs());
    let reach = |a: &Node, b: &Node| if !a.radius8 && !b.radius8 { 8 } else if a.radius8 && b.radius8 { 18 } else { 14 };
    let phase_begin = sched_now();
    let mut total = 0u64;
    rayon::in_place_scope(|sc| {
        // The generation before (its data and tasks) and the one before that (its data).
        let mut prev: Option<(Arc<GenData>, Vec<Arc<Node>>)> = None;
        let mut prev2: Option<Arc<GenData>> = None;
        loop {
            // Wait: every candidate of the generation before has decided, and the generation before that is done.
            {
                let mut g = progress.0.lock().unwrap();
                loop {
                    let a = prev.as_ref().map(|p| p.0.undecided.load(Acquire) == 0).unwrap_or(true);
                    let b = prev2.as_ref().map(|p| p.unfinished.load(Acquire) == 0).unwrap_or(true);
                    if a && b {
                        break;
                    }
                    g = progress.1.wait(g).unwrap();
                }
            }
            // Bookkeeping of the generation before, in tile order.
            if let Some((gd, _)) = &prev {
                let mut grid = lock.write().unwrap();
                for (k, &p) in gd.cands.iter().enumerate() {
                    if gd.decided[k].load(Acquire) != 2 {
                        continue;
                    }
                    let pi = grid.idx(p.0, p.1);
                    grid.gen[pi] = gd.generation as u16;
                    succ += 1;
                    if !contains(used, p.0, p.1) {
                        let (ux0, uy0) = (used.0.min(p.1), used.1.min(p.0));
                        let (ux1, uy1) = ((used.0 + used.2).max(p.1 + 1), (used.1 + used.3).max(p.0 + 1));
                        used = (ux0, uy0, ux1 - ux0, uy1 - uy0);
                    }
                    fringe.push(p);
                }
            }
            // The head of the generation loop, as in the plain loop.
            if fringe.is_empty() {
                break;
            }
            generation += 1;
            if stop_gen != 0 && generation >= stop_gen {
                break;
            }
            let cands = candidate_list(&mut lock.write().unwrap(), used, &fringe);
            fringe.clear();
            // The tasks of this generation in their fixed order: candidates in tile order, then the radius-8 solves.
            let order = tile_order(&cands, 8);
            let ordered: Vec<(i32, i32)> = order.iter().map(|&i| cands[i]).collect();
            let nc = ordered.len();
            let pos8: Vec<usize> = (0..nc).filter(|&k| ordered[k].0 % 4 == 0 && ordered[k].1 % 4 == 0).collect();
            let pts8: Vec<(i32, i32)> = pos8.iter().map(|&k| ordered[k]).collect();
            let order8 = tile_order(&pts8, 18);
            let gd = Arc::new(GenData {
                generation,
                cands: ordered.clone(),
                decided: (0..nc).map(|_| std::sync::atomic::AtomicU8::new(0)).collect(),
                undecided: std::sync::atomic::AtomicUsize::new(nc),
                unfinished: std::sync::atomic::AtomicUsize::new(nc + pts8.len()),
            });
            let mk = |cell: (i32, i32), radius8: bool, idx: usize| Arc::new(Node { cell, radius8, idx, gen: gd.clone(), st: std::sync::Mutex::new((false, Vec::new())), waiting: std::sync::atomic::AtomicUsize::new(1) });
            let mut nodes: Vec<Arc<Node>> = (0..nc).map(|k| mk(ordered[k], false, k)).collect();
            nodes.extend(order8.iter().map(|&j| mk(pts8[j], true, pos8[j])));
            total += nodes.len() as u64;
            ROUNDS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ROUNDS[1].fetch_add(nc as u64, std::sync::atomic::Ordering::Relaxed);
            ROUNDS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ROUNDS[3].fetch_add(pts8.len() as u64, std::sync::atomic::Ordering::Relaxed);
            // A task waits for the tasks before it that share a vertex with it: all tasks of the generation before,
            // and the earlier tasks of its own generation.
            let wait_for = |x: &Arc<Node>, p: &Arc<Node>| {
                if cheb(x.cell, p.cell) <= reach(x, p) {
                    let mut st = p.st.lock().unwrap();
                    if !st.0 {
                        x.waiting.fetch_add(1, AcqRel);
                        st.1.push(x.clone());
                    }
                }
            };
            for (k, x) in nodes.iter().enumerate() {
                if let Some((_, pn)) = &prev {
                    for p in pn {
                        wait_for(x, p);
                    }
                }
                for p in &nodes[..k] {
                    wait_for(x, p);
                }
            }
            for x in &nodes {
                if x.waiting.fetch_sub(1, AcqRel) == 1 {
                    pipe_spawn::<K>(sc, x.clone(), &sh);
                }
            }
            prev2 = prev.take().map(|p| p.0);
            prev = Some((gd, nodes));
        }
    });
    if SCHED_ON.load(std::sync::atomic::Ordering::Relaxed) {
        SCHED_PHASES.lock().unwrap().push([0, phase_begin, sched_now(), total]);
    }
    (lock.into_inner().unwrap(), generation, used, succ)
}

/// Sequential order: the order of the C++ code at one thread, with the C++ random sequence.
pub fn grow_sequential<K: Kernel<Ctx = Ctx> + Send>(origin: [f64; 3], cfg: &mut Config, vol: &NormalGridVolume) -> Grown {
    let stop_gen = cfg.generations;
    let w = 2 * stop_gen + 50;
    let h = w;
    let mut grid = Grid { w, h, pts: vec![[-1.0; 3]; (w * h) as usize], state: vec![0; (w * h) as usize], gen: vec![0; (w * h) as usize] };
    let (x0, y0) = (w / 2, h / 2);
    let s = cfg.settings.clone();
    let mut ctx = K::ctx();
    let mut rng = Mt19937::new(cfg.rng_seed);

    // The seed quad: origin, +0.1 x, +0.1 y, both (vx = (1,0,0), vy = (0,1,0), as floats in the C++ code).
    // origin, origin + vx * 0.1, origin + vy * 0.1, both: float arithmetic in the C++ code (cv::Vec3f).
    let o = [origin[0] as f32, origin[1] as f32, origin[2] as f32];
    let t = 0.1f64 as f32;
    let seedq = [
        ((y0, x0), [o[0] as f64, o[1] as f64, o[2] as f64]),
        ((y0, x0 + 1), [(o[0] + t) as f64, o[1] as f64, o[2] as f64]),
        ((y0 + 1, x0), [o[0] as f64, (o[1] + t) as f64, o[2] as f64]),
        ((y0 + 1, x0 + 1), [(o[0] + t + 0.0) as f64, (o[1] + 0.0 + t) as f64, o[2] as f64]),
    ];
    for ((y, x), p) in seedq {
        let i = grid.idx(y, x);
        grid.pts[i] = p;
        grid.state[i] = STATE_LOC_VALID | STATE_COORD_VALID;
        grid.gen[i] = 1;
    }
    let mut used = (x0, y0, 2, 2);
    let mut fringe: Vec<(i32, i32)> = vec![(y0, x0), (y0 + 1, x0), (y0, x0 + 1), (y0 + 1, x0 + 1)];
    let mut cands: Vec<(i32, i32)> = Vec::new();
    let mut succ = 0usize;
    let mut generation = 1;

    let r = local_solve::<K>(&grid, y0, x0, 8, &s, &mut ctx, vol);
    commit(&mut grid, &r);
    trace_local(&mut cfg.trace, &grid, 8, y0, x0, &r);
    follow_local(&mut cfg.follow, &mut grid, 8, y0, x0, &r);

    let contains = |u: (i32, i32, i32, i32), y: i32, x: i32| x >= u.0 && x < u.0 + u.2 && y >= u.1 && y < u.1 + u.3;

    while !fringe.is_empty() {
        if cfg.rounds && generation >= 11 && std::env::var("GR_NO_PIPELINE").map(|v| v != "1").unwrap_or(true) {
            // From generation 12 on the generations overlap (2b stage B); the output is that of the loop below.
            let (g2, gen2, used2, succ2) = pipeline::<K>(std::mem::replace(&mut grid, Grid { w, h, pts: Vec::new(), state: Vec::new(), gen: Vec::new() }), generation, stop_gen, std::mem::take(&mut fringe), used, succ, &s, cfg.rng_seed, vol);
            grid = g2;
            generation = gen2;
            used = used2;
            succ = succ2;
            break;
        }
        let global_opt = generation <= 10;
        generation += 1;
        if stop_gen != 0 && generation >= stop_gen {
            break;
        }

        let mut used_fully_valid = true;
        'scan: for j in used.1..used.1 + used.3 {
            for i in used.0..used.0 + used.2 {
                if grid.state[grid.idx(j, i)] & STATE_LOC_VALID == 0 {
                    used_fully_valid = false;
                    break 'scan;
                }
            }
        }
        let mut append = |grid: &mut Grid, cands: &mut Vec<(i32, i32)>, p: (i32, i32)| {
            // growth_bounds: two cells inside the work grid.
            if !(p.1 >= 2 && p.1 < w - 2 && p.0 >= 2 && p.0 < h - 2) {
                return;
            }
            let i = grid.idx(p.0, p.1);
            if grid.state[i] & STATE_PROCESSING != 0 || grid.state[i] & STATE_LOC_VALID != 0 {
                return;
            }
            grid.state[i] |= STATE_PROCESSING;
            cands.push(p);
        };
        if !used_fully_valid {
            for j in used.1..used.1 + used.3 {
                for i in used.0..used.0 + used.2 {
                    if grid.state[grid.idx(j, i)] & STATE_LOC_VALID == 0 {
                        continue;
                    }
                    for n in NEIGHS {
                        let c = (j + n.0, i + n.1);
                        if contains(used, c.0, c.1) {
                            append(&mut grid, &mut cands, c);
                        }
                    }
                }
            }
        } else {
            for p in &fringe {
                for n in NEIGHS {
                    append(&mut grid, &mut cands, (p.0 + n.0, p.1 + n.1));
                }
            }
        }
        fringe.clear();

        let mut succ_gen_ps: Vec<(i32, i32)> = Vec::new();
        if cfg.rounds {
            // Reach 8: a candidate writes up to 3 cells and reads up to 5 cells from its cell.
            let lock = std::sync::RwLock::new(std::mem::replace(&mut grid, Grid { w, h, pts: Vec::new(), state: Vec::new(), gen: Vec::new() }));
            let (order, placed) = if global_opt {
                run_ordered(&cands, 8, |p| with_ctx::<K, _>(|ctx| place::<K>(&lock, p, &s, cfg.rng_seed, generation, ctx, vol)))
            } else {
                // One graph for the generation: the candidates in their tile order, then the radius-8 solves in
                // theirs. Every candidate at a cell with row and column multiples of 4 has a radius-8 task; the task does
                // nothing if the candidate was skipped. A radius-8 solve (writes to 8 cells, reads to 11) waits for the
                // candidates within 14 cells and for the earlier radius-8 solves within 18 cells. The meaning is the
                // sequence "all candidates, then the radius-8 solves", as before.
                let order = tile_order(&cands, 8);
                let nc = order.len();
                let pos8: Vec<usize> = (0..nc).filter(|&k| cands[order[k]].0 % 4 == 0 && cands[order[k]].1 % 4 == 0).collect();
                let pts8: Vec<(i32, i32)> = pos8.iter().map(|&k| cands[order[k]]).collect();
                let order8 = tile_order(&pts8, 18);
                let cell = |i: usize| if i < nc { cands[order[i]] } else { pts8[order8[i - nc]] };
                let cheb = |a: (i32, i32), b: (i32, i32)| (a.0 - b.0).abs().max((a.1 - b.1).abs());
                let done: Vec<std::sync::atomic::AtomicU8> = (0..nc).map(|_| std::sync::atomic::AtomicU8::new(0)).collect();
                let res = run_dag(
                    nc + pts8.len(),
                    |i, j| cheb(cell(i), cell(j)) <= if i < nc && j < nc { 8 } else if i >= nc && j >= nc { 18 } else { 14 },
                    |i| if i < nc { 8 } else { 18 },
                    |i| {
                        with_ctx::<K, _>(|ctx| {
                            if i < nc {
                                let ok = place::<K>(&lock, cands[order[i]], &s, cfg.rng_seed, generation, ctx, vol);
                                done[i].store(1 + ok as u8, std::sync::atomic::Ordering::Release);
                                ok
                            } else {
                                let k = pos8[order8[i - nc]];
                                let state = done[k].load(std::sync::atomic::Ordering::Acquire);
                                assert!(state != 0, "a radius-8 solve started before its candidate");
                                if state == 2 {
                                    radius8_task::<K>(&lock, cands[order[k]], generation, &s, ctx, vol);
                                }
                                false
                            }
                        })
                    },
                );
                ROUNDS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                ROUNDS[3].fetch_add(pts8.len() as u64, std::sync::atomic::Ordering::Relaxed);
                (order, res[..nc].to_vec())
            };
            grid = lock.into_inner().unwrap();
            ROUNDS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ROUNDS[1].fetch_add(order.len() as u64, std::sync::atomic::Ordering::Relaxed);
            for (&k, ok) in order.iter().zip(placed) {
                if !ok {
                    continue;
                }
                let p = cands[k];
                let pi = grid.idx(p.0, p.1);
                grid.gen[pi] = generation as u16;
                succ += 1;
                if !contains(used, p.0, p.1) {
                    let (ux0, uy0) = (used.0.min(p.1), used.1.min(p.0));
                    let (ux1, uy1) = ((used.0 + used.2).max(p.1 + 1), (used.1 + used.3).max(p.0 + 1));
                    used = (ux0, uy0, ux1 - ux0, uy1 - uy0);
                }
                fringe.push(p);
                succ_gen_ps.push(p);
            }
        } else {
        for &p in &cands {
            let pi = grid.idx(p.0, p.1);
            if grid.state[pi] & (STATE_LOC_VALID | STATE_COORD_VALID) != 0 {
                continue;
            }
            // The valid neighbours (3x3), their mean, and the one with the most valid neighbours.
            let r1 = 1;
            let mut ref_count = 0;
            let mut avg = [0.0f64; 3];
            let mut srcs: Vec<(i32, i32)> = Vec::new();
            for oy in (p.0 - r1).max(0)..=(p.0 + r1).min(h - 1) {
                for ox in (p.1 - r1).max(0)..=(p.1 + r1).min(w - 1) {
                    let i = grid.idx(oy, ox);
                    if grid.state[i] & STATE_LOC_VALID != 0 {
                        ref_count += 1;
                        for d in 0..3 {
                            avg[d] += grid.pts[i][d];
                        }
                        srcs.push((oy, ox));
                    }
                }
            }
            let mut best_l = srcs[0];
            let mut best_ref_l = -1;
            for &l in &srcs {
                let mut ref_l = 0;
                for oy in (l.0 - r1).max(0)..=(l.0 + r1).min(h - 1) {
                    for ox in (l.1 - r1).max(0)..=(l.1 + r1).min(w - 1) {
                        if grid.state[grid.idx(oy, ox)] & STATE_LOC_VALID != 0 {
                            ref_l += 1;
                        }
                    }
                }
                if ref_l > best_ref_l {
                    best_l = l;
                    best_ref_l = ref_l;
                }
            }
            for d in 0..3 {
                avg[d] /= ref_count as f64;
            }
            if avg[2] < s.z_min as f64 || avg[2] > s.z_max as f64 || avg[1] < s.y_min as f64 || avg[1] > s.y_max as f64 || avg[0] < s.x_min as f64 || avg[0] > s.x_max as f64 {
                continue;
            }
            let b = grid.pts[grid.idx(best_l.0, best_l.1)];
            let init = [b[0] + rng.uniform(-0.05, 0.05), b[1] + rng.uniform(-0.05, 0.05), b[2] + rng.uniform(-0.05, 0.05)];
            grid.pts[pi] = init;
            grid.state[pi] = STATE_LOC_VALID | STATE_COORD_VALID;

            let r = one_point_solve::<K>(&grid, p.0, p.1, &s, &mut ctx, vol);
            commit(&mut grid, &r);
            if let Some(f) = &mut cfg.trace {
                let q = grid.pts[pi];
                writeln!(f, "C {} {} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {}", p.0, p.1, init[0], init[1], init[2], q[0], q[1], q[2], r.summary.final_cost, r.summary.iterations).unwrap();
            }
            if let Some(fl) = &mut cfg.follow {
                let ev = &fl.events[fl.at];
                assert!(ev.kind == 'C' && ev.head[0] as i32 == p.0 && ev.head[1] as i32 == p.1, "trace out of step at event {}", fl.at);
                let q = grid.pts[pi];
                let m = (0..3).map(|d| (q[d] - ev.head[5 + d]).abs()).fold(0.0f64, f64::max);
                let start = (0..3).map(|d| (init[d] - ev.head[2 + d]).abs()).fold(0.0f64, f64::max);
                assert!(start < 1e-9, "the random start differs from the C++ start by {start}");
                grid.pts[pi] = [ev.head[5], ev.head[6], ev.head[7]];
                fl.report.push(('C', 0, m, r.summary.final_cost, ev.head[8], r.summary.iterations, ev.head[9] as usize));
                fl.at += 1;
            }
            for radius in [1, 3] {
                let r = local_solve::<K>(&grid, p.0, p.1, radius, &s, &mut ctx, vol);
                commit(&mut grid, &r);
                trace_local(&mut cfg.trace, &grid, radius, p.0, p.1, &r);
                follow_local(&mut cfg.follow, &mut grid, radius, p.0, p.1, &r);
            }
            grid.gen[pi] = generation as u16;
            succ += 1;
            if !contains(used, p.0, p.1) {
                let (ux0, uy0) = (used.0.min(p.1), used.1.min(p.0));
                let (ux1, uy1) = ((used.0 + used.2).max(p.1 + 1), (used.1 + used.3).max(p.0 + 1));
                used = (ux0, uy0, ux1 - ux0, uy1 - uy0);
            }
            fringe.push(p);
            succ_gen_ps.push(p);
        }
        }

        if !global_opt && cfg.rounds {
            // The radius-8 solves of this generation ran in the graph of the generation.
        } else if !global_opt {
            for &p in &succ_gen_ps {
                if p.0 % 4 == 0 && p.1 % 4 == 0 {
                    let r = local_solve::<K>(&grid, p.0, p.1, 8, &s, &mut ctx, vol);
                    commit(&mut grid, &r);
                    trace_local(&mut cfg.trace, &grid, 8, p.0, p.1, &r);
                    follow_local(&mut cfg.follow, &mut grid, 8, p.0, p.1, &r);
                }
            }
        } else if generation % 8 == 0 {
            let r = local_solve::<K>(&grid, y0, x0, stop_gen + 10, &s, &mut ctx, vol);
            commit(&mut grid, &r);
            trace_local(&mut cfg.trace, &grid, stop_gen + 10, y0, x0, &r);
            follow_local(&mut cfg.follow, &mut grid, stop_gen + 10, y0, x0, &r);
        }
        cands.clear();
    }
    let _ = coord_valid;
    Grown { grid, used, succ, max_gen: generation }
}
