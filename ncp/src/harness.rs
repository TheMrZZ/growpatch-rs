//! Replay harness of the comparison with the C++ loss (see docs/GATES.md): the recorded calls of the normal-grid loss, through one kernel.
//! The replay programs that use it (not in this release) take: <dump> <normal grid dir> [threads=1] [timed replays=7] [sparse-volume=1]

use crate::grid::NormalGridVolume;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

/// Constructor parameters of one loss object.
pub struct Obj {
    pub plane: i32,
    pub w_normal: f64,
    pub w_snap: f64,
    pub direction_aware: bool,
    pub z_min: i32,
    pub z_max: i32,
    pub invert_dir: bool,
}

/// One implementation of the loss. `Ctx` is state that one thread keeps across loss objects (none in step 0).
pub trait Kernel: Sized {
    type Ctx;
    fn ctx() -> Self::Ctx;
    fn new(o: &Obj) -> Self;
    /// Returns (return value, residual, Jacobian); the Jacobian is asked only if `want_jac`.
    fn eval(&mut self, ctx: &mut Self::Ctx, vol: &NormalGridVolume, x: &[f64; 12], want_jac: bool) -> (bool, f64, [f64; 12]);
}

struct Call {
    obj: u32,
    mask: u8,
    ret: bool,
    x: [f64; 12],
    residual: f64,
    jac: [f64; 12],
}

#[derive(Clone, Copy)]
enum Event {
    Create(u32),
    Call(u32),
    Destroy(u32),
}

#[derive(Default)]
struct Stats {
    calls: u64,
    exact: u64,
    ret_diff: u64,
    max_abs: f64,
    max_rel: f64,
}

struct Reader<'a> {
    d: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn bytes<const K: usize>(&mut self) -> [u8; K] {
        let mut b = [0u8; K];
        b.copy_from_slice(&self.d[self.at..self.at + K]);
        self.at += K;
        b
    }
    fn u8(&mut self) -> u8 {
        self.bytes::<1>()[0]
    }
    fn i32(&mut self) -> i32 {
        i32::from_le_bytes(self.bytes())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.bytes())
    }
    fn f64(&mut self) -> f64 {
        f64::from_le_bytes(self.bytes())
    }
}

fn compare(a: f64, b: f64, s: &mut Stats, all_equal: &mut bool) {
    if a.to_bits() == b.to_bits() || a == b {
        return;
    }
    *all_equal = false;
    let d = (a - b).abs();
    let m = a.abs().max(b.abs());
    s.max_abs = s.max_abs.max(d);
    if m > 1e-12 {
        s.max_rel = s.max_rel.max(d / m);
    }
}

fn replay<K: Kernel>(vol: &NormalGridVolume, objs: &[Obj], calls: &[Call], events: &[Event], mut stats: Option<&mut Stats>) -> u64 {
    let mut ctx = K::ctx();
    // Loss objects by index (they are numbered in the order of their creation).
    let mut live: Vec<Option<K>> = Vec::new();
    live.resize_with(objs.len(), || None);
    let mut n = 0u64;
    let mut sink = 0.0f64;
    for ev in events {
        match *ev {
            Event::Create(i) => {
                let o = &objs[i as usize];
                live[i as usize] = Some(K::new(o));
            }
            Event::Destroy(i) => {
                live[i as usize] = None;
            }
            Event::Call(i) => {
                let c = &calls[i as usize];
                let (ret, residual, jac) = live[c.obj as usize].as_mut().unwrap().eval(&mut ctx, vol, &c.x, c.mask & 0x80 != 0);
                n += 1;
                sink += residual + jac[0];
                if let Some(s) = stats.as_deref_mut() {
                    let mut all_equal = true;
                    if ret != c.ret {
                        s.ret_diff += 1;
                        all_equal = false;
                    }
                    compare(residual, c.residual, s, &mut all_equal);
                    if std::env::var("NCP_DEBUG").is_ok() && (residual - c.residual).abs() > 1e-6 * residual.abs().max(c.residual.abs()).max(1e-12) {
                        let o = &objs[c.obj as usize];
                        eprintln!("call {} obj {} plane {} mask {:#x} rust {:e} dump {:e} A=({:.3},{:.3},{:.3})", i, c.obj, o.plane, c.mask, residual, c.residual, c.x[0], c.x[1], c.x[2]);
                    }
                    if c.mask & 0x80 != 0 {
                        for b in 0..4 {
                            if c.mask & (1 << b) != 0 {
                                for k in 0..3 {
                                    compare(jac[3 * b + k], c.jac[3 * b + k], s, &mut all_equal);
                                }
                            }
                        }
                    }
                    if std::env::var("NCP_DEBUG_JAC").is_ok() && c.mask & 0x80 != 0 {
                        let worst = (0..12).filter(|k| c.mask & (1 << (k / 3)) != 0).map(|k| (jac[k] - c.jac[k]).abs()).fold(0.0f64, f64::max);
                        if worst > 1e-3 {
                            let o = &objs[c.obj as usize];
                            eprintln!("jac call {} obj {} plane {} worst {:.3e} residual {:e}\n  rust {:?}\n  dump {:?}\n  x {:?}", i, c.obj, o.plane, worst, residual, jac, c.jac, c.x);
                        }
                    }
                    s.calls += 1;
                    if all_equal {
                        s.exact += 1;
                    }
                }
            }
        }
    }
    std::hint::black_box(sink);
    n
}

fn read_dump(path: &str) -> (Vec<Obj>, Vec<Call>, Vec<Event>) {
    let data = std::fs::read(path).expect("dump");
    let mut r = Reader { d: &data, at: 0 };
    let mut objs = Vec::new();
    let mut calls = Vec::new();
    let mut events = Vec::new();
    let mut index: HashMap<u64, u32> = HashMap::new();
    while r.at < data.len() {
        let tag = r.u8();
        let id = r.u64();
        match tag {
            1 => {
                let o = Obj { plane: r.i32(), w_normal: r.f64(), w_snap: r.f64(), direction_aware: r.u8() != 0, z_min: r.i32(), z_max: r.i32(), invert_dir: r.u8() != 0 };
                index.insert(id, objs.len() as u32);
                events.push(Event::Create(objs.len() as u32));
                objs.push(o);
            }
            2 => {
                let mask = r.u8();
                let ret = r.u8() != 0;
                let mut x = [0.0; 12];
                for v in x.iter_mut() {
                    *v = r.f64();
                }
                let residual = r.f64();
                let mut jac = [0.0; 12];
                for v in jac.iter_mut() {
                    *v = r.f64();
                }
                events.push(Event::Call(calls.len() as u32));
                calls.push(Call { obj: index[&id], mask, ret, x, residual, jac });
            }
            3 => events.push(Event::Destroy(index[&id])),
            _ => panic!("bad record"),
        }
    }
    (objs, calls, events)
}

pub fn run<K: Kernel>(name: &str) {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: <bin> <dump> <normal grid dir> [threads=1] [timed replays=7] [sparse-volume=1]");
        std::process::exit(2);
    }
    let threads: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(1);
    let reps: usize = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(7);
    let sparse: i32 = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(1);
    let (objs, calls, events) = read_dump(&args[1]);
    // Chunk borders for several threads: only where no object is alive.
    let mut borders = vec![0usize];
    {
        let per = events.len() / threads.max(1) + 1;
        let mut next = per;
        let mut live = 0i64;
        for (e, ev) in events.iter().enumerate() {
            match ev {
                Event::Create(_) => live += 1,
                Event::Destroy(_) => live -= 1,
                _ => {}
            }
            if live == 0 && e + 1 >= next && borders.len() < threads {
                borders.push(e + 1);
                next += per;
            }
        }
    }
    borders.push(events.len());

    let vol = NormalGridVolume::new(Path::new(&args[2]), sparse);
    let mut stats = Stats::default();
    replay::<K>(&vol, &objs, &calls, &events, Some(&mut stats)); // untimed: opens the slices, compares with the dump
    println!("kernel {} objects {} calls {} events {} threads {} chunks {} slices opened {}", name, objs.len(), calls.len(), events.len(), threads, borders.len() - 1, vol.slices_open());
    println!(
        "against the dump: exact {} of {} calls ({:.4} %), return value differs {}, max abs {:.3e}, max rel {:.3e}",
        stats.exact,
        stats.calls,
        100.0 * stats.exact as f64 / stats.calls.max(1) as f64,
        stats.ret_diff,
        stats.max_abs,
        stats.max_rel
    );
    let mut ns = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        if threads <= 1 {
            replay::<K>(&vol, &objs, &calls, &events, None);
        } else {
            std::thread::scope(|sc| {
                for c in 0..borders.len() - 1 {
                    let (vol, objs, calls, ev) = (&vol, &objs, &calls, &events[borders[c]..borders[c + 1]]);
                    sc.spawn(move || {
                        replay::<K>(vol, objs, calls, ev, None);
                    });
                }
            });
        }
        ns.push(t0.elapsed().as_nanos() as f64 / calls.len() as f64);
    }
    ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "ns per call (wall time of the replay / calls): median {:.1} min {:.1} max {:.1} over {} replays; calls per second {:.3e}",
        ns[ns.len() / 2],
        ns[0],
        ns[ns.len() - 1],
        reps,
        1e9 / ns[ns.len() / 2]
    );
}

/// Step 4: the same replay with a `rayon` pool. The events are cut at every point where no loss object is alive
/// (one piece is about one local solve); the pieces run in parallel, each with its own objects, and every output
/// goes to the place of its call, so the result does not depend on the schedule.
pub fn run_rayon<K: Kernel>(name: &str) {
    use rayon::prelude::*;
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: <bin> <dump> <normal grid dir> [threads=1] [timed replays=7] [sparse-volume=1]");
        std::process::exit(2);
    }
    let threads: usize = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(1);
    let reps: usize = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(7);
    let sparse: i32 = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(1);
    let (objs, calls, events) = read_dump(&args[1]);
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    {
        let mut live = 0i64;
        let mut begin = 0usize;
        for (e, ev) in events.iter().enumerate() {
            match ev {
                Event::Create(_) => live += 1,
                Event::Destroy(_) => live -= 1,
                _ => {}
            }
            if live == 0 {
                pieces.push((begin, e + 1));
                begin = e + 1;
            }
        }
        if begin < events.len() {
            pieces.push((begin, events.len()));
        }
    }
    let vol = NormalGridVolume::new(Path::new(&args[2]), sparse);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    // One pass: every piece returns (call index, residual, Jacobian) in the order of its calls.
    let pass = |vol: &NormalGridVolume| -> Vec<Vec<(u32, bool, f64, [f64; 12])>> {
        pool.install(|| {
            pieces
                .par_iter()
                .map(|&(b, e)| {
                    let mut ctx = K::ctx();
                    let mut live: HashMap<u32, K> = HashMap::new();
                    let mut out = Vec::new();
                    for ev in &events[b..e] {
                        match *ev {
                            Event::Create(i) => {
                                live.insert(i, K::new(&objs[i as usize]));
                            }
                            Event::Destroy(i) => {
                                live.remove(&i);
                            }
                            Event::Call(i) => {
                                let c = &calls[i as usize];
                                let (ret, r, j) = live.get_mut(&c.obj).unwrap().eval(&mut ctx, vol, &c.x, c.mask & 0x80 != 0);
                                out.push((i, ret, r, j));
                            }
                        }
                    }
                    out
                })
                .collect()
        })
    };
    let first = pass(&vol);
    let mut stats = Stats::default();
    let mut digest = 0u64;
    for piece in &first {
        for &(i, ret, residual, jac) in piece {
            let c = &calls[i as usize];
            let mut all_equal = true;
            if ret != c.ret {
                stats.ret_diff += 1;
                all_equal = false;
            }
            compare(residual, c.residual, &mut stats, &mut all_equal);
            if c.mask & 0x80 != 0 {
                for b in 0..4 {
                    if c.mask & (1 << b) != 0 {
                        for k in 0..3 {
                            compare(jac[3 * b + k], c.jac[3 * b + k], &mut stats, &mut all_equal);
                        }
                    }
                }
            }
            stats.calls += 1;
            if all_equal {
                stats.exact += 1;
            }
            digest = digest.rotate_left(5) ^ residual.to_bits() ^ jac[0].to_bits().rotate_left(17);
        }
    }
    println!("kernel {} objects {} calls {} pieces {} threads {} slices opened {}", name, objs.len(), calls.len(), pieces.len(), threads, vol.slices_open());
    println!(
        "against the dump: exact {} of {} calls ({:.4} %), return value differs {}, max abs {:.3e}, max rel {:.3e}; digest of the outputs in call order {:016x}",
        stats.exact,
        stats.calls,
        100.0 * stats.exact as f64 / stats.calls.max(1) as f64,
        stats.ret_diff,
        stats.max_abs,
        stats.max_rel,
        digest
    );
    let mut ns = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        let out = pass(&vol);
        ns.push(t0.elapsed().as_nanos() as f64 / calls.len() as f64);
        std::hint::black_box(out);
    }
    ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "ns per call (wall time of the replay / calls): median {:.1} min {:.1} max {:.1} over {} replays; calls per second {:.3e}",
        ns[ns.len() / 2],
        ns[0],
        ns[ns.len() - 1],
        reps,
        1e9 / ns[ns.len() / 2]
    );
}
