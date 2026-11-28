//! A surface grower with the command line of `vc_grow_seg_from_seed` for seed mode with a normal grid.
//! grower --params P.json --seed X Y Z --target-dir DIR [--segment-name N] [--rng-seed S] [--volume V (ignored)]
//!        [--kernel fast|exact] [--trace FILE]

#[cfg(all(feature = "mimalloc", not(feature = "alloc-stats")))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Profile only: the allocator of the build, with counts of allocations and bytes per solve class and the live bytes.
#[cfg(feature = "alloc-stats")]
mod alloc_stats {
    use std::alloc::{GlobalAlloc, Layout};
    use std::sync::atomic::{AtomicI64, AtomicU64, Ordering::Relaxed};
    pub static COUNT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    pub static BYTES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    pub static LIVE: AtomicI64 = AtomicI64::new(0);
    pub static PEAK: AtomicI64 = AtomicI64::new(0);
    pub struct Counting;
    #[cfg(feature = "mimalloc")]
    static INNER: mimalloc::MiMalloc = mimalloc::MiMalloc;
    #[cfg(not(feature = "mimalloc"))]
    static INNER: std::alloc::System = std::alloc::System;
    fn class() -> usize {
        crate::lm::SOLVE_CLASS.try_with(|c| c.get()).unwrap_or(4).min(4)
    }
    fn note(n: usize) {
        let k = class();
        COUNT[k].fetch_add(1, Relaxed);
        BYTES[k].fetch_add(n as u64, Relaxed);
        let live = LIVE.fetch_add(n as i64, Relaxed) + n as i64;
        PEAK.fetch_max(live, Relaxed);
    }
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            note(l.size());
            INNER.alloc(l)
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            LIVE.fetch_sub(l.size() as i64, Relaxed);
            INNER.dealloc(p, l)
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
            note(n);
            LIVE.fetch_sub(l.size() as i64, Relaxed);
            INNER.realloc(p, l, n)
        }
    }
    #[global_allocator]
    static GLOBAL: Counting = Counting;
    pub fn report() {
        let names = ["one-point", "radius 1", "radius 3", "radius 8 and larger", "outside the solves"];
        let mut s = String::from("ALLOC per solve class (count, MB):");
        for k in 0..5 {
            s.push_str(&format!(" {} {} / {:.1};", names[k], COUNT[k].load(Relaxed), BYTES[k].load(Relaxed) as f64 / 1e6));
        }
        s.push_str(&format!(" peak live heap {:.1} MB", PEAK.load(Relaxed) as f64 / 1e6));
        println!("{s}");
    }
}

mod chol;
mod grow;
mod lm;
mod losses;
mod problem;

use grow::{Config, Grown};
use ncp::grid::NormalGridVolume;
use problem::Settings;
use std::path::Path;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn write_f32(path: &Path, w: u32, h: u32, data: &[f32]) {
    let f = std::fs::File::create(path).expect("create tif");
    let mut enc = tiff::encoder::TiffEncoder::new(std::io::BufWriter::new(f)).unwrap();
    enc.write_image::<tiff::encoder::colortype::Gray32Float>(w, h, data).unwrap();
}

fn write_u16(path: &Path, w: u32, h: u32, data: &[u16]) {
    let f = std::fs::File::create(path).expect("create tif");
    let mut enc = tiff::encoder::TiffEncoder::new(std::io::BufWriter::new(f)).unwrap();
    enc.write_image::<tiff::encoder::colortype::Gray16>(w, h, data).unwrap();
}

/// tifxyz: the used area plus two cells, x/y/z as float32 (-1 where empty), the generation of every vertex.
fn save(g: &Grown, dir: &Path, name: &str, step: f64, voxelsize: f64, seed: [f64; 3], elapsed: f64) {
    std::fs::create_dir_all(dir).unwrap();
    let (ux, uy, uw, uh) = (g.used.0 - 2, g.used.1 - 2, g.used.2 + 4, g.used.3 + 4);
    let n = (uw * uh) as usize;
    let (mut xs, mut ys, mut zs, mut gens) = (vec![-1.0f32; n], vec![-1.0f32; n], vec![-1.0f32; n], vec![0u16; n]);
    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
    for y in 0..uh {
        for x in 0..uw {
            let (gy, gx) = (uy + y, ux + x);
            if gy < 0 || gx < 0 || gy >= g.grid.h || gx >= g.grid.w {
                continue;
            }
            let p = g.grid.pts[g.grid.idx(gy, gx)];
            let k = (y * uw + x) as usize;
            xs[k] = p[0] as f32;
            ys[k] = p[1] as f32;
            zs[k] = p[2] as f32;
            gens[k] = g.grid.gen[g.grid.idx(gy, gx)];
            if p[0] != -1.0 {
                for d in 0..3 {
                    lo[d] = lo[d].min(p[d]);
                    hi[d] = hi[d].max(p[d]);
                }
            }
        }
    }
    write_f32(&dir.join("x.tif"), uw as u32, uh as u32, &xs);
    write_f32(&dir.join("y.tif"), uw as u32, uh as u32, &ys);
    write_f32(&dir.join("z.tif"), uw as u32, uh as u32, &zs);
    write_u16(&dir.join("generations.tif"), uw as u32, uh as u32, &gens);
    // Area: the quads with four valid corners, two triangles each.
    let at = |y: i32, x: i32| -> Option<[f64; 3]> {
        let k = (y * uw + x) as usize;
        if xs[k] == -1.0 {
            None
        } else {
            Some([xs[k] as f64, ys[k] as f64, zs[k] as f64])
        }
    };
    let tri = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| -> f64 {
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt()
    };
    let mut area = 0.0;
    for y in 0..uh - 1 {
        for x in 0..uw - 1 {
            if let (Some(a), Some(b), Some(c), Some(d)) = (at(y, x), at(y, x + 1), at(y + 1, x), at(y + 1, x + 1)) {
                area += tri(a, b, c) + tri(b, d, c);
            }
        }
    }
    let area_cm2 = area * (voxelsize * 1e-4) * (voxelsize * 1e-4);
    let meta = serde_json::json!({
        "type": "seg", "format": "tifxyz", "uuid": name, "name": name,
        "scale": [(1.0 / step) as f32, (1.0 / step) as f32],
        "bbox": [lo, hi], "area_vx2": area, "area_cm2": area_cm2,
        "seed": seed, "max_gen": g.max_gen, "source": "growpatch-rs", "elapsed_time_s": elapsed,
    });
    std::fs::write(dir.join("meta.json"), serde_json::to_string_pretty(&meta).unwrap()).unwrap();
    println!("generated surface {:.6} vx^2 ({:.6} cm^2), {} vertices added", area, area_cm2, g.succ);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let params_path = arg(&args, "--params").expect("--params");
    let target = arg(&args, "--target-dir").expect("--target-dir");
    let name = arg(&args, "--segment-name").unwrap_or_else(|| "segment".to_string());
    let si = args.iter().position(|a| a == "--seed").expect("--seed X Y Z");
    let seed = [args[si + 1].parse::<f64>().unwrap(), args[si + 2].parse::<f64>().unwrap(), args[si + 3].parse::<f64>().unwrap()];
    let rng_seed: u32 = arg(&args, "--rng-seed").map(|s| s.parse().unwrap()).unwrap_or(0);
    let kernel = arg(&args, "--kernel").unwrap_or_else(|| "fast".to_string());

    let params: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&params_path).expect("params file")).expect("params JSON");
    let mode = params.get("mode").and_then(|v| v.as_str()).unwrap_or("seed");
    assert!(mode == "seed", "only mode \"seed\" is supported");
    for key in ["resume_opt", "inpaint", "neural_socket", "reference_surface", "growth_scale", "seed_anchor_xyz", "growth_directions", "rewind_gen", "cell_reopt_mode"] {
        assert!(params.get(key).is_none(), "parameter {key} is outside the scope of this grower");
    }
    let grid_path = params.get("normal_grid_path").and_then(|v| v.as_str()).expect("normal_grid_path");
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(Path::new(grid_path).join("metadata.json")).expect("grid metadata.json")).unwrap();
    let sparse = meta.get("sparse-volume").and_then(|v| v.as_i64()).unwrap_or(1) as i32;
    let grid_step = meta.get("spiral-step").and_then(|v| v.as_f64()).unwrap_or(20.0);
    let step = params.get("step_size").and_then(|v| v.as_f64()).unwrap_or(grid_step) as f32;
    assert!((grid_step as f32 - step).abs() <= 1e-6, "step_size does not match the normal grid");
    let f = |k: &str, d: f32| params.get(k).and_then(|v| v.as_f64()).map(|v| v as f32).unwrap_or(d);
    let i = |k: &str, d: i32| params.get(k).and_then(|v| v.as_i64()).map(|v| v as i32).unwrap_or(d);
    let settings = Settings {
        w_dist: f("dist_weight", 1.0),
        w_straight: f("straight_weight", 0.2f64 as f32),
        w_snap: f("snap_weight", 0.1),
        w_normal: f("normal_weight", 10.0),
        w_sdir: f("sdir_weight", 1.0),
        unit: step,
        z_min: i("z_min", -1),
        z_max: i("z_max", i32::MAX),
        y_min: i("y_min", -1),
        y_max: i("y_max", i32::MAX),
        x_min: i("x_min", -1),
        x_max: i("x_max", i32::MAX),
    };
    let voxelsize = params.get("voxelsize").and_then(|v| v.as_f64()).unwrap_or(1.0);
    // TEST ONLY: --term-costs <state file> <radius> <cy> <cx>: cost per term type of that local problem at that state.
    if let Some(ti) = args.iter().position(|a| a == "--term-costs") {
        let vol = NormalGridVolume::new(Path::new(grid_path), sparse);
        let gens = i("generations", 100);
        let w = 2 * gens + 50;
        let mut g = grow::Grid { w, h: w, pts: vec![[-1.0; 3]; (w * w) as usize], state: vec![0; (w * w) as usize], gen: vec![0; (w * w) as usize] };
        for (y, x, p) in grow::read_state(&args[ti + 1]) {
            let k = g.idx(y, x);
            g.pts[k] = p;
            g.state[k] = 5; // LOC_VALID | COORD_VALID
        }
        let (r, cy, cx): (i32, i32, i32) = (args[ti + 2].parse().unwrap(), args[ti + 3].parse().unwrap(), args[ti + 4].parse().unwrap());
        let (c, n) = grow::term_costs::<ncp::fast::Step2>(&g, cy, cx, r, &settings, &vol);
        println!("distance {:.9e} ({}) straight {:.9e} ({}) dirichlet {:.9e} ({}) normal {:.9e} ({}) total {:.12e}", c[0], n[0], c[1], n[1], c[2], n[2], c[3], n[3], c[0] + c[1] + c[2] + c[3]);
        return;
    }
    let follow = arg(&args, "--follow").map(|p| grow::Follow { events: grow::read_trace(&p), at: 0, report: Vec::new() });
    let order = arg(&args, "--order").unwrap_or_else(|| "rounds".to_string());
    assert!(order == "rounds" || order == "sequential", "--order rounds|sequential");
    let rounds = order == "rounds" && follow.is_none() && arg(&args, "--trace").is_none();
    if let Some(t) = arg(&args, "--threads") {
        rayon::ThreadPoolBuilder::new().num_threads(t.parse().expect("--threads N")).build_global().unwrap();
    }
    lm::ROUNDS_MODE.store(rounds, std::sync::atomic::Ordering::Relaxed);
    // Parallel term evaluation inside large solves: on in the round order (about 8 % of the wall time, same digest); GR_PAR_EVAL=0 turns it off.
    lm::PAR_EVAL.store(rounds && std::env::var("GR_PAR_EVAL").map(|v| v != "0").unwrap_or(true), std::sync::atomic::Ordering::Relaxed);
    let mut cfg = Config { rounds, follow, generations: i("generations", 100), settings, rng_seed, trace: arg(&args, "--trace").map(|p| std::fs::File::create(p).expect("trace file")) };
    let vol = NormalGridVolume::new(Path::new(grid_path), sparse);
    let sched_log = std::env::var("GR_SCHED_LOG").ok();
    let r8_log = std::env::var("GR_R8_LOG").ok();
    grow::R8_LOG_ON.store(r8_log.is_some(), std::sync::atomic::Ordering::Relaxed);
    grow::SCHED_ON.store(sched_log.is_some(), std::sync::atomic::Ordering::Relaxed);
    let sched_begin = grow::sched_now();
    let t0 = std::time::Instant::now();
    let grown = match kernel.as_str() {
        "exact" => grow::grow_sequential::<ncp::fast::Step2>(seed, &mut cfg, &vol),
        "red" => grow::grow_sequential::<ncp::fast::Step2b>(seed, &mut cfg, &vol),
        _ => grow::grow_sequential::<ncp::fast::Step3>(seed, &mut cfg, &vol),
    };
    let elapsed = t0.elapsed().as_secs_f64();
    if let Some(p) = r8_log {
        std::fs::write(p, grow::R8_LOG.lock().unwrap().join("\n") + "\n").unwrap();
    }
    if let Some(p) = sched_log {
        let mut out = format!("G {} {} {}\n", sched_begin, grow::sched_now(), rayon::current_num_threads());
        for r in grow::SCHED_PHASES.lock().unwrap().iter() {
            out.push_str(&format!("P {} {} {} {}\n", r[0], r[1], r[2], r[3]));
        }
        for r in grow::SCHED_TASKS.lock().unwrap().iter() {
            out.push_str(&format!("T {} {} {} {}\n", r[0], r[1], r[2], r[3]));
        }
        std::fs::write(p, out).unwrap();
    }
    if let Some(fl) = &cfg.follow {
        // Per solve, from the C++ state: the largest vertex difference, the costs and the iterations.
        let mut out = String::from("kind,radius,max_vertex_diff,cost_rust,cost_cpp,iterations_rust,iterations_cpp\n");
        for r in &fl.report {
            out.push_str(&format!("{},{},{:.6e},{:.12e},{:.12e},{},{}\n", r.0, r.1, r.2, r.3, r.4, r.5, r.6));
        }
        std::fs::write(Path::new(&target).with_extension("follow.csv"), out).unwrap();
        println!("follow: {} solves compared, {} trace events", fl.report.len(), fl.events.len());
    }
    save(&grown, Path::new(&target), &name, step as f64, voxelsize, seed, elapsed);
    println!("grow time {:.3} s, slices opened {}", elapsed, vol.slices_open());
    #[cfg(feature = "alloc-stats")]
    alloc_stats::report();
    // TEST ONLY: GR_SLICE_LIST=<file> writes the slices that the run asked for ("plane index exists").
    if let Ok(p) = std::env::var("GR_SLICE_LIST") {
        std::fs::write(p, vol.asked().iter().map(|(d, i, e)| format!("{} {} {}\n", d, i, *e as i32)).collect::<String>()).unwrap();
    }
    let ld = |a: &std::sync::atomic::AtomicU64| a.load(std::sync::atomic::Ordering::Relaxed);
    let names = ["radius 1", "radius 3", "radius 8", "whole patch", "one point"];
    let line: Vec<String> = (0..5).map(|k| format!("{} {:.2} s / {}", names[k], ld(&grow::STATS[2 * k]) as f64 * 1e-9, ld(&grow::STATS[2 * k + 1]))).collect();
    println!("solve time summed over threads: {}", line.join("; "));
    println!("local solves, summed over threads: problem build {:.2} s; first evaluation {:.2} s; rest {:.2} s", ld(&grow::SPLIT[0]) as f64 * 1e-9, ld(&grow::SPLIT[1]) as f64 * 1e-9, ld(&grow::SPLIT[2]) as f64 * 1e-9);
    println!("steps of all solves: accepted {}; rejected {}; of these rejected before the first accepted step {}; solves {}", ld(&lm::STEPS[0]), ld(&lm::STEPS[1]), ld(&lm::STEPS[2]), ld(&lm::STEPS[3]));
    println!("payload cache: hits {}; misses {}; time of the misses {:.2} s", ld(&ncp::fast::PROF[0]), ld(&ncp::fast::PROF[1]), ld(&ncp::fast::PROF[2]) as f64 * 1e-9);
    println!("miss time parts: slice query {:.2} s; path filter {:.2} s; copy and store {:.2} s; slice queries from the store memo {}, built {}", ld(&ncp::fast::PROF_PARTS[0]) as f64 * 1e-9, ld(&ncp::fast::PROF_PARTS[1]) as f64 * 1e-9, ld(&ncp::fast::PROF_PARTS[2]) as f64 * 1e-9, ld(&ncp::grid::PROF_QUERY[0]), ld(&ncp::grid::PROF_QUERY[1]));
    println!("invalid steps: one-point solves {} (factorisation) + {} (model change); local solves {} + {}; solves ended by 5 invalid steps {}", ld(&lm::INVALID[0]), ld(&lm::INVALID[1]), ld(&lm::INVALID[2]), ld(&lm::INVALID[3]), ld(&lm::INVALID[4]));
    for (c, name) in ["one-point", "radius 1", "radius 3", "radius 8 and larger"].iter().enumerate() {
        let f: Vec<u64> = lm::FIRST[c].iter().map(ld).collect();
        let n: Vec<u64> = lm::LASTREJ[c].iter().map(ld).collect();
        let e: Vec<u64> = lm::END[c].iter().map(ld).collect();
        println!("HIST {}: first accepted step after k rejected steps, k = 0..23: {:?}; no accepted step, by number of rejected steps: {:?}; their end: function tolerance {}, minimum radius {}, gradient {}, iteration limit {}, invalid steps {}", name, f, n, e[0], e[1], e[2], e[3], e[4]);
    }
    println!("slice files: opened {}; read {:.1} MB; time {:.2} s; process threads in the pool {}", ld(&ncp::grid::PROF_OPEN[0]), ld(&ncp::grid::PROF_OPEN[1]) as f64 / 1e6, ld(&ncp::grid::PROF_OPEN[2]) as f64 * 1e-9, rayon::current_num_threads());
    println!("rounds: candidates {} rounds / {} items; radius 8: {} rounds / {} items", ld(&grow::ROUNDS[0]), ld(&grow::ROUNDS[1]), ld(&grow::ROUNDS[2]), ld(&grow::ROUNDS[3]));
}
