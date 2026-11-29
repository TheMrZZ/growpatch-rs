# growpatch-rs

**A Rust reimplementation of the seed mode of VC3D GrowPatch: 2x faster on average, with identical quality.**

## Benchmarks

All times are wall time of the whole command, median of 5 runs, on public data (the m7 normal grids of PHerc. 1447 and PHerc. 0800). "GrowPatch" is VC3D at villa commit a7d4f88; "GrowPatch + #2602" adds the open PR #2602 and a query-cache change.

**One patch** (Mac, Apple M4 Pro, tutorial seed of PHerc. 1447, one thread):

| Case | GrowPatch | GrowPatch + #2602 | growpatch-rs | Speed-up |
|---|---:|---:|---:|---:|
| 30 generations | 12.97 s | 9.24 s | 5.79 s | 2.2x (1.6x) |
| 70 generations | 38.08 s | 27.70 s | 16.69 s | 2.3x (1.7x) |

With threads, growpatch-rs takes 2.32 s (30 generations) and 6.19 s (70 generations) at 10 threads on the same Mac. GrowPatch has no OpenMP threads in its macOS build. On a Linux PC (Ryzen 5 5600X), threaded GrowPatch + #2602 took 4.8 to 5.3 s and 12.3 to 12.6 s, against 4.7 s and 10.0 s for growpatch-rs (single runs under load).

**A batch of short patches** (Mac, 24 ring patches of PHerc. 0800, 10 processes at once, growpatch-rs in sequential order inside each patch): GrowPatch 9.59 s, GrowPatch + #2602 6.79 s, growpatch-rs 3.72 s, so 2.58x and 1.83x faster.

**Batch split.** For many short patches, run one process per core with `--threads 1`. On a Linux PC with 12 threads, 2 processes x 6 threads finished the same 24 patches in 9.4 to 9.6 s, against 19.7 to 20.1 s for 1 process x 12 threads, with the same output (details below).

**Quality.** It is not a byte-identical copy of GrowPatch. On six held-out PHerc. 1447 seeds, every quality measure (share of the surface near the published winding, area, distance to the GrowPatch patch) is inside the spread of GrowPatch against itself. See "Validation" and `docs/GATES.md`.

## What it is

growpatch-rs grows a surface patch from a seed point in a normal grid. It follows the seed mode of VC3D GrowPatch (`vc_grow_seg_from_seed` in [ScrollPrize/villa](https://github.com/ScrollPrize/villa), directory `volume-cartographer`). It accepts the same command line and writes the same tifxyz layout. Its `meta.json` has fewer fields than the GrowPatch one (type, format, uuid, name, scale, bbox, area_vx2, area_cm2, seed, max_gen, source, elapsed_time_s).

It solves each local problem as GrowPatch does, within the bounds in the validation table below, but it is not a byte-identical copy of GrowPatch. It runs the solves of one generation in parallel, overlaps consecutive generations, and maps the slice files into memory.

## Scope

**What it does**

- Mode: `seed` only. The seed is an explicit point (`--seed x y z`).
- Input: a normal grid (`normal_grid_path`), as made by the VC3D normal-grid tools, for example the public m7 normal grids of the Vesuvius Challenge.
- Losses:
  - distance;
  - straight;
  - symmetric Dirichlet, with a Cauchy loss of scale 1;
  - normal grid, with snap.
- Default weights: distance 1, straight 0.2, symmetric Dirichlet 1, normal 10, snap 0.1. The parameter keys are those of GrowPatch: `dist_weight`, `straight_weight`, `sdir_weight`, `normal_weight`, `snap_weight`.
- Limits: `z_min`, `z_max`, `y_min`, `y_max`, `x_min`, `x_max`.
- Solver: a trust-region Levenberg-Marquardt loop that follows Ceres Solver 2.2.0 step by step, with Jacobi scaling. The local solves use the Ceres default tolerances. The one-point solve of a candidate uses the two values that GrowPatch sets: function tolerance 1e-3 and at most 200 iterations. It has one deviation from Ceres: a solve stops after 10 rejected steps that have no accepted step before them. See `docs/GATES.md`.
- Output: tifxyz (`x.tif`, `y.tif`, `z.tif` as float32, `generations.tif`, `meta.json`).

**What it does not do**

- No volume losses. The program does not read the volume: `--volume` is accepted and ignored.
- No resume mode and no expansion mode.
- No inpaint, no corrections, no neural tracer.
- No reference surface, no ray loss, no growth scale, no seed anchor, no masks, no snapshots.

The program stops with an error if the parameters ask for one of these (`resume_opt`, `inpaint`, `neural_socket`, `reference_surface`, `growth_scale`, `seed_anchor_xyz`, `growth_directions`, `rewind_gen`, `cell_reopt_mode`, or a `mode` other than `seed`).

## Command line

The command line of `vc_grow_seg_from_seed` works unchanged:

```
grower --volume <ignored> --params params.json --seed X Y Z \
       --target-dir out --segment-name patch --rng-seed 1447
```

| Option | Meaning |
|---|---|
| `--params FILE` | Needed. JSON parameter file (keys below). |
| `--seed X Y Z` | Needed. Seed point in voxels. |
| `--target-dir DIR` | Needed. Output folder. The output files go into this folder. |
| `--segment-name NAME` | Name in `meta.json` (default `segment`). |
| `--rng-seed N` | Seed of the random offsets (default 0). With `--order rounds` the grower uses its own random offsets (a hash of the seed, the generation and the cell), so the same `--rng-seed` gives another patch than GrowPatch. Only `--order sequential` uses the GrowPatch random sequence. |
| `--order rounds` | Default. Candidates in a fixed tile order. The output is the same at every thread count on one machine. |
| `--order sequential` | The candidate order of one-thread GrowPatch, with the GrowPatch random sequence. Use it for a comparison with GrowPatch. |
| `--threads N` | Number of threads (default: all cores). |
| `--kernel fast` | Default normal-grid kernel. Any word other than `exact` or `red` also gives `fast`. |
| `--kernel exact` | The kernel that gives the same values as the C++ code when that code is compiled without fused multiply-add. |
| `--kernel red` | An intermediate kernel, kept for tests: the derivative in the 4 coordinates of the 2-D edge with a chain rule, without the SIMD sums of the fast kernel. |

The program does not read `--volume` or any other unknown option, and gives no error for them.

Test options, not for normal use: `--trace FILE` and `--follow FILE` (both force the sequential order), and `--term-costs STATE RADIUS ROW COLUMN`. Environment variables whose names start with `GR_` turn on test records and test switches. They are off by default, and they change no output unless they are set.

**Parameter keys that the program reads**

| Key | Default |
|---|---|
| `mode` | `seed` (the only accepted value) |
| `normal_grid_path` | needed |
| `generations` | 100 |
| `step_size` | the `spiral-step` of the grid metadata; it must be equal to that value, or the program stops |
| `dist_weight`, `straight_weight`, `sdir_weight`, `normal_weight`, `snap_weight` | 1.0, 0.2, 1.0, 10, 0.1 |
| `z_min`, `z_max`, `y_min`, `y_max`, `x_min`, `x_max` | no limit |
| `voxelsize` | 1.0 (used only for the area in cm² in `meta.json`) |

The keys `resume_opt`, `inpaint`, `neural_socket`, `reference_surface`, `growth_scale`, `seed_anchor_xyz`, `growth_directions`, `rewind_gen` and `cell_reopt_mode` stop the program with an error. **Every other key is ignored without a message**, for example `thread_limit`, `cache_size` and `min_area_cm`. This is a limit: a GrowPatch parameter file can contain keys that change GrowPatch but not this grower. The thread count comes from `--threads`, not from `thread_limit`.

**Normal grid folder:** `metadata.json` (keys `spiral-step` and `sparse-volume`) and the folders `xy/`, `xz/` and `yz/` with `%06d.grid` slice files, GridStore format version 3 only. A slice file that the run asks for and that does not exist is treated as an empty slice, so an incomplete copy of a grid gives a different result.

**Output:** `x.tif`, `y.tif`, `z.tif` (float32, −1 for an empty cell), `generations.tif` and `meta.json`, in the target folder.

At the end of a run the program prints counters (solve times, cache hits, step histograms). They are debug output, they do not change the result, and their format can change.

## Build and run

You need a Rust toolchain (stable, edition 2021). The release was built and checked with rustc 1.99.0 and cargo 1.99.0 on macOS (Apple M4 Pro), with `cargo build --release --locked` in a new target directory. On the tutorial seed (30 generations, `--order rounds`, kernel `fast`), the run adds 3,360 vertices (0.972103 cm²), and the sha256 of `x.tif`, `y.tif` and `z.tif` joined in that order begins with `e12e3a6ccd09a300` on macOS arm64, at 1 and at 10 threads. On Linux x86-64 the digest begins with `18ab7201513ddd72`. A third machine can give a third digest (see limits).

```
cd grower
cargo build --release --locked
./target/release/grower --params params.json --seed 3868 2727 12409 \
    --target-dir out --segment-name patch --rng-seed 1447
```

**Data for this command.** `bench/bench.py` (see `bench/README.md`) downloads the public normal-grid slices that the tutorial seed needs (2,697 files, about 1.9 GB) into `bench/data/normal-grids`, and writes the parameter file `bench/data/params-30.json` for the tutorial run. Use that file as `params.json`. Its main keys are:

```
{"mode": "seed", "generations": 30, "step_size": 20, "voxelsize": 8.64,
 "z_min": 11520, "z_max": 13440, "normal_grid_path": "<absolute path of bench/data/normal-grids>"}
```

The download prints no progress. It can take more than half an hour on a home connection.

The grower depends on the kernel crate `../ncp` as a path dependency. Keep the two folders side by side. The release profile keeps debug information (`debug = true`) for profiling, so the binary is larger than a build without it.

**Optional profile-guided build.** `grower/scripts/build-pgo.sh <normal grid folder> [x y z]` builds an instrumented grower, runs it on one patch of your grid (default: the tutorial seed of PHerc. 1447) in both orders, and builds the grower again with that profile into `grower/target-pgo/release/grower`. It needs the `llvm-tools` component of your Rust toolchain. The output is the same as the plain build. On the tutorial seed (Mac, 5 alternated runs) it is 7 to 8 % faster at one thread (4.35 s against 4.73 s at 30 generations, 13.00 s against 14.06 s at 70 generations).

The build feature `alloc-stats` prints allocation counts per solve class at the end of a run. It is for profiling only and slows the program.

## Batch use: many short patches

For a batch of many short patches (for example the ring growth of a whole area), run **one process per core, each with `--threads 1`**, rather than fewer processes with more threads. A short patch has little parallel work inside it, so extra threads in one process help little, and separate processes use the cores fully. The output of a patch does not depend on the thread count (`--order rounds`), so the split changes the time, not the result.

Measured on a Linux PC (AMD Ryzen 5 5600X, 6 cores / 12 threads): the same 24 ring patches of PHerc. 0800 (15 generations, round order, kernel `fast`), the same thread budget split two ways, 3 alternated runs, wall time until the last output was written. All 18 runs gave the same output for the 24 patches.

| Thread budget | 1 process | 2 processes | Change |
|---|---|---|---|
| 2 | 1 x 2 threads: 19.5 to 20.1 s | 2 x 1 thread: 16.6 to 17.1 s | −15 % |
| 6 | 1 x 6 threads: 17.1 to 17.3 s | 2 x 3 threads: 9.4 to 9.5 s | −45 % |
| 12 | 1 x 12 threads: 19.7 to 20.1 s | 2 x 6 threads: 9.4 to 9.6 s | −52 % |

One process of a 15-generation ring patch took 761 to 820 MB of resident memory at its peak, from 1 to 12 threads. Most of it is mapped slice pages, which processes on one machine share through the file cache; plan about 1 GB per process (grower and a calling script).

`bench/bench.py` downloads only the public data that one benchmark needs and times the grower (see `bench/README.md`).

## Validation

Each test rule was fixed and hashed before its first run; the full record, with the rules and every result, is in `docs/GATES.md`. The data are public: PHerc. 1447 and PHerc. 0800 with the m7 normal grids of the Vesuvius Challenge. The GrowPatch reference is villa commit a7d4f88 at one thread, with no grid-cache eviction.

| Test | Question | Result |
|---|---|---|
| Solve by solve | Same solve result as GrowPatch, problem by problem, and the same set of valid cells in a free run? (PHerc. 1447, 3 seeds; PHerc. 0800 ring growth, 3 seeds) | **Pass** on Mac and on Linux. One-point solves within 1e-6 voxel. At least 192 of 193 local solves per seed within 0.05 voxel and 1 % cost. Cross tests within 1e-6 relative cost. |
| Full patches | As good as GrowPatch patches? (PHerc. 1447: 6 held-out seeds at 30 generations, tutorial seed at 35) | **Pass.** All measures inside the bounds made from 7 GrowPatch variants (perturbation, random seed, Linux, threads): share of vertices near the published winding at least the lowest GrowPatch value minus 2 points, area inside the GrowPatch range ± 2 %, distance to the GrowPatch patch at most 1.5 x the largest variant. |
| Ring growth | Ring growth from segments as good as GrowPatch? (PHerc. 0800, 3 areas, blind geometry check) | **Pass.** Clean one-sheet area 2.24 cm² (round order) and 3.46 cm² (sequential order), against 1.31 to 2.80 cm² for four GrowPatch runs. |
| Speed | Faster end to end than GrowPatch? (Mac, one patch and a batch of 24 ring patches) | **Pass.** See "Benchmarks". |

The tests compare growpatch-rs with the spread of GrowPatch against itself, not byte for byte, because GrowPatch itself is not stable to that level (see "Limits").

## Limits

- **Not byte-identical to GrowPatch.** On every recorded call, kernel `exact` gives the same bits as the C++ loss compiled without fused multiply-add, and kernels `fast` and `red` differ from it by at most 9.5e-10 relative. The shipped C++ builds fuse multiply-add: against them the derivative values differ by up to 2.9e-3 relative, and the macOS and Linux C++ builds also differ from each other in that way. Small differences grow over generations, as they do in GrowPatch between two runs (see `docs/CXX-VARIABILITY.md`). On hard seeds a 1e-7 change moves the GrowPatch result by up to 28 points of the reference score.
- **Outputs differ between machines.** A full patch on macOS and a full patch on Linux are not the same bytes. The probable cause is the system logarithm function of the Cauchy loss: by a search of the source it is the only math-library call on the default path (square roots are exact by the IEEE rule). No run has confirmed this cause. Between two Macs with different macOS versions (same arm64 binary) the round order gave the same bytes on every tested workload, but the sequential order did not; this also points to the system math library.
- **Same output at every thread count on one machine** with `--order rounds`: checked at 1, 2, 5, 6 and 10 threads on two Macs, and at 1, 6 and 12 threads on Linux.
- **GrowPatch on macOS has no OpenMP threads.** The project links an OpenMP stub there, as its public macOS release does. So GrowPatch on macOS always runs on one thread. On a Linux PC (6 cores, 12 threads, single runs under load), threaded GrowPatch with #2602 and the cache change took 4.8 to 5.3 s at 30 generations and 12.3 to 12.6 s at 70 generations, against 4.7 s and 10.0 s for growpatch-rs.
- **Tested scope:** two scrolls (PHerc. 1447 and PHerc. 0800), seed mode with the public m7 normal grids, `step_size` 20, patches up to 70 generations. Other scrolls, grids or step sizes are not tested.
- **Linear solver:** Ceres uses a dense QR for the one-point solve and a sparse Cholesky for the other solves. The grower uses one envelope Cholesky of the normal equations for all solves. No factorisation failed on the tested workloads.
- **One unsafe block:** the read-only memory map of a slice file (`ncp/src/grid.rs`).

## Licence

GPL-3.0-or-later (see `LICENSE`). The grower ports code from Volume Cartographer, whose notice grants the GNU GPL version 3 "or (at your option) any later version". `NOTICE` names the sources and lists the dependencies with their licences.
