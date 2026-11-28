# growpatch-rs

growpatch-rs grows a surface patch from a seed point in a normal grid. It follows the seed mode of VC3D GrowPatch (`vc_grow_seg_from_seed` in [ScrollPrize/villa](https://github.com/ScrollPrize/villa), directory `volume-cartographer`). It accepts the same command line and writes the same tifxyz layout. Its `meta.json` has fewer fields than the GrowPatch one (type, format, uuid, name, scale, bbox, area_vx2, area_cm2, seed, max_gen, source, elapsed_time_s).

This is version **rc3**. Changes since rc1, all with the same output (same digests on every gate workload, on macOS and Linux, at every thread count):
- the generations overlap from generation 12 on, so more solves run at once;
- whole-program optimisation in the release profile (`lto = "fat"`, `codegen-units = 1`, `panic = "abort"`), and an optional profile-guided build (`grower/scripts/build-pgo.sh`);
- a smaller path-cache entry (the grower kernels do not use one of the two segment layouts, which no longer takes inline space): less memory and less copying in batches;
- an optional allocation counter for profiling (`--features alloc-stats`, off by default, no extra dependency).

It is not a byte-identical copy of GrowPatch. It solves each local problem as GrowPatch does, within the bounds in the results table below. For full patches, every measure of gate 2A is inside the bounds that its rule made from the spread of GrowPatch against itself.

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

Test options, not for normal use: `--trace FILE` and `--follow FILE` (both force the sequential order), and `--term-costs STATE RADIUS ROW COLUMN`. The build feature `alloc-stats` prints allocation counts per solve class at the end of a run (profiling only; it slows the program). Environment variables whose names start with `GR_` turn on test records and test switches. They are off by default, and they change no output unless they are set.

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

You need a Rust toolchain (stable, edition 2021). The release was built and checked with rustc 1.99.0 and cargo 1.99.0 on macOS (Apple M4 Pro), with `cargo build --release --locked` in a new target directory. On the tutorial seed (30 generations, `--order rounds`, kernel `fast`), the run adds 3,360 vertices (0.972103 cm²), and the sha256 of `x.tif`, `y.tif` and `z.tif` joined in that order begins with `e12e3a6ccd09a300` on macOS arm64, at 1 and at 10 threads. This is the digest of the gate 3 run. On Linux x86-64 the digest begins with `18ab7201513ddd72`. A third machine can give a third digest (see limits).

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

**Optional profile-guided build.** `grower/scripts/build-pgo.sh <normal grid folder> [x y z]` builds an instrumented grower, runs it on one patch of your grid (default: the tutorial seed of PHerc. 1447) in both orders, and builds the grower again with that profile into `grower/target-pgo/release/grower`. It needs the `llvm-tools` component of your Rust toolchain. The output is the same as the plain build; the time is 3 to 9 % lower in our tests (table below).

## Batch use: many short patches

For a batch of many short patches (for example the ring growth of a whole area), run **one process per core, each with `--threads 1`**, rather than fewer processes with more threads. A short patch has little parallel work inside it, so extra threads in one process help little, and separate processes use the cores fully. The output of a patch does not depend on the thread count (`--order rounds`), so the split changes the time, not the result.

Measured on a Linux PC (AMD Ryzen 5 5600X, 6 cores / 12 threads): the same 24 ring patches of PHerc. 0800 (15 generations, round order, kernel `fast`), the same thread budget split two ways, 3 alternated runs, wall time until the last output was written. All 18 runs gave the same output for the 24 patches.

| Thread budget | 1 process | 2 processes | Change |
|---|---|---|---|
| 2 | 1 × 2 threads: 19.5 – 20.1 s | 2 × 1 thread: 16.6 – 17.1 s | −15 % |
| 6 | 1 × 6 threads: 17.1 – 17.3 s | 2 × 3 threads: 9.4 – 9.5 s | −45 % |
| 12 | 1 × 12 threads: 19.7 – 20.1 s | 2 × 6 threads: 9.4 – 9.6 s | −52 % |

One process of a 15-generation ring patch took 761 to 820 MB of resident memory at its peak, from 1 to 12 threads. Most of it is mapped slice pages, which processes on one machine share through the file cache; plan about 1 GB per process (grower and a calling script).

`bench/bench.py` downloads only the public data that one benchmark needs and times the grower (see `bench/README.md`).

## Results

All gates are in `docs/GATES.md`. Each rule was fixed and hashed before its first run. The data are public: PHerc. 1447 and PHerc. 0800 with the m7 normal grids of the Vesuvius Challenge. The GrowPatch reference is villa commit a7d4f88 at one thread, with no grid-cache eviction.

| Gate | Question | Result |
|---|---|---|
| 1, first rule | Same vertices as GrowPatch after one generation, within 0.05 voxel? | **Fail.** The bound was wrong: two builds of GrowPatch (macOS and Linux) already differ by 0.12 to 0.17 voxel after one generation, and a perturbation of 1e-7 voxel grows to 1 voxel. The rule was replaced before any run on new seeds. |
| 1, second rule | Same solve result as GrowPatch, problem by problem, and the same set of valid cells in a free run? (PHerc. 1447, 3 new seeds) | **Pass** on Mac and on Linux. One-point solves within 1e-6 voxel. At least 192 of 193 local solves per seed within 0.05 voxel and 1 % cost. 9 of 9 cross tests within 1e-6 relative cost. |
| 1b | The same on the ring-growth workload (PHerc. 0800, 3 seeds) | First run: **fail** in the cross test (2 of 9 picks at 1.1e-6 and 1.2e-6 relative cost, bound 1e-6). Cause: the loop tested the parameter tolerance before the first accepted step, and Ceres does not. After the repair: **pass** on Mac and on Linux. |
| 2A | Full patches as good as GrowPatch patches? (PHerc. 1447: 6 held-out seeds at 30 generations, tutorial seed at 35) | **Pass.** All measures inside the bounds made from 7 GrowPatch variants (perturbation, random seed, Linux, threads): share of vertices near the published winding at least the lowest GrowPatch value minus 2 points, area inside the GrowPatch range ± 2 %, distance to the GrowPatch patch at most 1.5 × the largest variant. On one seed the median distance (0.178 voxel) is just above the largest variant (0.174) and inside the bound. |
| 2B | Ring growth from segments as good as GrowPatch? (PHerc. 0800, 3 areas, blind geometry check) | **Pass.** Clean one-sheet area 2.24 cm² (round order) and 3.46 cm² (sequential order), against 1.31 to 2.80 cm² for four GrowPatch runs. |
| 3 | Faster end to end than GrowPatch? (Mac, two shapes of work) | **Fail as written.** One patch: pass (2.2× to 2.3× faster than GrowPatch at one thread, 1.6× to 1.7× faster than GrowPatch with open PR #2602 and a query-cache change). A batch of 24 ring patches, 10 processes at once: **fail** (1.13× faster than GrowPatch, but 1.35× slower than GrowPatch with #2602 and the cache change). Cause: each process read every slice file whole into its own memory. |
| 3b | The batch shape again, after the change to memory-mapped slice files (same patches, same output digests) | **Pass.** 2.58× faster than GrowPatch, 1.83× faster than GrowPatch with #2602 and the cache change. The gate 3 verdict stays in the record. |

Times of gate 3 (Mac, Apple M4 Pro, median of 5 runs, wall time of the whole command, tutorial seed of PHerc. 1447):

| Case | GrowPatch | GrowPatch with #2602 and the cache change | growpatch-rs |
|---|---|---|---|
| 30 generations, 1 thread | 12.97 s | 9.24 s | 5.79 s |
| 70 generations, 1 thread | 38.08 s | 27.70 s | 16.69 s |
| 30 generations, 10 threads | 13.18 s (1 thread, see limits) | 9.34 s (1 thread) | 2.32 s |
| 70 generations, 10 threads | 38.52 s (1 thread) | 27.47 s (1 thread) | 6.19 s |

These grower times are from the gate 3 binary. Gate 3b used a newer binary. Their outputs are equal to those of rc3 on every gate workload.

**Times of rc3** (Mac, Apple M4 Pro, a quiet machine, 5 alternated runs per case, median and range, wall time of the whole command, tutorial seed; all builds give the same digests). rc1 is the previous release, "rc3" is the plain build of this release, "rc3, PGO" the optional profile-guided build:

| Case | rc1 | rc3 | rc3, PGO |
|---|---|---|---|
| 30 generations, 1 thread | 4.74 s (4.72 – 4.77) | 4.73 s (4.70 – 4.80) | 4.35 s (4.34 – 4.37) |
| 30 generations, 10 threads | 1.55 s (1.53 – 1.62) | 1.48 s (1.47 – 1.61) | 1.50 s (1.38 – 1.59) |
| 70 generations, 1 thread | 14.03 s (13.99 – 14.04) | 14.06 s (13.98 – 14.75) | 13.00 s (12.94 – 13.03) |
| 70 generations, 10 threads | 3.59 s (3.50 – 4.00) | 3.91 s (3.30 – 4.24) | 3.27 s (3.18 – 3.40) |

The rc3 and rc1 columns come from two sessions of runs on the same machine; at 10 threads the ranges overlap widely, so these medians do not show a difference. The PGO column was measured without the smaller path-cache entry, which does not change the time of one patch (next paragraph).

**The smaller path-cache entry** (5,992 → 3,936 bytes) shows in batches and in memory, not in the time of one patch. Linux PC above, 3 alternated runs against the build without it, median: tutorial at 70 generations 19.93 → 19.63 s at 1 thread and 5.56 → 5.36 s at 6 threads; the 24 ring patches as 2 processes × 3 threads 9.53 → 8.98 s (−5.8 %); peak resident memory 1,725 → 1,668 MB (70 generations, 6 threads) and 965 → 831 MB (ring patches).

## Limits

- **Not byte-identical to GrowPatch.** On every recorded call, kernel `exact` gives the same bits as the C++ loss compiled without fused multiply-add, and kernels `fast` and `red` differ from it by at most 9.5e-10 relative. The shipped C++ builds fuse multiply-add: against them the derivative values differ by up to 2.9e-3 relative, and the macOS and Linux C++ builds also differ from each other in that way. Small differences grow over generations, as they do in GrowPatch between two runs (see `docs/CXX-VARIABILITY.md`). On hard seeds a 1e-7 change moves the GrowPatch result by up to 28 points of the reference score.
- **Outputs differ between machines.** A full patch on macOS and a full patch on Linux are not the same bytes. The probable cause is the system logarithm function of the Cauchy loss: by a search of the source it is the only math-library call on the default path (square roots are exact by the IEEE rule). No run has confirmed this cause. Between two Macs with different macOS versions (same arm64 binary) the round order gave the same bytes on every tested workload, but the sequential order did not; this also points to the system math library.
- **Same output at every thread count on one machine** with `--order rounds`: checked at 1, 2, 5, 6 and 10 threads on two Macs, and at 1, 6 and 12 threads on Linux.
- **GrowPatch on macOS has no OpenMP threads.** The project links an OpenMP stub there, as its public macOS release does. So the GrowPatch times at "10 threads" in the table above are one-thread times. They say nothing about threaded GrowPatch. On a Linux PC (6 cores, 12 threads, single runs under load), threaded GrowPatch with #2602 and the cache change took 4.8 to 5.3 s at 30 generations and 12.3 to 12.6 s at 70 generations, against 4.7 s and 10.0 s for the grower of gate 3.
- **Tested scope:** two scrolls (PHerc. 1447 and PHerc. 0800), seed mode with the public m7 normal grids, `step_size` 20, patches up to 70 generations. Other scrolls, grids or step sizes are not tested.
- **Linear solver:** Ceres uses a dense QR for the one-point solve and a sparse Cholesky for the other solves. The grower uses one envelope Cholesky of the normal equations for all solves. No factorisation failed on the tested workloads.
- **One unsafe block:** the read-only memory map of a slice file (`ncp/src/grid.rs`).

## Licence

GPL-3.0-or-later (see `LICENSE`). The grower ports code from Volume Cartographer, whose notice grants the GNU GPL version 3 "or (at your option) any later version". `NOTICE` names the sources and lists the dependencies with their licences.
