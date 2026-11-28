# Gates of growpatch-rs

Each gate had a written rule, fixed and hashed (sha256) before its first run. A rule did not change after its first run. A failed gate stays in this record with its numbers. A repair is stated, and all runs of the gate were made again after it.

## Common setup

- **Reference:** VC3D GrowPatch, villa commit a7d4f884 (`vc_grow_seg_from_seed`), one thread (`OMP_NUM_THREADS=1`), grid cache large enough not to evict (`VC_GRID_CACHE_BYTES=17179869184`), `--rng-seed 1447`. For the per-solve tests, a build of the same commit with test hooks that change no value when they are off. The build of the same commit without hooks gives the same bytes.
- **Data:** public data of the Vesuvius Challenge.
  - PHerc. 1447 (volume 20250521151220): m7 normal grid, `step_size` 20, `z_min` 11520, `z_max` 13440, default weights.
  - PHerc. 0800 (volume 20250521135224): m7 normal grid, no z limits.
- **Seeds, PHerc. 1447:** tutorial seed 3868 2727 12409. Six held-out seeds on the published windings w058 and w060:

| Seed | x y z |
|---|---|
| w058-0 | 3711 4017 12786 |
| w058-1 | 4413 3860 12851 |
| w058-2 | 3764 3908 12917 |
| w060-0 | 2975 2839 12496 |
| w060-1 | 2977 4304 12297 |
| w060-2 | 5146 3458 12233 |

- **Seeds, PHerc. 0800 (ring growth):** P1 = 3681 4656 11245, P2 = 3133 5199 11084, P3 = 4420 4891 11869. These are the seed points of the first accepted ring patch in three one-sheet areas.
- **Machines:**
  - a Mac (Apple M4 Pro, macOS, Homebrew clang);
  - a Linux PC (x86-64, 6 cores / 12 threads, GCC). Its GrowPatch build has OpenMP. The macOS GrowPatch build links an OpenMP stub and runs on one thread.

## Gate 1, first rule: FAIL

Rule sha256 2eb9a601…

- **Question:** after one generation, are all vertices within 0.05 voxel of the GrowPatch vertices, with the same set of valid cells?
- **Runs:** tutorial seed, w058-0 and w060-2, `generations` 3, order `sequential` with the GrowPatch random sequence.
- **Result:** the valid cells are equal, but the vertices are not within the bound (maximum 23.4, 0.37 and 5.43 voxels). **Fail.**
- **Reason:** the bound was wrong. Two builds of GrowPatch of the same commit (macOS and Linux), with the same command, already differ by 0.115 to 0.170 voxel after one generation on two of the three seeds (the third agrees). A perturbation of 1e-7 voxel in four seed vertices gives up to 1.0 voxel after one generation (tutorial seed 0.99 to 1.01, w058-0 0.18 to 0.73, w060-2 0.01). A free run cannot meet 0.05 voxel per vertex.
- The rule was replaced by the second rule before any run on new seeds.

## Gate 1, second rule: PASS

Rule sha256 ab69b0bd…

- **Question:** does the grower solve each problem as GrowPatch does, and does a free run keep the same set of valid cells?
- **Seeds:** w058-2, w060-0, w060-1 (no grower run on them before the rule).
- **Kernels:** kernel `exact` decides; kernel `fast` is reported.
- **(a) Follow mode, `generations` 6.** Before each solve the grower takes the GrowPatch state.
  - Every one-point solve must be within 1e-6 voxel.
  - At least 99 % of the local solves must have every moved vertex within 0.05 voxel, and a final cost not higher than 1.01 × the GrowPatch cost.
- **(b) Cross test, `generations` 3.** Three solves per seed are picked: the first one above 0.05 voxel, the largest difference, and the last solve. GrowPatch then solves from the grower state. Pass: cost within 1e-6 relative, and vertices within 0.05 voxel.
- **(c) Free run, `generations` 3 and 6:** the set of valid cells must be equal. The distance to the surface is reported, with no bound.

| Part | Mac | Linux |
|---|---|---|
| (a) one-point solves, largest difference | 7.0e-9 voxel | 7.2e-10 voxel |
| (a) local solves inside both conditions | 193 of 193 on each seed | 193, 192, 193 of 193 |
| (b) cross test | 9 of 9 picks, cost within 5.8e-8 relative | 9 of 9 picks, cost within 5.8e-8 relative |
| (c) valid cells | equal in all cases | equal in all cases |

**Pass** on both machines.

## Gate 1b: FAIL, then PASS after one repair

Rule sha256 61463176…

- **Question:** the same as gate 1, second rule, on the ring-growth workload: PHerc. 0800, seeds P1 to P3, one thread. A 15-generation free run is reported with no bound.
- **First run:** parts (a) and (c) pass. Part (b) fails: 2 of 9 picks had a relative cost difference of 1.14e-6 and 1.21e-6, against the bound of 1e-6.
- **Cause:** the trust-region loop tested the parameter tolerance at every step. Ceres tests it only after at least one successful step (`atleast_one_successful_step && ParameterToleranceReached()` in `trust_region_minimizer.cc`). One condition was added, and gates 1 and 1b were run again in full, with no change of seeds or bounds.
- **Second run:** pass. One-point solves within 9.1e-10 voxel. 193 of 193 local solves inside on each seed. 9 of 9 picks, cost within 3.1e-8 relative. Valid cells equal in all 18 cases.
- **Free run at 15 generations, distance to the GrowPatch surface** (median / 90th percentile / maximum, in voxels):

| Seed | Distance |
|---|---|
| P1 | 0.032 / 0.166 / 0.864 |
| P2 | 0.175 / 0.918 / 3.46 |
| P3 | 0.192 / 1.22 / 5.00 |

- **Linux repeat of gates 1 and 1b:** pass.
- An earlier fault, found in the first grower runs before the gate 1 verdict: at a dot product of −0.0 the sign of the derivative must follow `copysign`, as `ceres::abs` on a Jet does. The seed solve with kernel `fast` ended at another minimum, and a replay of the recorded kernel calls of that solve located the fault (2 of 4,560 calls, derivative error up to 2.6 %). An earlier replay test of the kernel had not contained such a call.

## Gate 2A: PASS

Rule sha256 091a91ed…

- **Question:** are full patches as good as GrowPatch patches, inside the spread that GrowPatch shows against itself?
- **Workloads:** the six held-out seeds at 30 generations, and the tutorial seed at 35 generations.
- **GrowPatch spread:** the reference run and 7 variants:
  - two runs with four seed vertices moved by 1e-7 voxel;
  - `--rng-seed` 1448 and 1449;
  - Linux at one thread;
  - two Linux runs at 12 threads.
- **Measures:**
  - **M1:** the share of vertices within 8 voxels of the published winding of the seed.
  - **M2:** the area.
  - **M3:** the vertex-to-surface distance to the GrowPatch reference patch, median and 90th percentile.
- **Pass lines:**
  - M1 at least the lowest GrowPatch value minus 2 points, on 5 of 6 seeds and pooled.
  - M2 inside the GrowPatch range ± 2 %.
  - M3 at most 1.5 × the largest GrowPatch variant (floor 0.1 voxel).
- **Run that decides:** `--order rounds`, kernel `fast`, 10 threads.

| Seed | M1 GrowPatch (lowest to highest) | M1 grower | M2 GrowPatch range (cm²) | M2 grower | M3 bound (median / p90) | M3 grower |
|---|---|---|---|---|---|---|
| w058-0 | 47.27 to 51.40 % | 48.22 % | 0.9730 to 1.0609 | 1.0227 | 2.333 / 70.61 | 0.741 / 23.80 |
| w058-1 | 33.08 to 44.30 % | 38.87 % | 0.9872 to 0.9969 | 0.9850 | 1.182 / 14.17 | 0.235 / 5.705 |
| w058-2 | 26.16 to 59.56 % | 57.41 % | 0.7929 to 0.8688 | 0.8580 | 25.86 / 80.02 | 15.26 / 51.92 |
| w060-0 | 73.81 to 74.85 % | 72.62 % | 0.9734 to 0.9748 | 0.9735 | 0.281 / 4.425 | 0.131 / 1.756 |
| w060-1 | 26.34 to 30.62 % | 26.49 % | 0.9912 to 1.0080 | 0.9899 | 5.218 / 24.20 | 1.541 / 12.22 |
| w060-2 | 82.55 to 87.37 % | 82.55 % | 0.9766 to 0.9821 | 0.9766 | 0.262 / 5.093 | 0.178 / 2.826 |
| tutorial | (no M1) | | 1.3437 to 1.3443 | 1.3437 | 0.178 / 0.866 | 0.086 / 0.401 |
| pooled M1 | 50.95 to 55.88 % | 54.30 % | | | | |

**Pass:** M2 and M3 on all 7 workloads, M1 on 6 of 6 seeds, and the pooled M1.

- The test is sharp only on the seeds where GrowPatch is stable: w060-0, w060-2 and the tutorial seed. On w058-2 a change of 1e-7 voxel moves GrowPatch by 28 points of M1, so the bounds there are wide. Passing on such a seed shows only that the grower is not worse than GrowPatch.
- During tuning, a different candidate order (an interleaved colour order) failed this gate: on the tutorial seed the M3 90th percentile was 1.804 voxels, against the bound of 0.866. The order went back to the tile order. The outputs of the tile order are byte-identical to the first passing run.

## Gate 2B: PASS

Rule sha256 cff2e41d…

- **Question:** is ring growth from segments as good as with GrowPatch?
- **Workload:** the ring tool on three one-sheet areas of PHerc. 0800, 15 generations per patch.
- **Runs per area:**
  - four GrowPatch runs: a recorded run, the same command again, and `--rng-seed` 1448 and 1449;
  - two grower runs: round order with kernel `fast`, and sequential order with kernel `exact`.
- **Check:** an independent geometry check, made blind on neutral folder names. It counts the clean one-sheet patches and their area. Its tests are:
  - lock to the m7 surface prediction;
  - CT contrast without m7;
  - parent agreement;
  - loop closure between overlapping patches.
- **Pass lines:**
  - pooled over the three areas: clean area of the round order at least the lowest GrowPatch value minus 10 %;
  - pooled: clean patches at least the lowest GrowPatch value minus 10 %;
  - per area: clean area at least the lowest GrowPatch value minus 20 %, on at least two of the three areas (it passed on three of three).

| Run | Pooled clean area (cm²) | Pooled clean patches |
|---|---|---|
| GrowPatch, recorded run | 2.80 | 30 |
| GrowPatch, same command again | 2.80 | 30 |
| GrowPatch, `--rng-seed` 1448 | 1.74 | 15 |
| GrowPatch, `--rng-seed` 1449 | 1.31 | 11 |
| grower, round order (decides) | 2.24 | 20 |
| grower, sequential order | 3.46 | 32 |

**Pass.** The bounds are wide because GrowPatch itself changes much with its random seed.

## Early stop of a solve: a named deviation from Ceres

Rule sha256 78c79337…, fixed before the change was made.

- A local solve stops after 10 rejected steps with no accepted step before them. Ceres would go on until its radius or iteration limit.
- 87 % of the radius-8 solves move no vertex (1,515 of 1,740 on seven workloads), so the change saves time.
- Checks after the change, all passed: the outputs of gates 1 and 1b; the 14 outputs of gate 2A, byte for byte; the 24 ring patches of the gate 3 batch; the tutorial seed at 30 and 70 generations at every thread count on both machines. In follow mode, 38 and 40 solves of gates 1 and 1b now end after 11 passes where Ceres takes 16, each with a difference of exactly 0 to the Ceres result.

## A smaller initial trust radius: tested after rc1, FAIL

- **Change tested:** the local solves of the round order start with a trust radius of 10 in place of the Ceres default 1e4. The value was fixed in a hashed rule from step counts and times only, before any quality measure. The one-point solves and the sequential order kept 1e4.
- **Why it was tried:** after a first rejected step, Ceres almost never accepts a step at the radii 5,000, 1,250 or 156, so a start at 10 saves rejected steps (about 10 % of the time).
- **Gate 2A: FAIL.** The distance to the GrowPatch patch failed on 4 of 7 workloads, the area on 3, and the share near the published winding on 1. The patches left the spread of GrowPatch against itself, also on the stable seeds.
- **Result:** the Ceres default stays. The switch `GR_INIT_RADIUS` remains for tests.

## Gate 3: FAIL as written

Rule sha256 7d1432ac… (amendment 1: b731cb6f…, amendment 2: d090284c…). Both amendments were made before any counted run with a time:
- amendment 1 moved the time window;
- amendment 2 raised the load bound from 1.0 to 2.0, because the base load of the machine was about 1.5.

- **Question:** is the grower faster end to end than GrowPatch?
- **Machine:** the Mac. Five counted runs per case, alternated over the builds, after one warm run each.
- **Binary:** the gate 3 binary, frozen by its sha256. Gate 3b used a newer binary. The released source is newer than both. Its outputs are equal to both binaries on every gate workload (same digests), but its times were not measured under this rule. Single runs of the released source on the same Mac: 30 generations 4.6 s at 1 thread and 1.5 s at 10 threads; 70 generations 14.1 s and 3.6 s.
- **Builds:** GrowPatch main; GrowPatch with open PR #2602 and a query-cache change; the grower frozen by its sha256.

**Shape 1, one patch** (tutorial seed), median wall time:

| Case | GrowPatch | GrowPatch + #2602 + cache change | grower | Pass |
|---|---|---|---|---|
| 30 generations, 1 thread | 12.97 s | 9.24 s | 5.79 s | yes |
| 30 generations, 10 threads | 13.18 s | 9.34 s | 2.32 s | yes |
| 70 generations, 1 thread | 38.08 s | 27.70 s | 16.69 s | yes |
| 70 generations, 10 threads | 38.52 s | 27.47 s | 6.19 s | yes |

GrowPatch on macOS has no OpenMP threads, so its "10 threads" times are one-thread times.

**Shape 2, a batch of 24 ring patches** (PHerc. 0800, 15 generations), wall time of the batch:

| Case | Median |
|---|---|
| GrowPatch, 10 processes at once | 12.29 s |
| GrowPatch + #2602 + cache change, 10 processes at once | 8.03 s |
| grower, sequential order inside a patch, 10 processes at once | 10.86 s |
| grower, round order, all threads, one patch after the other | 17.28 s |

**Fail:** the better grower mode is 1.13× faster than GrowPatch, but it takes 1.35× the time of GrowPatch + #2602 + cache change.

**Digests:** each grower case gave one output digest, and the digests at 1 and 10 threads are equal (pass).

**Cause, measured after the gate:**
- Each grower process read every slice file whole into its own memory: 1.2 to 1.7 GB per ring patch.
- Ten processes at once copied 12 to 17 GB and waited on memory. Their system time rose 4×.
- Alone, one grower process was about 1.4× faster than one GrowPatch process.

## Gate 3b: PASS (re-test of shape 2)

Same rule and amendments. Shape 2 only. A new grower binary maps the slice files into memory (read-only) in place of reading them whole.

| Case (24 ring patches) | Gate 3 | Gate 3b |
|---|---|---|
| GrowPatch, 10 processes at once | 12.29 s | 9.59 s |
| GrowPatch + #2602 + cache change, 10 processes at once | 8.03 s | 6.79 s |
| grower, sequential order inside a patch, 10 processes at once | 10.86 s | 3.72 s |
| grower, round order, all threads, one patch after the other | 17.28 s | 11.57 s |

**Pass:** 2.58× faster than GrowPatch and 1.83× faster than GrowPatch + #2602 + cache change.

- Each grower case has the same output digest as in gate 3: the new binary grows the same patches.
- The machine was quieter than in gate 3, so the GrowPatch times are also lower. The two gates are not one measure.
- The gate 3 verdict stays in the record.
- The released source is newer than the gate 3b binary. It gives the same outputs on every gate workload (same digests), but its times were not measured under this rule.
