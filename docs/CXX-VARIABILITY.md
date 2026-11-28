# How much VC3D GrowPatch changes from run to run

This note gives the spread of GrowPatch against itself. Use it to read the gates. A difference between two tools that is smaller than this spread is not shown by one run per seed.

**Setup:** VC3D GrowPatch, villa commit a7d4f884. PHerc. 1447 public m7 normal grid, 30 generations, `step_size` 20, `z_min` 11520, `z_max` 13440, no grid-cache eviction.

**Score:** the share of vertices within 8 voxels of the published winding of the seed.

## Seed w058-2 (3764 3908 12917), eight GrowPatch runs

| Run | Change against the reference command | Within 8 voxels | Vertices | Median distance to the reference patch (voxels) |
|---|---|---|---|---|
| Reference (Mac, one thread, `--rng-seed 1447`) | none | 27.17 % | 2,908 | 0 |
| Perturbation 1 | four seed vertices moved by ±1e-7 voxel after the seed solve | 55.00 % | 2,911 | 9.1 |
| Perturbation 2 | the same, with other signs | 54.43 % | 2,910 | 17.1 |
| Random seed 1448 | `--rng-seed 1448` | 59.56 % | 2,908 | 11.5 |
| Random seed 1449 | `--rng-seed 1449` | 54.05 % | 2,910 | 7.7 |
| Linux, one thread | another machine and compiler, same command | 54.80 % | 2,907 | 17.2 |
| Linux, 12 threads, run a | threads | 53.99 % | 2,906 | 16.9 |
| Linux, 12 threads, run b | threads, same command as run a | 26.16 % | 2,703 | 0.25 |

- The same seed and parameters give about 27 % (2 runs) or 54 % to 60 % (6 runs). These are two different patches.
- A difference of 1e-7 voxel in four vertices changes the score by 28 points.
- The two Linux runs at 12 threads use the same command and differ by 28 points.

## The other held-out seeds (the same eight runs each)

| Seed | Within 8 voxels, lowest to highest | Spread (points) |
|---|---|---|
| w058-0 | 47.27 to 51.40 % | 4.1 |
| w058-1 | 33.08 to 44.30 % | 11.2 |
| w058-2 | 26.16 to 59.56 % | 33.4 |
| w060-0 | 73.81 to 74.85 % | 1.0 |
| w060-1 | 26.34 to 30.62 % | 4.3 |
| w060-2 | 82.55 to 87.37 % | 4.8 |
| Pooled over the six seeds | 50.95 to 55.88 % | 4.9 |

## What follows

- On these seeds, one GrowPatch score carries a run-to-run spread of 1 to 33 points. Only w060-0 is stable to about 1 point.
- The pooled score over six seeds moves by about 5 points.
- GrowPatch is reproducible at one thread with no cache eviction. With eviction at the default cache budget it is not: the cache draws its eviction victims with a random seed from `std::random_device`.

**Limits:** one scroll, six seeds, eight runs per seed, one perturbation size.
