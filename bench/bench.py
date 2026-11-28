#!/usr/bin/env python3
"""Benchmark of growpatch-rs on public data (Python standard library only).

1. Download the part of the public PHerc. 1447 m7 normal grid that one tutorial-seed run needs
   (for 30 generations: the files of tutorial-g30-slices.txt, about 1.9 GB).
2. Run the grower once without timing. The grower writes the slices that it asked for (GR_SLICE_LIST).
   Every asked slice that the public bucket has but the local copy has not is downloaded, and the run is
   made again, until no slice is missing. A missing slice file changes the output, so this step is needed.
3. Time the grower (and, if given, vc_grow_seg_from_seed) with alternated runs. Print the median wall time
   and the joined sha256 of x.tif, y.tif and z.tif of every run.

Example:
  python3 bench.py --grower ../grower/target/release/grower --data ./data --generations 30 --threads 1,10 --runs 5
"""
import argparse, hashlib, json, os, statistics, subprocess, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

BUCKET = "https://vesuvius-challenge-open-data.s3.amazonaws.com"
GRID = "PHerc1447/representations/predictions/surfaces/20250521151220-surface-20260413222639-surface-m7-L0-th0.2.normal-grids"
SEED = (3868, 2727, 12409)          # tutorial seed of PHerc. 1447
Z_MIN, Z_MAX, STEP = 11520, 13440, 20
PLANES = {"xy": 2, "xz": 1, "yz": 0}  # folder -> index of the coordinate that names the slice (x=0, y=1, z=2)


def list_keys(prefix):
    keys, token = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if token:
            q["continuation-token"] = token
        with urllib.request.urlopen(BUCKET + "/?" + urllib.parse.urlencode(q), timeout=120) as r:
            root = ET.fromstring(r.read())
        ns = {"s": root.tag.split("}")[0].strip("{")}
        keys += [c.find("s:Key", ns).text for c in root.findall("s:Contents", ns)]
        if root.find("s:IsTruncated", ns).text != "true":
            return keys
        token = root.find("s:NextContinuationToken", ns).text


def fetch(key, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return 0
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(BUCKET + "/" + urllib.parse.quote(key), timeout=300) as r:
                data = r.read()
            with open(dest + ".part", "wb") as f:
                f.write(data)
            os.replace(dest + ".part", dest)
            return len(data)
        except Exception as e:  # network error: wait and try again
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))


def run(cmd, env=None):
    t0 = time.monotonic()
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        sys.exit("command failed:\n" + " ".join(cmd) + "\n" + p.stdout[-2000:])
    return dt, p.stdout


def digest(target):
    """sha256 of x.tif, y.tif and z.tif joined in that order (first 16 hex digits)."""
    for root, _, files in os.walk(target):
        if "x.tif" in files:
            h = hashlib.sha256()
            for name in ("x.tif", "y.tif", "z.tif"):
                h.update(open(os.path.join(root, name), "rb").read())
            return h.hexdigest()[:16]
    return "no x.tif"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--grower", required=True, help="path of the growpatch-rs binary")
    a.add_argument("--data", default="data", help="folder for the downloaded grid and the runs")
    a.add_argument("--generations", type=int, default=30)
    a.add_argument("--threads", default="1", help="comma-separated thread counts for the grower, e.g. 1,10")
    a.add_argument("--runs", type=int, default=5, help="counted runs per case")
    a.add_argument("--gp", help="optional: path of vc_grow_seg_from_seed (VC3D) for a comparison")
    a.add_argument("--gp-volume", help="the --volume argument for vc_grow_seg_from_seed (required with --gp)")
    o = a.parse_args()
    if o.gp and not o.gp_volume:
        sys.exit("--gp needs --gp-volume")
    grid = os.path.join(o.data, "normal-grids")

    print("listing the public grid ...", flush=True)
    keys = {}
    for plane in PLANES:
        for k in list_keys(f"{GRID}/{plane}/"):
            name = k.rsplit("/", 1)[1]
            if name.endswith(".grid"):
                keys[(plane, int(name[:-5]))] = k
    fetch(f"{GRID}/metadata.json", os.path.join(grid, "metadata.json"))

    listed = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"tutorial-g{o.generations}-slices.txt")
    if os.path.exists(listed):
        # The slices that a recorded run of this case asked for.
        want = []
        for line in open(listed):
            line = line.strip()
            if line.endswith(".grid"):
                plane, name = line.split("/")
                if (plane, int(name[:-5])) in keys:
                    want.append((plane, int(name[:-5])))
    else:
        # No list for this case: every slice near the seed.
        margin = o.generations * STEP + 400
        want = []
        for (plane, idx), k in keys.items():
            c = PLANES[plane]
            lo, hi = ((Z_MIN, Z_MAX) if c == 2 else (SEED[c] - margin, SEED[c] + margin))
            if lo <= idx <= hi:
                want.append((plane, idx))
    print(f"downloading {len(want)} slice files ...", flush=True)
    total = sum(fetch(keys[w], os.path.join(grid, w[0], f"{w[1]:06d}.grid")) for w in sorted(want))
    print(f"downloaded {total / 1e9:.2f} GB", flush=True)

    params = {"mode": "seed", "generations": o.generations, "step_size": STEP, "thread_limit": 1, "min_area_cm": 0,
              "voxelsize": 8.64, "cache_size": 2000000000, "z_min": Z_MIN, "z_max": Z_MAX,
              "normal_grid_path": os.path.abspath(grid)}
    pfile = os.path.join(o.data, f"params-{o.generations}.json")
    json.dump(params, open(pfile, "w"))
    seed = [str(s) for s in SEED]

    def grower_cmd(target, threads):
        return [o.grower, "--volume", "unused", "--params", pfile, "--seed", *seed, "--target-dir", target,
                "--segment-name", "patch", "--rng-seed", "1447", "--threads", str(threads)]

    # Complete the grid: repeat until no asked slice is missing locally but present in the bucket.
    slist = os.path.join(o.data, "asked.txt")
    for attempt in range(10):
        env = dict(os.environ, GR_SLICE_LIST=slist)
        run(grower_cmd(os.path.join(o.data, "warm"), 1), env)
        missing = []
        for line in open(slist):
            plane, idx, exists = line.split()
            if exists == "0" and (plane, int(idx)) in keys:
                missing.append((plane, int(idx)))
        if not missing:
            break
        print(f"fetching {len(missing)} more slice files ...", flush=True)
        for w in missing:
            fetch(keys[w], os.path.join(grid, w[0], f"{w[1]:06d}.grid"))
    else:
        sys.exit("the grid is still incomplete after 10 passes")

    cases = [("growpatch-rs", int(t)) for t in o.threads.split(",")]
    if o.gp:
        cases.append(("vc_grow_seg_from_seed", 1))
    times = {c: [] for c in cases}
    digests = {c: set() for c in cases}

    def once(case, counted):
        name, threads = case
        target = os.path.join(o.data, "runs", f"{name}-{threads}")
        os.makedirs(target, exist_ok=True)
        if name == "growpatch-rs":
            dt, _ = run(grower_cmd(target, threads))
        else:
            env = dict(os.environ, OMP_NUM_THREADS=str(threads), VC_GRID_CACHE_BYTES="17179869184")
            dt, _ = run([o.gp, "--volume", o.gp_volume, "--params", pfile, "--seed", *seed, "--target-dir", target,
                         "--segment-name", "patch", "--rng-seed", "1447"], env)
        if counted:
            times[case].append(dt)
            digests[case].add(digest(target))

    for c in cases:          # one warm run of each case, not counted
        once(c, False)
    for i in range(o.runs):  # counted runs, alternated over the cases
        for c in cases:
            once(c, True)

    print(f"\ntutorial seed {SEED}, {o.generations} generations, {o.runs} counted runs per case")
    print(f"{'case':<28} {'median s':>9} {'lowest':>8} {'highest':>8}  sha256 of x.tif+y.tif+z.tif")
    for c in cases:
        t = times[c]
        print(f"{c[0] + ' (' + str(c[1]) + ' thr)':<28} {statistics.median(t):9.2f} {min(t):8.2f} {max(t):8.2f}  "
              + ",".join(sorted(digests[c])))


if __name__ == "__main__":
    main()
