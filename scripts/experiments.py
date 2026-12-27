#!/usr/bin/env python3
"""Experiments of section 4.2 of the thesis, for the methods implemented here.

For each model, noise level and seed: adds noise, runs every method, and writes one row per run
to a CSV file. Then prints a Markdown summary. Needs only the standard library and build/.

  scripts/experiments.py MODELS_DIR results/50k.csv --points 50000 --seeds 5
  scripts/experiments.py MODELS_DIR results/full.csv --points 0 --seeds 1
  scripts/experiments.py --summary results/50k.csv
"""
import argparse, csv, os, re, statistics, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUILD = Path(__file__).resolve().parent.parent / "build"
# File of each model and its K (table 4.1).
MODELS = {"Anchor": ("anchor.ply", 10), "Bunny": ("bunny0.obj", 12), "Daratech": ("daratech.ply", 15),
          "DC": ("dc.ply", 10), "Gargoyle": ("gargoyle.ply", 10), "Quasimoto": ("quasimoto.ply", 10)}
# Program of each method and its options. {k} is the K of the model.
GLR = ["denoise", "--k", "{k}"]
METHODS = {"M=I": [*GLR, "--method", "fgl", "--metric", "fixed"], "FGL-GLR": [*GLR, "--method", "fgl"],
           "C-GLR": [*GLR, "--method", "cglr"], "BGA-TV": ["denoise_bga_tv"]}
METRICS = ["delta", "D_mean", "SNR", "nearest"]
FIELDS = ["model", "sigma", "seed", "method", "iterations"] + METRICS


def run_case(task):
    models_dir, model, sigma, seed, points, threads, names = task
    file, k = MODELS[model]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        clean, noisy, out = (f"{tmp}/{n}.xyz" for n in ("clean", "noisy", "out"))
        subprocess.run([BUILD / "add_noise", Path(models_dir) / file, str(sigma), clean, noisy, str(points), str(seed)],
                       check=True, stdout=subprocess.DEVNULL, env=env)
        for method in names:
            program, *flags = (word.format(k=k) for word in METHODS[method])
            r = subprocess.run([BUILD / program, noisy, out, "--clean", clean, *flags],
                               capture_output=True, text=True, env=env)
            if r.returncode:
                raise RuntimeError(f"{model} {sigma} {seed} {method}: {r.stderr.strip()}")
            lines = [l for l in r.stdout.splitlines() if l.startswith("it ")]
            read = lambda l: {m: float(re.search(rf"\b{m} (\S+)", l)[1]) for m in METRICS}
            base = dict(model=model, sigma=sigma, seed=seed)
            if not rows:
                rows.append({**base, "method": "noisy", "iterations": 0, **read(lines[0])})
            rows.append({**base, "method": method, "iterations": int(lines[-1].split()[1]), **read(lines[-1])})
    print(f"done {model} sigma={sigma} seed={seed}", file=sys.stderr, flush=True)
    return rows


def summary(rows):
    data = {}
    for r in rows:
        data.setdefault((r["model"], float(r["sigma"])), {}).setdefault(r["method"], {})[int(r["seed"])] = r
    columns = ["noisy"] + [m for m in METHODS if any(m in case for case in data.values())]
    paired = {"C-GLR", "FGL-GLR"} <= set(columns)
    for sigma in sorted({s for _, s in data}):
        for metric in METRICS:
            print(f"\n**{metric}, sigma = {sigma}**\n\n| Model | {' | '.join(columns)} |{' C-GLR minus FGL-GLR |' if paired else ''}\n|{'---|' * (len(columns) + 1 + paired)}")
            for model in MODELS:
                case = data.get((model, sigma))
                if not case:
                    continue
                mean = [statistics.mean(float(r[metric]) for r in case[c].values()) for c in columns]
                line = f"| {model} | {' | '.join(f'{m:.4f}' for m in mean)} |"
                if not paired:
                    print(line)
                    continue
                diff = [float(case["C-GLR"][s][metric]) - float(case["FGL-GLR"][s][metric]) for s in case["C-GLR"]]
                spread = f" ± {statistics.stdev(diff):.4f}" if len(diff) > 1 else ""
                print(f"{line} {statistics.mean(diff):+.4f}{spread} |")
    if "C-GLR" not in columns:
        return
    its = {(m, s): sorted(int(r["iterations"]) for r in c["C-GLR"].values()) for (m, s), c in data.items()}
    print("\nC-GLR iterations:", ", ".join(f"{m} {s}: {v}" for (m, s), v in sorted(its.items())))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("models_dir", nargs="?")
    a.add_argument("csv", nargs="?")
    a.add_argument("--summary", metavar="CSV")
    a.add_argument("--points", type=int, default=50000)
    a.add_argument("--seeds", type=int, default=5)
    a.add_argument("--sigmas", type=float, nargs="+", default=[0.02, 0.04])
    a.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    a.add_argument("--centers", choices=["known", "joint"], default="known")
    a.add_argument("--jobs", type=int, default=6)
    o = a.parse_args()
    for command in METHODS.values():
        if command[0] == "denoise":
            command += ["--centers", o.centers]
    if not o.summary:
        if not o.csv:
            a.error("give MODELS_DIR and CSV, or --summary CSV")
        threads = max(1, (os.cpu_count() or 1) // o.jobs - 1)
        tasks = [(o.models_dir, m, s, seed, o.points, threads, o.methods) for seed in range(1, o.seeds + 1) for s in o.sigmas for m in MODELS]
        with ThreadPoolExecutor(o.jobs) as pool:
            rows = [r for case in pool.map(run_case, tasks) for r in case]
        with open(o.csv, "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    with open(o.summary or o.csv, newline="") as f:
        summary(list(csv.DictReader(f)))


if __name__ == "__main__":
    main()
