"""Time the two S1 NFST models and check MCC, accuracy and macro-F1 against Table 7."""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from statistics import mean

ROOT = Path.cwd()
if not (ROOT / "code" / "run_table7_runtime.py").is_file():
    raise SystemExit("Run from the Spectral-NFST repository root.")
sys.path.insert(0, str(ROOT / "code"))

# The timing runner sets the numerical libraries to one thread before importing them.
import run_table7_runtime as rt
from run_s1_fair import fit_and_score, protocol_stamp

MODELS = ("nNFST", "Spectral NFST")
METRICS = ("mcc", "accuracy", "macro_f1")
TIMES = ("fit_seconds", "predict_seconds")
BASE = rt.final_s1.NN_BASE


@lru_cache(None)
def test_rows(folder):
    path = ROOT / "results" / folder / "test_runs.csv"
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["dataset"].removesuffix("_1000"), int(row["seed"]), row["model"])
            if key in rows:
                raise ValueError(f"Duplicate {key} in {path}")
            rows[key] = row
    return rows


def verify_scores(row, reference):
    for name in METRICS:
        actual, expected = float(row[name]), float(reference[name])
        if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError(f"{name}: measured {actual:.12g}, Table 7 {expected:.12g}")


def original_timing(key, config, reference):
    if key[2] != "nNFST":
        return None
    scaler, poly, kernel, gamma, param, folder = config
    if folder != BASE and reference["source"] != "reused_test":
        return None
    old = test_rows(BASE)[key]
    old_config = (old["scaler"], int(old["poly"]), old["kernel"], float(old["gamma"]), int(old["r"]))
    if old_config != (scaler, poly, kernel, gamma, param) or float(old["relative_tol"]) != 1e-9:
        raise ValueError(f"Original configuration mismatch: {key}")
    verify_scores(old, reference)
    return old


def measure(key, config):
    dataset, seed, name = key
    scaler, poly, kernel, gamma, param, _ = config
    if name == "Spectral NFST":
        raw = rt.defaults.s1.raw_split(dataset, seed, validation=False)
        arrays = rt.defaults.s1.prepare(raw, scaler, poly, seed, validation=False)
        del raw
        model = rt.SpectralNFST(n_components=param, kernel=kernel, gamma=gamma)
    else:
        arrays = rt.load_prepared(dataset, 1000, scaler, poly, seed)
        model = rt.NNFSTPaper(r=param, kernel=kernel, gamma=gamma, relative_tol=1e-9, max_eigensize=0)
    with rt.threadpool_limits(limits=1):
        scores, fit, predict = fit_and_score(model, arrays)
    return dict(**scores, fit_seconds=fit, predict_seconds=predict,
                n_train=len(arrays[1]), n_eval=len(arrays[3]))


def report(out, rows):
    rt.write_csv(out / "test_runs.csv", rows)
    groups = []
    for name in MODELS:
        cells = []
        for dataset in rt.DATASETS:
            group = [r for r in rows if (r["model"], r["dataset"]) == (name, dataset)]
            if sorted(r["seed"] for r in group) != sorted(rt.SEEDS):
                cells.append("--/--")
                continue
            fit, pred = (mean(r[col] for r in group) for col in TIMES)
            count = sum(r["origin"] == "original_table7" for r in group)
            groups.append(dict(model=name, dataset=dataset, n_seeds=3, n_original=count,
                               n_remeasured=3-count, fit_mean=fit, predict_mean=pred))
            cells.append(f"{fit:.2f}/{pred:.3f}")
        print(name + " & " + " & ".join(cells) + r" \\")
    rt.write_csv(out / "summary.csv", groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    settings = rt.final_s1.load_settings()
    if not hasattr(rt.SpectralNFST, "_spectral_kernel"):
        parser.error("The local SpectralNFST is missing _spectral_kernel.")
    jobs = []
    for name in MODELS:
        for dataset in rt.DATASETS:
            for seed in rt.SEEDS:
                key = dataset, seed, name
                config = settings[key]
                ref = test_rows(config[-1])[key]
                jobs.append((key, config, ref, original_timing(key, config, ref)))

    # Separate checkpoints when source files, settings, dependencies or data change.
    stamp = protocol_stamp(ROOT)
    files = [Path(__file__)] + [ROOT / "code" / f for f in (
        "nnfst_paper.py", "run_s1_fair.py", "run_table7_runtime.py",
        "run_table7_s1_equal_tuning.py", "run_table8_from_final_s1.py")]
    stamp["timing_code"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    stamp["versions"] = {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "threadpoolctl")}
    stamp["inputs"] = jobs
    tag = hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:16]
    out = ROOT / "results" / "table14_two_nfst" / tag
    print(f"Output: {out}\nDataset order: {', '.join(rt.DATASETS)}", flush=True)
    counts = Counter()
    queue = []
    for key, config, ref, old in jobs:
        dataset, seed, name = key
        path = out / "checkpoints" / name / dataset / f"{seed}.json"
        state = "original" if old is not None else ("saved" if path.is_file() else "measure")
        counts[name, state] += 1
        queue.append((key, config, ref, old, path))
    for name in MODELS:
        print(name, {s: counts[name, s] for s in ("original", "saved", "measure")})
    if args.plan:
        return 0

    rows = []
    for key, config, ref, old, path in queue:
        dataset, seed, name = key
        try:
            values = old if old is not None else rt.read_json(path)
            fresh = values is None
            if fresh:
                print(f"[START] {name} | {dataset} | seed={seed}", flush=True)
                values = measure(key, config)
            verify_scores(values, ref)
            fit, pred = (float(values[col]) for col in TIMES)
            if not all(math.isfinite(t) and t >= 0 for t in (fit, pred)):
                raise ValueError("Invalid timing")
            for name_in_ref, field in (("n_train", "n_train"), ("n_test", "n_eval"), ("n_eval", "n_eval")):
                if ref.get(name_in_ref) and int(ref[name_in_ref]) != int(values[field]):
                    raise ValueError(f"{name_in_ref} differs from Table 7")
            row = dict(dataset=dataset, seed=seed, model=name, scaler=config[0], poly=config[1],
                       kernel=config[2], gamma=config[3], parameter=config[4], s1_source=config[-1],
                       origin="original_table7" if old is not None else "remeasured",
                       n_train=int(values["n_train"]), n_eval=int(values["n_eval"]),
                       fit_seconds=fit, predict_seconds=pred, **{m: float(values[m]) for m in METRICS})
            if fresh:
                rt.write_json(path, row)
                print(f"[OK] Three metrics match | fit={fit:.2f}s predict={pred:.3f}s", flush=True)
            rows.append(row)
        except (ValueError, MemoryError) as exc:
            print(f"[INCOMPLETE] {key}: {exc}", flush=True)
    report(out, rows)
    print(f"Verified: {len(rows)}/{len(jobs)} | {out}", flush=True)
    return 0 if len(rows) == len(jobs) else 2


if __name__ == "__main__":
    raise SystemExit(main())
