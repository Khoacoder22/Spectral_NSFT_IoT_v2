"""Re-run the UNSW-NB15 Spectral NFST column of Table 10, S2 (a).

Run from the Spectral-NFST project root with Python 3.10.
The default command resumes completed folds. Use --plan to inspect the
inputs and job list without fitting a model or writing results.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

ROOT = Path.cwd()
CODE = ROOT / "code"
RES = ROOT / "results"
OLD = RES / "table10_s2_complete"
DOC = RES / "table10_doc_cnn_all_all_fixed_1_e20_p0"
OUTPUTS = {
    "UNSW_NB15": RES / "table10_s2_unsw_spectral_q2_g074",
    "N_BaIoT": RES / "table10_s2_nbaiot_spectral_q5_g001",
}
CLASS_COUNTS = {"UNSW_NB15": 7, "N_BaIoT": 8}
ORIGINAL_UNSW_HASH = "1780f6af4b6a632f4267fe12ca0717996844549ee9c81da53514c2f76ff33262"
MODEL = "Spectral NFST"
SEEDS = (42, 43, 44)
METRICS = ("AUROC", "OS_F1", "NDR", "KRR")
TIMES = ("fit_seconds", "calibration_seconds", "predict_seconds")

if not (CODE / "run_s1_fair.py").is_file():
    raise SystemExit("Run this script from the Spectral-NFST project root.")
sys.path.insert(0, str(CODE))
from run_s1_fair import configure, write_csv, write_json, read_json
configure(ROOT)

import numpy as np
from threadpoolctl import threadpool_limits
from cpai.datasets import load_dataset
from cpai.models import SpectralNFST
from spectral_nfst_experiments import _prepare_multinovelty_data
from run_table8_knfst_nnfst_s2 import (
    BENIGN_LABELS, TARGET_FPR, metrics_at_calibrated_threshold,
)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def s1_selection(dataset):
    if dataset == "N_BaIoT":
        source = RES / "grid90" / "selected_for_recheck.csv"
        rows = [r for r in read(source) if r["dataset"] == dataset and r["model"] == MODEL]
        if sorted(int(r["seed"]) for r in rows) != list(SEEDS):
            raise ValueError(f"Expected one S1 selection for each of {SEEDS} in {source}")
        expected = dict(scaler="QuantileTransformer", poly=-1,
                        kernel="l05_exponential_kernel", gamma=0.001, Q=5)
        for r in rows:
            p = json.loads(r["params"])
            cfg = dict(scaler=r["scaler"], poly=int(r["poly"]), kernel=p["kernel"],
                       gamma=p["gamma"], Q=p["n_components"])
            if cfg != expected or (int(r["n_train"]), int(r["n_eval"])) != (800, 924):
                raise ValueError(f"Unexpected N-BaIoT S1 selection for seed {r['seed']}: {cfg}")
        return cfg, source

    source = RES / "S1_Test_Summary.csv"
    s1, = [r for r in read(source)
           if r["dataset"] == dataset + "_1000" and r["model"] == MODEL]
    cfg = dict(scaler=s1["scaler"], poly=int(s1["poly"]),
               kernel=s1["kernel"], gamma=float(s1["gamma"]), Q=int(s1["q"]))
    expected = dict(scaler="QuantileTransformer", poly=0,
                    kernel="l05_exponential_kernel", gamma=0.074, Q=2)
    if cfg != expected:
        raise ValueError(f"The S1 selection has changed. Found {cfg}, expected {expected}.")
    return cfg, source


def plan(dataset="UNSW_NB15"):
    ds = dataset + "_1000"
    cfg, source = s1_selection(dataset)
    protocol = read_json(OLD / "protocol.json")
    if TARGET_FPR != 0.05 or protocol["target_fpr"] != TARGET_FPR:
        raise ValueError("The Table 10 calibration target is no longer 5%.")
    data_file = ds + ".csv"
    if digest(ROOT / "data" / data_file) != protocol["datasets"][data_file]:
        raise ValueError("The input CSV differs from Table 10.")
    for name in ("cpai/models.py", "cpai/datasets.py", "cpai/kernels.py",
                 "cpai/preprocessing.py", "cpai/gaussian_elim.py",
                 "spectral_nfst_experiments.py", "run_table8_knfst_nnfst_s2.py"):
        if digest(CODE / name) != protocol["code"][name]:
            raise ValueError(f"Source file differs from the Table 10 protocol: {name}")
    df, _ = load_dataset(dataset, limit=1000)
    attacks = sorted(set(df["Label"].astype(str)) - BENIGN_LABELS)
    jobs = [(label, seed) for label in attacks for seed in SEEDS]
    old_rows = [r for r in read(OLD / "test_runs.csv")
                if (r["dataset"], r["protocol"], r["model"]) == (ds, "class", MODEL)]
    ref = {(r["held_out"], int(r["seed"])): r for r in old_rows}
    if (len(attacks) != CLASS_COUNTS[dataset] or len(old_rows) != len(jobs)
            or set(jobs) != set(ref)):
        raise ValueError("The withheld classes or seeds differ from Table 10.")
    stamp = dict(dataset=ds, model=MODEL, protocol="class", **cfg,
                 seeds=list(SEEDS), attacks=attacks, target_krr_pct=100*TARGET_FPR,
                 data_hash=protocol["datasets"][data_file],
                 source_hash=digest(OLD / "test_runs.csv"), script_hash=digest(Path(__file__)))
    if dataset == "N_BaIoT":
        stamp.update(s1_source=source.relative_to(ROOT).as_posix(), s1_hash=digest(source))
    return cfg, df, jobs, ref, stamp


def prepare_fold(df, cfg, label, seed, ref):
    X, y, cal, test, truth, enc = _prepare_multinovelty_data(
        df, ref["dataset"].removesuffix("_1000"), [label], cfg["poly"], cfg["kernel"], cfg["scaler"], seed)
    novel = truth == -1
    counts = dict(n_features=X.shape[1], n_train=len(y), n_cal=len(cal),
                  n_test=len(test), n_unknown=int(novel.sum()), n_known=int((~novel).sum()))
    if label in enc.classes_ or not np.array_equal(np.unique(y), np.arange(len(enc.classes_))):
        raise ValueError(f"Unexpected training classes for {label}, seed {seed}")
    if any(int(ref[k]) != v for k, v in counts.items()) or not (0 < novel.sum() < len(test)):
        raise ValueError(f"Split sizes differ from Table 10 for {label}, seed {seed}")

    if not all(np.isfinite(part).all() for part in (X, cal, test)):
        raise ValueError(f"Non-finite input for {label}, seed {seed}")
    return X, y, cal, test, truth, novel, counts


def run_fold(df, cfg, label, seed, ref):
    X, y, cal, test, truth, novel, counts = prepare_fold(df, cfg, label, seed, ref)
    model = SpectralNFST(n_components=cfg["Q"], gamma=cfg["gamma"], kernel=cfg["kernel"])
    t0 = perf_counter()
    model.fit(X, y)
    t1 = perf_counter()
    cs = model.anomaly_score(cal)
    tau = float(np.quantile(cs, 1.0 - TARGET_FPR))
    t2 = perf_counter()
    pred, scores = model.predict_with_novelty(test, threshold=np.inf)
    t3 = perf_counter()
    if not (np.isfinite(cs).all() and np.isfinite(scores).all()):
        raise ValueError(f"Non-finite scores for {label}, seed {seed}")
    auc, f1, threshold = metrics_at_calibrated_threshold(truth, scores, pred, cs)
    if not math.isclose(threshold, tau, rel_tol=1e-12, abs_tol=1e-15):
        raise ValueError("The threshold differs from the project calibration rule.")
    rejected = scores > threshold
    return dict(dataset=ref["dataset"], protocol="class", held_out=label, seed=seed,
                model=MODEL, **cfg, **counts, target_krr_pct=100*TARGET_FPR,
                threshold=threshold, cal_reject_pct=100*float((cs > threshold).mean()),
                rejected_unknown=int(rejected[novel].sum()),
                rejected_known=int(rejected[~novel].sum()),
                AUROC=auc, OS_F1=f1, NDR=100*float(rejected[novel].mean()),
                KRR=100*float(rejected[~novel].mean()), fit_seconds=t1-t0,
                calibration_seconds=t2-t1, predict_seconds=t3-t2)


def latex_row(summary):
    # Keep the other three models and rank all four using unrounded values.
    baselines = read(OLD / "summary.csv") + read(DOC / "summary.csv")
    vectors = []
    for name in ("KNFST", "nNFST", "DOC-CNN"):
        old, = [r for r in baselines if (r["dataset"], r["protocol"], r["model"])
                == (summary["dataset"], "class", name)]
        if int(old["n_runs"]) != summary["n_runs"] or int(old["n_seeds"]) != len(SEEDS):
            raise ValueError(f"Incomplete S2 baseline: {name}")
        vectors.append([float(old[k+"_mean"]) for k in METRICS])
    vectors.append([summary[k+"_mean"] for k in METRICS])
    cells = [summary["dataset"].removesuffix("_1000").replace("_", "-")]
    for values in vectors:
        for j, value in enumerate(values):
            ordered = sorted({v[j] for v in vectors}, reverse=(METRICS[j] != "KRR"))
            rank = ordered.index(value)
            text = f"{value:.2f}"
            if rank < 2:
                macro = r"\rankA" if rank == 0 else r"\rankB"
                text = macro + "{" + text + "}"
            cells.append(text)
    return " & ".join(cells) + r" \\"


def summarize(rows, cfg):
    ds = rows[0]["dataset"]
    n_classes = CLASS_COUNTS[ds.removesuffix("_1000")]
    seeds = []
    for seed in SEEDS:
        block = [r for r in rows if r["seed"] == seed]
        if len(block) != n_classes or len({r["held_out"] for r in block}) != n_classes:
            raise ValueError(f"Seed {seed} requires {n_classes} distinct withheld classes.")
        a = dict(dataset=ds, protocol="class", model=MODEL, seed=seed, n_runs=len(block))
        for k in METRICS + TIMES:
            a[k] = mean(r[k] for r in block)
        seeds.append(a)
    result = dict(dataset=ds, protocol="class", model=MODEL, **cfg,
                  n_seeds=len(seeds), n_runs=len(rows))
    for k in METRICS + TIMES:
        result[k+"_mean"] = mean(r[k] for r in seeds)
        result[k+"_sd"] = stdev(r[k] for r in seeds)
    result["test_ms_mean"] = 1000 * result["predict_seconds_mean"]
    return seeds, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Inspect jobs without training.")
    parser.add_argument("--nbaiot", action="store_true",
                        help="Run N-BaIoT with the grid90 S1 selection (q=5) instead of UNSW-NB15.")
    args = parser.parse_args()
    dataset = "N_BaIoT" if args.nbaiot else "UNSW_NB15"
    out = OUTPUTS[dataset]
    cfg, df, jobs, ref, stamp = plan(dataset)
    ds = stamp["dataset"]
    print(ds, MODEL, cfg)
    print("Held out:", ", ".join(stamp["attacks"]))
    print("Seeds:", SEEDS, f"| {len(jobs)} fits | target KRR 5% | output:", out)
    manifest = out / "protocol.json"
    previous = read_json(manifest)
    legacy = dataset == "UNSW_NB15" and previous == dict(stamp, script_hash=ORIGINAL_UNSW_HASH)
    if out.exists() and any(out.iterdir()) and previous != stamp and not legacy:
        raise SystemExit(f"Output already contains a different run: {out}")
    if legacy and not all((out / "checkpoints" / f"{label}_{seed}.json").is_file()
                          for label, seed in jobs):
        raise SystemExit("Incomplete original UNSW-NB15 run. Resume with the original script.")
    if args.plan:
        if args.nbaiot:
            with threadpool_limits(limits=1):
                for label, seed in jobs:
                    prepare_fold(df, cfg, label, seed, ref[label, seed])
            print(f"Verified {len(jobs)} S2 splits without training.")
        return
    if legacy:
        print("Reading completed UNSW-NB15 results without modifying the original run.")
    elif previous is None:
        write_json(manifest, stamp)
    rows = []
    with threadpool_limits(limits=1):
        for i, (label, seed) in enumerate(jobs, 1):
            path = out / "checkpoints" / f"{label}_{seed}.json"
            print(f"[{i:02d}/{len(jobs)}] {label} seed={seed}", flush=True)
            row = read_json(path)
            if row is None and legacy:
                raise ValueError(f"Missing original checkpoint: {path}")
            if row is None:
                row = run_fold(df, cfg, label, seed, ref[label, seed])
            else:
                print("  Resuming from checkpoint.")
            expected = dict(dataset=ds, protocol="class", model=MODEL,
                            held_out=label, seed=seed, **cfg)
            if any(row[k] != v for k, v in expected.items()) or not all(
                    math.isfinite(row[k]) for k in METRICS + TIMES):
                raise ValueError(f"Invalid checkpoint: {path}")
            if not legacy and not path.exists():
                write_json(path, row)
            rows.append(row)
            print("  " + "  ".join(f"{k}={row[k]:.2f}" for k in METRICS), flush=True)

    seeds, result = summarize(rows, cfg)
    line = latex_row(result)
    if not legacy:
        write_csv(out / "test_runs.csv", rows)
        write_csv(out / "by_seed.csv", seeds)
        write_csv(out / "summary.csv", [result])
        (out / f"{dataset}_row.tex").write_text(line + "\n", encoding="utf-8")
    print(f"\nMEAN OVER {len(stamp['attacks'])} CLASSES AND {len(SEEDS)} SEEDS")
    for k in METRICS:
        print(f"{k:8s} {result[k+'_mean']:.2f}%")
    print(f"Fit {result['fit_seconds_mean']:.2f} s | Test {result['test_ms_mean']:.2f} ms")
    print("\nTable 10(a):\n" + line)
    print("\nCOMPLETED", out)


if __name__ == "__main__":
    main()

