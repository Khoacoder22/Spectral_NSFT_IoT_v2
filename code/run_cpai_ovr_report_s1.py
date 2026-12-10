"""Table 7 CPAI-OvR: fixed per-dataset settings, validation and timed held-out test."""
import argparse
import hashlib
import json
import math
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import mean, stdev

ROOT = Path.cwd()
CODE = ROOT / "code"
if not (CODE / "run_table7_2k_12models.py").is_file():
    raise SystemExit("Run from the Spectral-NFST repository root.")
sys.path.insert(0, str(CODE))
import run_table7_2k_12models as base  # Sets thread limits before importing NumPy.
from cpai.kernels import LAPLACIAN_ALPHA
from cpai.models import HHHv2

s1 = base.s1
KERNEL, RIDGE = "laplacian", 1e-5
SEEDS = (42, 43, 44)
MINMAX, QUANTILE = "MinMaxScaler", "QuantileTransformer"
# REPORT.md, CPAI-OvR (HHHv2), lines 614-620. Keep extensions explicit.
CASES = [
    ("5G_NIDD",      1000, MINMAX,   -1, "report"),
    ("BoT_IoT",      1000, MINMAX,   -1, "report"),
    ("CIC_IoT2023",  1000, MINMAX,   -1, "report"),
    ("Edge_IIoTset", 1000, QUANTILE, -1, "report"),
    ("IoTID20",      1000, MINMAX,    0, "transfer_from_IoTID20_2000"),
    ("N_BaIoT",      1000, MINMAX,   -1, "report"),
    ("ToN_IoT",      1000, MINMAX,   -1, "report"),
    ("UNSW_NB15",    1000, QUANTILE, -1, "existing_Table7_setting"),
    ("IoTID20",      2000, MINMAX,    0, "report"),
    ("ToN_IoT",      2000, MINMAX,   -1, "transfer_from_ToN_IoT_1000"),
]
METRICS = ("mcc", "accuracy", "macro_f1", "fit_seconds", "predict_seconds")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_protocol():
    files = ("run_table7_2k_12models.py", "run_table7_s1_equal_tuning.py",
             "run_s1_fair.py", "run_nnfst_paper.py", "cpai/models.py", "cpai/kernels.py",
             "cpai/gaussian_elim.py", "cpai/preprocessing.py", "cpai/datasets.py")
    datasets = [base._DATASET_FILES[d, n] for d, n, *_ in CASES]
    return dict(cases=CASES, seeds=SEEDS, kernel=KERNEL, alpha=LAPLACIAN_ALPHA, ridge=RIDGE,
                threads=1, validation_fit_cap=s1.FIT_CAP, runner=digest(Path(__file__)),
                code={f: digest(CODE / f) for f in files},
                data={f: digest(ROOT / "data" / f) for f in datasets},
                python=platform.python_version(),
                versions={p: version(p) for p in ("numpy", "scipy", "scikit-learn", "pandas")})


def prepare(df, seed, scaler, poly, validation):
    raw = base.split(df, seed, validation)
    # Use the Table 7 imputer, encoder, scaler and training-only LOF. Apply the
    # CPAI independence filter with its own kernel, before validation sampling.
    X, y, X_eval, y_eval = s1.prepare(raw, scaler, -1, seed, validation=False)
    num_classes = len(s1.np.unique(y))
    if poly == 0:
        X, y = s1.form_independent(X, y, KERNEL)
    if validation:
        X, y = s1.sample_training(X, y, s1.FIT_CAP, seed + 303_303)
    if len(s1.np.unique(y)) != num_classes:
        raise ValueError(f"Missing training class after preparation for seed {seed}")
    return X, y, X_eval, y_eval


def run_case(df, case, seed, phase, out):
    dataset, limit, scaler, poly, source = case
    path = out / "checkpoints" / phase / f"{dataset}_{limit}" / f"{seed}.json"
    row = base.read_json(path)
    if row is None:
        print(f"[START] {phase} {dataset}_{limit} seed={seed}", flush=True)
        arrays = prepare(df, seed, scaler, poly, phase == "validation")
        estimator = HHHv2(kernel=KERNEL, ridge=RIDGE, gamma=None)
        scores, fit, pred = base.fit_and_score(estimator, arrays)
        row = dict(model="CPAI-OvR", dataset=f"{dataset}_{limit}", seed=seed, phase=phase,
                   scaler=scaler, poly=poly, kernel=KERNEL, alpha=LAPLACIAN_ALPHA, ridge=RIDGE,
                   config_source=source, n_train=len(arrays[1]), n_eval=len(arrays[3]),
                   **scores, fit_seconds=fit, predict_seconds=pred)
        if not all(math.isfinite(row[m]) for m in METRICS):
            raise ValueError(f"Non-finite result for {dataset}_{limit}, seed {seed}")
        base.write_json(path, row)
    print(f"[OK] {phase} {dataset}_{limit} seed={seed} MCC={row['mcc']:.4f} "
          f"fit={row['fit_seconds']:.3f}s predict={row['predict_seconds']:.3f}s", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("plan", "both", "validation", "test"), required=True)
    phase = parser.parse_args().phase
    if LAPLACIAN_ALPHA != 0.1:
        parser.error("Expected Laplacian alpha=0.1 in the local kernel implementation.")
    stamp = make_protocol()
    tag = hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:12]
    out = ROOT / "results" / "table7_cpai_ovr_report" / tag
    print(f"Model: CPAI-OvR | 10 variants | 3 seeds | 1 thread | Output: {out}", flush=True)
    if phase == "plan":
        for ds, limit, scaler, poly, source in CASES:
            print(f"{ds}_{limit:<4} {scaler:20} poly={poly:2} {source}")
        return
    base.write_json(out / "protocol.json", stamp)
    phases = ("validation", "test") if phase == "both" else (phase,)
    with base.threadpool_limits(limits=1):
        for stage in phases:
            rows = []
            summary = []
            for case in CASES:
                ds, limit, scaler, poly, source = case
                df, _ = s1.load_dataset(ds, limit=limit)
                group = [run_case(df, case, seed, stage, out) for seed in SEEDS]
                rows.extend(group)
                item = dict(model="CPAI-OvR", dataset=f"{ds}_{limit}", n_seeds=len(group),
                            scaler=scaler, poly=poly, config_source=source)
                for metric in METRICS:
                    vals = [r[metric] for r in group]
                    item[f"{metric}_mean"] = mean(vals)
                    item[f"{metric}_sample_std"] = stdev(vals)
                summary.append(item)
                del df
            base.write_csv(out / f"{stage}_runs.csv", rows)
            base.write_csv(out / f"{stage}_summary.csv", summary)
            print(f"[COMPLETE] {stage}: {len(rows)}/30 | {out / (stage + '_summary.csv')}")


if __name__ == "__main__":
    main()
