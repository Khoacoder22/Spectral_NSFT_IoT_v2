"""Table 7 S1: equal-budget validation and held-out test."""
import argparse
import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from run_s1_fair import (
    DATASETS, SEEDS, SCALERS, KERNEL, FEATURES, GIB,
    check_protocol, configure, protocol_stamp, read_json,
    windows_available_commit_gib, write_csv, write_json,
)

ROOT = Path(__file__).resolve().parents[1]
configure(ROOT)

import numpy as np
import psutil
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from cpai.baselines import build_baseline
from cpai.datasets import load_dataset
from cpai.gaussian_elim import form_independent
from cpai.models import HHHv2, SpectralNFST
from cpai.preprocessing import _remove_outliers_lof, _scaler
from nnfst_paper import NNFSTPaper
from run_nnfst_paper import sample_training
from run_table8_knfst_nnfst_s2 import fit_knfst, predict_knfst

FIT_CAP = 800
PREP = tuple(product(SCALERS, FEATURES))
METRICS = ("mcc", "macro_f1", "accuracy")
BUFFERS = {"KNFST": 20, "nNFST": 12, "Spectral NFST": 9, "CPAI-OvR": 6}

# Six model-specific candidates for each (scaler, poly) pair.
GRID = {
    "KNN": [
        dict(n_neighbors=k, weights=w)
        for k, w in product((3, 5, 9), ("uniform", "distance"))
    ],
    "LDA": [dict(solver="svd")] + [
        dict(solver="lsqr", shrinkage=s) for s in (None, "auto", .01, .1, .3)
    ],
    "NuSVC": [
        dict(nu_fraction=f, gamma=g)
        for f, g in product((.25, .5, .8), ("scale", "auto"))
    ],
    "SGD": [
        dict(alpha=a, loss=loss)
        for a, loss in product((1e-5, 1e-4, 1e-3), ("hinge", "modified_huber"))
    ],
    "GauNB": [
        dict(var_smoothing=x) for x in (1e-11, 1e-9, 1e-7, 1e-5, 1e-3, 1e-1)
    ],
    "NC": [dict(shrink_threshold=x) for x in (None, .01, .05, .15, .3, .5)],
    "RNC": [dict(radius=x) for x in (.5, 1, 2, 4, 8, 16)],
    "KNFST": [dict(gamma=g) for g in (.0003, .001, .003, .01, .03, .1)],
    "CPAI-OvR": [
        dict(gamma=g, ridge=r)
        for g, r in product((.001, .01, .1), (1e-5, 1e-3))
    ],
    "LGBM": [
        dict(n_estimators=n, num_leaves=l)
        for n, l in product((100, 200), (15, 31, 63))
    ],
    "nNFST": [
        dict(gamma=g, r=r)
        for g, r in ((.001, 5), (.001, 20), (.001, 30), (.01, 10), (.01, 30), (.1, 30))
    ],
    "Spectral NFST": [
        dict(gamma=g, n_components=q)
        for g, q in ((.001, 2), (.001, 4), (.01, 2), (.01, 3), (.1, 2), (.001, 5))
    ],
}


def raw_split(dataset, seed, validation):
    df, _ = load_dataset(dataset, limit=1000)
    X = df.iloc[:, :-1].to_numpy(dtype=np.float64)
    y = df["Label"].to_numpy()
    train, evaluate = train_test_split(
        np.arange(len(y)), test_size=.2, stratify=y, random_state=seed
    )
    if validation:
        train, evaluate = train_test_split(
            train, test_size=.2, stratify=y[train], random_state=seed + 101_101
        )
    return X[train], y[train], X[evaluate], y[evaluate]


def prepare(raw, scaler, poly, seed, validation):
    X, y_raw, X_eval, eval_raw = raw
    X, X_eval = X.copy(), X_eval.copy()
    for part in (X, X_eval):
        part[~np.isfinite(part)] = np.nan

    imputer = SimpleImputer(strategy="mean")
    X = imputer.fit_transform(X)
    X_eval = imputer.transform(X_eval)

    order = np.argsort(y_raw)
    X = X[order]
    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw[order])
    y_eval = encoder.transform(eval_raw)

    transform = _scaler(scaler, random_state=seed)
    X = np.nan_to_num(transform.fit_transform(X), nan=0, posinf=0, neginf=0)
    X_eval = np.nan_to_num(transform.transform(X_eval), nan=0, posinf=0, neginf=0)
    X, y = _remove_outliers_lof(X, y)

    if poly == 0:
        X, y = form_independent(X, y, KERNEL)
    if validation:
        X, y = sample_training(X, y, FIT_CAP, seed + 303_303)
    if len(np.unique(y)) != len(encoder.classes_):
        raise ValueError("Preprocessing removed a class from the training split")

    return X, y, X_eval, y_eval


def fit_score(name, params, arrays, seed):
    X, y, X_eval, y_eval = arrays
    params = dict(params)
    effective_nu = None

    if name == "KNFST":
        model = fit_knfst(X, y, KERNEL, params["gamma"])
        pred, _ = predict_knfst(model, X_eval)
    else:
        if name == "Spectral NFST":
            model = SpectralNFST(kernel=KERNEL, **params)
        elif name == "nNFST":
            model = NNFSTPaper(kernel=KERNEL, max_eigensize=0, **params)
        elif name == "CPAI-OvR":
            model = HHHv2(kernel=KERNEL, **params)
        else:
            model = build_baseline(name)
            if name == "NuSVC":
                counts = np.bincount(y)
                bound = 2 * counts.min() / (counts.min() + counts.max())
                effective_nu = float(params.pop("nu_fraction") * bound)
                params["nu"] = effective_nu

            defaults = model.get_params()
            if "random_state" in defaults:
                params["random_state"] = seed
            if "n_jobs" in defaults:
                params["n_jobs"] = 1
            model.set_params(**params)

        model.fit(X, y)
        pred = model.predict(X_eval)

    return {
        "mcc": float(matthews_corrcoef(y_eval, pred)),
        "macro_f1": 100 * float(f1_score(y_eval, pred, average="macro", zero_division=0)),
        "accuracy": 100 * float(accuracy_score(y_eval, pred)),
        "effective_nu": effective_nu,
    }


def validate_fold(out, dataset, seed, models):
    raw = None
    for scaler, poly in PREP:
        paths = {
            name: out / "validation" / dataset / str(seed) / name / f"{scaler}_{poly}.json"
            for name in models
        }
        todo = [name for name, path in paths.items() if not path.is_file()]
        if not todo:
            continue

        if raw is None:
            raw = raw_split(dataset, seed, validation=True)
        arrays = prepare(raw, scaler, poly, seed, validation=True)

        for name in todo:
            rows = []
            for params in GRID[name]:
                row = {
                    "dataset": dataset, "seed": seed, "model": name,
                    "scaler": scaler, "poly": poly, "params": json.dumps(params),
                    "n_train": len(arrays[1]), "n_eval": len(arrays[3]),
                    "mcc": None, "macro_f1": None, "accuracy": None,
                    "effective_nu": None, "error": "",
                }
                try:
                    row.update(fit_score(name, params, arrays, seed))
                except (ValueError, np.linalg.LinAlgError) as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                rows.append(row)
            write_json(paths[name], rows)

    print(f"[VAL DONE] {dataset} seed={seed}", flush=True)


def collect_validation(out):
    records = [
        row for path in sorted((out / "validation").rglob("*.json"))
        for row in read_json(path)
    ]
    groups = defaultdict(list)
    for row in records:
        groups[row["dataset"], row["seed"], row["model"]].append(row)

    selected = {}
    for key, rows in groups.items():
        name = key[2]
        if len(rows) != len(PREP) * len(GRID[name]):
            continue

        valid = [row for row in rows if row["mcc"] is not None]
        if valid:
            selected[key] = max(
                valid, key=lambda row: (row["mcc"], row["macro_f1"], row["accuracy"])
            )

    write_csv(out / "validation_runs.csv", records)
    write_csv(out / "selected_on_validation.csv", list(selected.values()))
    return selected


def run_tests(out, keys, selected, paging):
    pending = 0
    active_fold = None
    for dataset, seed, name in keys:
        path = out / "test" / dataset / str(seed) / f"{name}.json"
        if path.is_file():
            continue

        config = selected[dataset, seed, name]
        if (dataset, seed) != active_fold:
            active_fold = (dataset, seed)
            raw = raw_split(dataset, seed, validation=False)
            prepared = {}

        prep_key = (config["scaler"], config["poly"])
        if prep_key not in prepared:
            prepared[prep_key] = prepare(raw, *prep_key, seed, validation=False)
        arrays = prepared[prep_key]
        n = len(arrays[1])

        buffers = BUFFERS.get(name, 0)
        if buffers:
            available = (
                windows_available_commit_gib() if paging
                else psutil.virtual_memory().available / GIB
            )
            required = buffers * 8 * n ** 2 / GIB + (2 if paging else .5)
            if available < required:
                pending += 1
                print(f"[PENDING RAM] {dataset} seed={seed} {name} | "
                      f"need ~{required:.1f} GiB, available {available:.1f} GiB", flush=True)
                continue

        print(f"[TEST START] {dataset} seed={seed} {name}", flush=True)
        try:
            scores = fit_score(name, json.loads(config["params"]), arrays, seed)
        except MemoryError:
            pending += 1
            print(f"[PENDING FIT] {dataset} seed={seed} {name}: MemoryError", flush=True)
            continue

        row = {
            "dataset": dataset, "seed": seed, "model": name,
            "scaler": config["scaler"], "poly": config["poly"], "params": config["params"],
            "validation_mcc": config["mcc"], "n_train": n, "n_test": len(arrays[3]),
            **scores,
        }
        write_json(path, row)
        print(f"[TEST DONE] MCC={scores['mcc']:.4f} ACC={scores['accuracy']:.2f}%", flush=True)

    return pending


def save_tests(out):
    rows = [read_json(path) for path in sorted((out / "test").rglob("*.json"))]
    write_csv(out / "test_runs.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["model"]].append(row)

    summary = []
    for (dataset, name), runs in sorted(groups.items()):
        if {row["seed"] for row in runs} != set(SEEDS):
            continue

        item = {"dataset": dataset, "model": name, "n_seeds": len(runs)}
        for metric in METRICS:
            values = [row[metric] for row in runs]
            item[f"{metric}_mean"] = mean(values)
            item[f"{metric}_sample_std"] = stdev(values)
        summary.append(item)

    write_csv(out / "summary.csv", summary)
    return len(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("validation", "test", "both"), default="both")
    parser.add_argument("--models", nargs="+", choices=GRID, default=tuple(GRID))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--allow-paging", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "table7_s1_equal_tuning")
    args = parser.parse_args()

    out = args.out.resolve()
    models = tuple(dict.fromkeys(args.models))
    folds = list(product(dict.fromkeys(args.datasets), SEEDS))
    keys = [(dataset, seed, name) for dataset, seed in folds for name in models]

    stamp = protocol_stamp(ROOT)
    stamp.pop("spectral_protocol", None)
    deps = [Path(__file__).resolve()] + [
        ROOT / "code" / name for name in (
            "run_s1_fair.py", "cpai/baselines.py", "nnfst_paper.py",
            "run_table8_knfst_nnfst_s2.py",
        )
    ]
    stamp["runner_sources"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in deps
    }
    check_protocol(out, stamp, parser, dry_run=False)

    if args.phase in ("validation", "both"):
        print(f"Validation plan: {len(keys) * len(PREP) * 6} trials, including saved rows.",
              flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(validate_fold, out, dataset, seed, models)
                for dataset, seed in folds
            ]
            for future in futures:
                future.result()

    selected = collect_validation(out)
    missing = set(keys) - selected.keys()
    if missing:
        print(f"Missing selected configurations: {len(missing)}. See validation_runs.csv.",
              flush=True)
        return 2

    print(f"Selected configurations for this run: {len(keys)} | {out}", flush=True)
    if args.phase == "validation":
        return 0

    try:
        pending = run_tests(out, keys, selected, args.allow_paging and os.name == "nt")
    finally:
        complete = save_tests(out)
        print(f"Complete dataset/model pairs: {complete} | {out}", flush=True)

    return 2 if pending else 0


if __name__ == "__main__":
    raise SystemExit(main())