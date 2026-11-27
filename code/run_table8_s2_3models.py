"""Table 8 S2 using saved settings for Spectral NFST, nNFST and KNFST."""
import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from run_s1_fair import (
    GIB, check_protocol, configure, protocol_stamp, read_json,
    windows_available_commit_gib, write_csv, write_json,
)

ROOT = Path(__file__).resolve().parents[1]
configure(ROOT)

import numpy as np
import psutil

from cpai.datasets import load_dataset
from cpai.models import SpectralNFST
from nnfst_paper import NNFSTPaper
from run_table8_knfst_nnfst_s2 import (
    BENIGN_LABELS, BEST_PARAMS_FILE, OUTPUT_FILE, choose_knfst_gamma,
    fit_knfst, known_validation_labels, metrics_at_calibrated_threshold,
    predict_knfst,
)
from spectral_nfst_experiments import _prepare_multinovelty_data

DATASETS = (
    "IoTID20", "UNSW_NB15", "5G_NIDD", "N_BaIoT",
    "ToN_IoT", "CIC_IoT2023", "BoT_IoT", "Edge_IIoTset",
)
SEEDS = (42, 43, 44)
MODELS = ("Spectral NFST", "nNFST", "KNFST")
KERNEL = "l05_exponential_kernel"
BUFFERS = {"Spectral NFST": 9, "nNFST": 12, "KNFST": 20}
METRICS = ("AUROC", "OS_F1", "NDR", "KRR")
QUANTILE = "QuantileTransformer"
STANDARD = "StandardScaler"

# (scaler, poly, gamma, Q), from Table 6.
SPECTRAL = {
    "5G_NIDD":      (STANDARD, -1, 0.001, 3),
    "BoT_IoT":      (QUANTILE, -1, 0.01, 3),
    "CIC_IoT2023":  (QUANTILE, -1, 0.01, 2),
    "Edge_IIoTset": (QUANTILE, -1, 0.001, 4),
    "IoTID20":      (STANDARD, -1, 0.01, 2),
    "N_BaIoT":      (QUANTILE, -1, 0.001, 2),
    "ToN_IoT":      (STANDARD, 0, 0.1, 2),
    "UNSW_NB15":    (QUANTILE, 0, 0.01, 4),
}

# (scaler, poly, gamma, r), from final S1 validation selections.
NNFST = {
    "5G_NIDD":      (STANDARD, -1, 0.01, 30),
    "BoT_IoT":      (QUANTILE, -1, 0.01, 30),
    "CIC_IoT2023":  (QUANTILE, -1, 0.01, 30),
    "Edge_IIoTset": (QUANTILE, -1, 0.001, 5),
    "IoTID20":      (QUANTILE, -1, 0.001, 30),
    "N_BaIoT":      (QUANTILE, -1, 0.001, 20),
    "ToN_IoT":      (STANDARD, 0, 0.01, 10),
    "UNSW_NB15":    (QUANTILE, 0, 0.01, 30),
}


def load_knfst_settings():
    with BEST_PARAMS_FILE.open(encoding="utf-8-sig", newline="") as file:
        prep = {
            row["Data Type"].removesuffix("_1000"): (row["SCALER"], int(row["Poly"]))
            for row in csv.DictReader(file)
            if row["Data Type"].endswith("_1000")
        }

    gammas = {}
    with OUTPUT_FILE.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        next(reader)
        for row in reader:
            # Only KNFST rows have the same fields as the archived header.
            if len(row) < 2 or row[1] != "KNFST":
                continue
            dataset, label = row[0].removesuffix("_1000"), row[2]
            if row[4] != KERNEL or (row[6], int(row[7])) != prep[dataset]:
                raise ValueError(f"Archived KNFST preprocessing mismatch: {dataset}, {label}")

            key = (dataset, label, int(row[3]))
            gamma = float(row[5])
            if key in gammas and gammas[key] != gamma:
                raise ValueError(f"Conflicting archived KNFST gamma: {key}")
            gammas[key] = gamma

    return prep, gammas


def score(name, arrays, gamma, parameter):
    X, y, cal, test, truth, _ = arrays
    if name == "Spectral NFST":
        model = SpectralNFST(n_components=parameter, kernel=KERNEL, gamma=gamma)
        model.fit(X, y)
        cal_scores = model.anomaly_score(cal)
        pred, scores = model.predict_with_novelty(test, threshold=np.inf)
    elif name == "nNFST":
        model = NNFSTPaper(r=parameter, kernel=KERNEL, gamma=gamma, max_eigensize=0)
        model.fit(X, y)
        _, cal_scores = model.predict_with_novelty(cal)
        pred, scores = model.predict_with_novelty(test)
    else:
        model = fit_knfst(X, y, KERNEL, gamma)
        _, cal_scores = predict_knfst(model, cal)
        pred, scores = predict_knfst(model, test)

    auc, f1, threshold = metrics_at_calibrated_threshold(truth, scores, pred, cal_scores)
    novel = truth == -1
    rejected = scores > threshold
    return {
        "threshold": threshold,
        "AUROC": auc,
        "OS_F1": f1,
        "NDR": 100 * float(rejected[novel].mean()),
        "KRR": 100 * float(rejected[~novel].mean()),
    }


def save_tables(out, rows, expected):
    ordered_rows = sorted(
        rows, key=lambda row: (row["dataset"], row["model"], row["seed"], row["held_out"])
    )
    write_csv(out / "test_runs.csv", ordered_rows)

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"], row["model"]].append(row)

    summary = []
    for (dataset, model), group in sorted(grouped.items()):
        if len(group) != expected.get(dataset):
            continue

        result = {"dataset": dataset, "model": model, "n_runs": len(group)}
        for metric in METRICS:
            by_seed = [
                mean(row[metric] for row in group if row["seed"] == seed)
                for seed in SEEDS
            ]
            result[f"{metric}_mean"] = mean(by_seed)
            result[f"{metric}_sd"] = stdev(by_seed)
        summary.append(result)

    write_csv(out / "summary.csv", summary)
    return len(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-paging", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "table8_s2_saved_configs")
    args = parser.parse_args()

    out = args.out.resolve()
    checkpoints = out / "checkpoints"
    paging = args.allow_paging and os.name == "nt"

    knfst_prep, saved_gammas = load_knfst_settings()
    stamp = protocol_stamp(ROOT)
    stamp.pop("spectral_protocol", None)
    sources = [Path(__file__).resolve(), BEST_PARAMS_FILE, OUTPUT_FILE] + [
        ROOT / "code" / name for name in (
            "run_s1_fair.py", "spectral_nfst_experiments.py",
            "run_table8_knfst_nnfst_s2.py", "nnfst_paper.py",
        )
    ]
    stamp["sources"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources
    }
    check_protocol(out, stamp, parser, dry_run=False)

    rows = [read_json(path) for path in checkpoints.glob("*.json")]
    expected = {}
    pending = 0
    print(f"Output: {out} | archive KNFST settings: {len(saved_gammas)} | cached: {len(rows)}",
          flush=True)

    try:
        for dataset in DATASETS:
            df, _ = load_dataset(dataset, limit=1000)
            labels = sorted(set(df["Label"].astype(str)) - BENIGN_LABELS)
            expected[dataset] = len(labels) * len(SEEDS)

            for label in labels:
                for seed in SEEDS:
                    prepared = {}
                    for name in MODELS:
                        key = json.dumps([dataset, label, seed, name])
                        task_id = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
                        path = checkpoints / f"{task_id}.json"
                        if path.is_file():
                            continue

                        if name == "Spectral NFST":
                            scaler, poly, gamma, parameter = SPECTRAL[dataset]
                            source = "table6_s1"
                        elif name == "nNFST":
                            scaler, poly, gamma, parameter = NNFST[dataset]
                            source = "final_s1_validation"
                        else:
                            scaler, poly = knfst_prep[dataset]
                            gamma = saved_gammas.get((dataset, label, seed))
                            parameter = None
                            source = (
                                "archived_knfst_gamma" if gamma is not None
                                else "known_validation"
                            )

                        preprocessing = (scaler, poly)
                        if preprocessing not in prepared:
                            prepared[preprocessing] = _prepare_multinovelty_data(
                                df, dataset, [label], poly, KERNEL, scaler, seed
                            )

                        arrays = prepared[preprocessing]
                        X, y, cal, _, _, encoder = arrays
                        if not np.array_equal(np.unique(y), np.arange(len(encoder.classes_))):
                            raise ValueError(f"Missing training class: {dataset}, {label}, {seed}")

                        available = (
                            windows_available_commit_gib() if paging
                            else psutil.virtual_memory().available / GIB
                        )
                        reserve = 2 if paging else 0.5
                        required = BUFFERS[name] * 8 * len(y) ** 2 / GIB + reserve
                        task = f"{dataset} | {label} | seed={seed} | {name}"
                        if available < required:
                            pending += 1
                            print(f"[PENDING RAM] {task} | need ~{required:.1f} GiB, "
                                  f"available {available:.1f} GiB", flush=True)
                            continue

                        print(f"[START] {task} | {source} | n_train={len(y)}", flush=True)
                        try:
                            if gamma is None:
                                y_cal = known_validation_labels(df, label, seed)
                                gamma = choose_knfst_gamma(X, y, cal, y_cal, KERNEL, seed)
                            metrics = score(name, arrays, gamma, parameter)
                        except (MemoryError, np.linalg.LinAlgError) as exc:
                            pending += 1
                            print(f"[PENDING FIT] {task} | {type(exc).__name__}: {exc}", flush=True)
                            continue

                        row = {
                            "dataset": dataset, "held_out": label, "seed": seed,
                            "model": name, "n_train": len(y), "scaler": scaler,
                            "poly": poly, "kernel": KERNEL, "gamma": gamma,
                            "Q": parameter if name == "Spectral NFST" else None,
                            "r": parameter if name == "nNFST" else None,
                            "config_source": source,
                            **metrics,
                        }
                        write_json(path, row)
                        rows.append(row)
                        print(f"[DONE {len(rows)}] gamma={gamma:g} | "
                              f"AUROC={metrics['AUROC']:.2f}% | OS-F1={metrics['OS_F1']:.2f}%",
                              flush=True)

            save_tables(out, rows, expected)
    finally:
        pairs = save_tables(out, rows, expected)
        print(f"Saved fits: {len(rows)} | complete dataset/model pairs: {pairs}", flush=True)

    if pending:
        print(f"Pending fits: {pending}. Resume with the same command.", flush=True)
        return 2

    print(f"Complete. See {out / 'summary.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())