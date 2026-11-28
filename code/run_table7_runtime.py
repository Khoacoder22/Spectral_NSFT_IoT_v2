"""Measure S1 fit and test prediction time for all 12 Table 7 models."""

import csv
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

for key in (
    "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import run_table7_spectral_fullgrid as defaults
import run_table8_from_final_s1 as final_s1
from cpai.models import SpectralNFST
from nnfst_paper import NNFSTPaper
from run_nnfst_paper import load_prepared
from run_s1_fair import read_json, write_csv, write_json
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "table7_runtime_12models"
DATASETS = (
    "5G_NIDD", "BoT_IoT", "CIC_IoT2023", "Edge_IIoTset",
    "IoTID20", "N_BaIoT", "ToN_IoT", "UNSW_NB15",
)
MODELS = (
    "KNN", "LDA", "NuSVC", "SGD", "GauNB", "NC", "RNC",
    "KNFST", "nNFST", "LGBM", "CPAI-OvR", "Spectral NFST",
)
SEEDS = (42, 43, 44)


def measure(dataset, seed, name, raw, settings):
    if name in ("nNFST", "Spectral NFST"):
        scaler, poly, kernel, gamma, param, _ = settings[dataset, seed, name]

        if name == "nNFST":
            arrays = load_prepared(dataset, 1000, scaler, poly, seed)
            model = NNFSTPaper(
                r=param, gamma=gamma, kernel=kernel, max_eigensize=0
            )
        else:
            arrays = defaults.s1.prepare(raw, scaler, poly, seed, validation=False)
            model = SpectralNFST(n_components=param, gamma=gamma, kernel=kernel)
    else:
        arrays = defaults.s1.prepare(
            raw, defaults.SCALER, defaults.POLY, seed, validation=False
        )
        model, _ = defaults.make_model(name)
        if name == "LGBM":
            model.set_params(n_jobs=1)

    X, y, X_test, y_test = arrays
    with threadpool_limits(limits=1):
        start = perf_counter()
        model.fit(X, y)
        fitted = perf_counter()
        predictions = model.predict(X_test)
        finished = perf_counter()

    return {
        "dataset": dataset,
        "model": name,
        "seed": seed,
        "n_train": len(y),
        "n_test": len(y_test),
        "fit_seconds": fitted - start,
        "predict_seconds": finished - fitted,
        "mcc": float(defaults.s1.matthews_corrcoef(y_test, predictions)),
    }


def main():
    settings = final_s1.load_settings()
    rows = []
    total = len(DATASETS) * len(SEEDS) * len(MODELS)

    for dataset in DATASETS:
        for seed in SEEDS:
            raw = None
            for name in MODELS:
                path = OUT / "checkpoints" / dataset / str(seed) / f"{name}.json"
                if path.is_file():
                    rows.append(read_json(path))
                    continue

                if raw is None:
                    raw = defaults.s1.raw_split(dataset, seed, validation=False)

                print(f"[START] {dataset} | {seed} | {name}", flush=True)
                try:
                    row = measure(dataset, seed, name, raw, settings)
                except MemoryError as exc:
                    print(f"[PENDING RAM] {dataset} | {seed} | {name}: {exc}",
                          flush=True)
                    continue

                write_json(path, row)
                rows.append(row)
                print(f"[DONE {len(rows)}/{total}] {name} | "
                      f"fit={row['fit_seconds']:.3f}s | "
                      f"predict={row['predict_seconds']:.3f}s", flush=True)

    write_csv(OUT / "test_runs.csv", rows)
    summary = []
    for name in MODELS:
        for dataset in DATASETS:
            group = [r for r in rows if r["model"] == name and r["dataset"] == dataset]
            if {r["seed"] for r in group} == set(SEEDS):
                summary.append({
                    "model": name,
                    "dataset": dataset,
                    "n_seeds": len(group),
                    "fit_mean": mean(r["fit_seconds"] for r in group),
                    "predict_mean": mean(r["predict_seconds"] for r in group),
                })
    write_csv(OUT / "summary.csv", summary)

    print(f"\nCompleted: {len(rows)}/{total} | {OUT}", flush=True)
    if len(rows) != total:
        print("Resume with the same command.")
        return 2

    print("\nLaTeX rows (fit/prediction in seconds):")
    for name in MODELS:
        cells = [
            f"{r['fit_mean']:.2f}/{r['predict_mean']:.3f}"
            for r in summary if r["model"] == name
        ]
        label = r"\textbf{Spectral NFST}" if name == "Spectral NFST" else name
        print(label + " & " + " & ".join(cells) + r" \\")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())