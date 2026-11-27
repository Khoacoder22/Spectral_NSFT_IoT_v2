"""Tune and test Spectral NFST on the eight closed-set 1K datasets."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from contextlib import redirect_stdout
import csv
import hashlib
import io
from itertools import product
import json
import os
from pathlib import Path
from statistics import mean, stdev
import sys
from time import perf_counter


DATASETS = (
    "5G_NIDD", "BoT_IoT", "CIC_IoT2023", "Edge_IIoTset",
    "IoTID20", "N_BaIoT", "ToN_IoT", "UNSW_NB15",
)
MODEL = "Spectral NFST"
SEEDS = (42, 43, 44)
LIMIT = 1000
FEATURES = (-1, 0)
GAMMAS = (0.001, 0.01, 0.1)
Q_VALUES = (2, 3, 4, 5)
QUANTILE_SCALER = "QuantileTransformer"
SCALERS = (QUANTILE_SCALER, "StandardScaler", "RobustScaler")
VALIDATION_CONFIGS = frozenset(
    (MODEL, scaler, feature, gamma, q)
    for scaler, feature, gamma, q in product(SCALERS, FEATURES, GAMMAS, Q_VALUES)
)
KERNEL = "l05_exponential_kernel"
VALIDATION_FRACTION = 0.2
TUNING_LIMIT = 800
METRICS = ("mcc", "macro_f1", "accuracy")
GIB = 1024 ** 3
RAM_RESERVE_GIB = 0.5
PAGING_RESERVE_GIB = 2.0
WHITEN_EIGENVALUE_FLOOR = 0.01


def configure(repo):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo / "code"))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"


def dataset_key(dataset):
    return f"{dataset}_{LIMIT}"


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8-sig", newline="")
    os.replace(temporary, path)


def write_json(path, data):
    atomic_write(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def read_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else default


def write_csv(path, records):
    if records:
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
        atomic_write(path, output.getvalue())


def validation_path(out, dataset, seed):
    return out / "checkpoints" / "validation" / f"{dataset_key(dataset)}_{seed}.json"


def test_path(out, row):
    return out / "checkpoints" / "test" / f"{row['dataset']}_{row['seed']}_spectral.json"


def configuration_id(row):
    return (row["model"], row["scaler"], row["feature"], row["gamma"], row["parameter"])


def validation_record(dataset, seed, scaler, feature, gamma, q, outer_train_rows, scores):
    return {
        "dataset": dataset, "seed": seed, "model": MODEL, "scaler": scaler,
        "feature": feature, "gamma": gamma,
        "parameter_name": "Q", "parameter": q, "outer_train_rows": outer_train_rows,
        **scores, "source": "new_validation",
    }


def make_model(gamma, q):
    from cpai.models import SpectralNFST

    return SpectralNFST(n_components=q, kernel=KERNEL, gamma=gamma)


def predict_with_whitened_distances(model, X):
    """Classify by nearest centroid after whitening with training centroids."""
    import numpy as np
    from scipy.spatial.distance import cdist

    centroids = model.centroids_
    covariance = np.atleast_2d(np.cov(centroids, rowvar=False))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if eigenvalues[-1] <= 0:
        return model.predict(X)
    floor = WHITEN_EIGENVALUE_FLOOR * eigenvalues[-1]
    basis = eigenvectors / np.sqrt(np.maximum(eigenvalues, floor))
    distances = cdist(model.transform(X) @ basis, centroids @ basis, metric="euclidean")
    return model.component_labels_[distances.argmin(axis=1)]


def fit_and_score(model, arrays, *, whiten_distances=False):
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

    x_train, y_train, x_eval, y_eval = arrays
    started = perf_counter()
    with redirect_stdout(io.StringIO()):
        model.fit(x_train, y_train)
        fit_seconds = perf_counter() - started
        started = perf_counter()
        predicted = (predict_with_whitened_distances(model, x_eval)
                     if whiten_distances else model.predict(x_eval))
    predict_seconds = perf_counter() - started
    return {
        "mcc": float(matthews_corrcoef(y_eval, predicted)),
        "macro_f1": 100 * float(f1_score(y_eval, predicted, average="macro", zero_division=0)),
        "accuracy": 100 * float(accuracy_score(y_eval, predicted)),
    }, fit_seconds, predict_seconds


def spectral_validation(path):
    return [row for row in read_json(path, []) if row["model"] == MODEL]


def validation_cache(out, quantile_source, dataset, seed):
    current = spectral_validation(validation_path(out, dataset, seed))
    done = {configuration_id(row): row for row in current}
    if len(done) != len(current) or done.keys() - VALIDATION_CONFIGS:
        raise ValueError(f"Invalid validation checkpoint for {dataset_key(dataset)}, seed {seed}.")
    if quantile_source is not None:
        for row in spectral_validation(validation_path(quantile_source, dataset, seed)):
            if row["dataset"] != dataset_key(dataset) or row["seed"] != seed:
                raise ValueError(f"Quantile validation checkpoint has the wrong dataset or seed: {dataset}, {seed}.")
            cached = {**row, "scaler": QUANTILE_SCALER, "source": "reused_quantile_validation"}
            key = configuration_id(cached)
            if key not in VALIDATION_CONFIGS:
                raise ValueError(f"Unexpected Quantile validation configuration: {key}.")
            done.setdefault(key, cached)
    return done


def validate_fold(out, quantile_source, dataset, seed, *, whiten_distances=False):
    # Use the competitor's data split and preprocessing for matching evaluation.
    from nnfst_competitor16_pipeline import load_nested_inner

    path = validation_path(out, dataset, seed)
    done = validation_cache(out, quantile_source, dataset, seed)
    if done:
        write_json(path, list(done.values()))
    name = dataset_key(dataset)
    for scaler, feature in product(SCALERS, FEATURES):
        inner = None
        for gamma, q in product(GAMMAS, Q_VALUES):
            key = (MODEL, scaler, feature, gamma, q)
            if key in done:
                continue
            if inner is None:
                inner = load_nested_inner(
                    dataset, LIMIT, scaler, feature, seed, VALIDATION_FRACTION, TUNING_LIMIT
                )
            scores, _, _ = fit_and_score(make_model(gamma, q), inner[:4], whiten_distances=whiten_distances)
            done[key] = validation_record(name, seed, scaler, feature, gamma, q, inner[5], scores)
            write_json(path, list(done.values()))
    return name, seed, len(done)


def selections(out, folds):
    validation = []
    selected = []
    for dataset, seed in folds:
        path = validation_path(out, dataset, seed)
        rows = spectral_validation(path)
        if len(rows) != len(VALIDATION_CONFIGS) or {configuration_id(row) for row in rows} != VALIDATION_CONFIGS:
            raise ValueError(f"Finish validation before running test for {dataset_key(dataset)}, seed {seed}.")
        validation.extend(rows)
        best = min(rows, key=lambda row: (
            -row["mcc"], SCALERS.index(row["scaler"]), row["feature"], row["parameter"], row["gamma"],
        ))
        selected.append(best)
    write_csv(out / "validation.csv", validation)
    write_csv(out / "selected.csv", selected)
    return selected


def test_record(row, scores, n_train, n_test, fit_seconds, predict_seconds, source):
    keys = ("dataset", "seed", "model", "scaler", "feature", "gamma", "parameter_name", "parameter")
    return {
        **{key: row[key] for key in keys}, "validation_mcc": row["mcc"],
        **scores, "n_train": n_train, "n_test": n_test, "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds, "source": source,
    }


def test_selected(out, row, *, whiten_distances=False):
    if row["model"] != MODEL:
        raise ValueError(f"This runner only evaluates {MODEL}.")

    from run_nnfst_paper import load_prepared

    dataset = row["dataset"].removesuffix(f"_{LIMIT}")
    arrays = load_prepared(dataset, LIMIT, row["scaler"], row["feature"], row["seed"])
    model = make_model(row["gamma"], row["parameter"])
    scores, fit_seconds, predict_seconds = fit_and_score(model, arrays, whiten_distances=whiten_distances)
    result = test_record(row, scores, len(arrays[1]), len(arrays[3]), fit_seconds, predict_seconds, "new_test")
    write_json(test_path(out, row), result)
    return result


def show_test(row):
    print(f"[TEST] {row['dataset']} seed={row['seed']} {row['model']} scaler={row['scaler']} "
          f"MCC={row['mcc']:.4f} ACC={row['accuracy']:.2f}% ({row['source']})", flush=True)


def windows_available_commit_gib():
    from ctypes import Structure, WinDLL, WinError, byref, c_ulonglong, get_last_error, sizeof
    from ctypes.wintypes import BOOL, DWORD, LPVOID

    class MemoryStatus(Structure):
        _fields_ = [
            ("length", DWORD), ("load", DWORD),
            ("total_physical", c_ulonglong), ("available_physical", c_ulonglong),
            ("total_commit", c_ulonglong), ("available_commit", c_ulonglong),
            ("total_virtual", c_ulonglong), ("available_virtual", c_ulonglong),
            ("extended_virtual", c_ulonglong),
        ]

    status = MemoryStatus()
    status.length = sizeof(status)
    kernel32 = WinDLL("kernel32", use_last_error=True)
    query = kernel32.GlobalMemoryStatusEx
    query.argtypes = [LPVOID]
    query.restype = BOOL
    if not query(byref(status)):
        raise WinError(get_last_error())
    return status.available_commit / GIB


def reuse_quantile_test(out, quantile_source, row):
    if quantile_source is None or row["scaler"] != QUANTILE_SCALER:
        return None
    old = read_json(test_path(quantile_source, row))
    if old is None or old["source"] != "new_test":
        return None
    cached = {**old, "scaler": QUANTILE_SCALER, "source": "reused_quantile_test"}
    if (
        cached["dataset"] != row["dataset"] or cached["seed"] != row["seed"]
        or configuration_id(cached) != configuration_id(row) or cached["validation_mcc"] != row["mcc"]
    ):
        return None
    write_json(test_path(out, row), cached)
    return cached


def test_all(pool, out, quantile_source, selected, workers, memory_budget, *, whiten_distances=False):
    pending = []
    all_tests = []
    for row in selected:
        path = test_path(out, row)
        result = read_json(path)
        if result is not None and (
            result["dataset"] != row["dataset"] or result["seed"] != row["seed"]
            or configuration_id(result) != configuration_id(row) or result["validation_mcc"] != row["mcc"]
        ):
            raise ValueError(f"Test checkpoint does not match its locked validation configuration: {path}")
        if result is None:
            result = reuse_quantile_test(out, quantile_source, row)
        if result is None:
            # Dense kernels and factorizations hold several N-by-N float64 arrays at once.
            estimated_gib = 0.4 + 8 * 8 * row["outer_train_rows"] ** 2 / GIB
            pending.append((estimated_gib, row))
        else:
            all_tests.append(result)
            show_test(result)

    pending.sort(key=lambda job: job[0])
    active = {}
    while pending or active:
        if pending and len(active) < workers:
            cost, row = pending[0]
            if cost + sum(active.values()) <= memory_budget():
                pending.pop(0)
                print(f"[START TEST] {row['dataset']} seed={row['seed']} {row['model']}", flush=True)
                active[pool.submit(test_selected, out, row, whiten_distances=whiten_distances)] = cost
                continue
        if not active:
            break
        finished, _ = wait(active, return_when=FIRST_COMPLETED)
        for future in finished:
            del active[future]
            result = future.result()
            all_tests.append(result)
            show_test(result)

    ordered = sorted(all_tests, key=lambda row: (row["dataset"], row["seed"], row["model"]))
    write_csv(out / "test_runs.csv", ordered)
    return ordered, pending


def write_summary(out, records, datasets, seeds, *, whiten_distances=False):
    summary = []
    for dataset in datasets:
        name = dataset_key(dataset)
        subset = [row for row in records if row["dataset"] == name]
        if sorted(row["seed"] for row in subset) != sorted(seeds):
            continue
        row = {"dataset": name, "model": MODEL, "seeds": ",".join(map(str, sorted(seeds))), "n_seeds": len(seeds)}
        if whiten_distances:
            row["distance"] = "whitened"
        row["n_reused_tests"] = sum(item["source"] == "reused_quantile_test" for item in subset)
        for metric in METRICS:
            values = [result[metric] for result in subset]
            row[f"{metric}_mean"] = mean(values)
            row[f"{metric}_sample_std"] = stdev(values) if len(values) > 1 else None
        summary.append(row)
    write_csv(out / "summary.csv", summary)


def protocol_stamp(repo):
    code_files = (
        "nnfst_competitor16_pipeline.py", "run_nnfst_paper.py", "cpai/models.py",
        "cpai/preprocessing.py", "cpai/datasets.py", "cpai/kernels.py", "cpai/gaussian_elim.py",
    )
    return {
        "repo": str(repo),
        "repo_code": {name: hashlib.sha256((repo / "code" / name).read_bytes()).hexdigest() for name in code_files},
        "datasets": {item.name: [item.stat().st_size, item.stat().st_mtime_ns]
                     for item in sorted((repo / "data").glob("*.csv")) if "1000" in item.stem},
        "spectral_protocol": {
            "version": 2, "features": list(FEATURES), "gammas": list(GAMMAS), "q": list(Q_VALUES),
            "scalers": list(SCALERS), "kernel": KERNEL, "validation_fraction": VALIDATION_FRACTION,
            "tuning_limit": TUNING_LIMIT,
        },
    }


def check_protocol(out, stamp, parser, *, dry_run):
    manifest = out / "protocol.json"
    previous = read_json(manifest, stamp)
    if previous != stamp:
        parser.error("The data, code, or scaler grid changed. Use a fresh --out directory.")
    if not dry_run:
        write_json(manifest, stamp)


def compatible_quantile_source(path, stamp):
    previous = read_json(path / "protocol.json")
    if previous is None:
        return None
    old_grid = {
        key: value for key, value in stamp["spectral_protocol"].items() if key != "scalers"
    }
    old_grid.update(version=1, scaler=QUANTILE_SCALER)
    if previous == {**stamp, "spectral_protocol": old_grid}:
        return path
    print(f"Quantile checkpoints at {path} do not match the current data/code and validation protocol.",
          file=sys.stderr, flush=True)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    workspace_results = Path(r"C:\Users\Admin\Documents\Codex\2026-11-19\g\outputs")
    here = workspace_results if (workspace_results / "s1_fair_results" / "protocol.json").is_file() else Path(__file__).resolve().parent
    parser.add_argument("--repo", type=Path, default=Path(r"D:\Research-new\Spectral-NFST"))
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--reuse-quantile-from", type=Path, default=here / "s1_fair_results",
        help="Folder containing compatible Quantile-only checkpoints.",
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--phase", choices=("all", "validation", "test"), default="all")
    parser.add_argument(
        "--whiten-distances", action="store_true",
        help="Use regularized whitening of training centroids before computing nearest-centroid distances.",
    )
    parser.add_argument(
        "--allow-paging", action="store_true",
        help="Use Windows commit headroom for test fits that need the page file. Requires --phase test --workers 1.",
    )
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.allow_paging and (sys.platform != "win32" or args.workers != 1 or args.phase != "test"):
        parser.error("--allow-paging requires Windows, --phase test, and --workers 1.")
    default_output = "s1_fair_whitened" if args.whiten_distances else "s1_fair_3scalers"
    repo, out = args.repo.resolve(), (args.out or here / default_output).resolve()
    quantile_path = args.reuse_quantile_from.resolve()
    if out == quantile_path:
        parser.error("--out must be a separate directory from --reuse-quantile-from.")
    datasets, seeds = list(dict.fromkeys(args.datasets)), list(dict.fromkeys(args.seeds))
    folds = list(product(datasets, seeds))
    configure(repo)
    
    import psutil

    stamp = protocol_stamp(repo)
    if args.whiten_distances:
        stamp["spectral_protocol"].update(distance="whitened", eigenvalue_floor=WHITEN_EIGENVALUE_FLOOR)
    check_protocol(out, stamp, parser, dry_run=True)
    quantile_source = None if args.whiten_distances else compatible_quantile_source(quantile_path, stamp)
    trials = len(folds) * len(VALIDATION_CONFIGS)
    completed = sum(len(validation_cache(out, quantile_source, dataset, seed)) for dataset, seed in folds)
    print(f"{len(folds)} folds | workers: {args.workers} (one BLAS thread each) | output: {out}", flush=True)
    if args.whiten_distances:
        print("Distance: regularized whitening fitted from training centroids.", flush=True)
    print(f"{MODEL} validation: {trials} trials ({completed} saved or reusable, {trials - completed} pending).",
          flush=True)
    if args.allow_paging:
        physical = psutil.virtual_memory().available / GIB
        commit = windows_available_commit_gib()
        print(f"Paging enabled. Available RAM: {physical:.1f} GiB. Available Windows commit: {commit:.1f} GiB.",
              flush=True)
    if args.plan:
        if args.phase != "validation":
            saved = sum(test_path(out, {"dataset": dataset_key(dataset), "seed": seed}).is_file()
                        for dataset, seed in folds)
            print(f"Test: {saved} saved, {len(folds) - saved} pending.", flush=True)
        return 0

    check_protocol(out, stamp, parser, dry_run=False)

    if args.phase != "test":
        with ProcessPoolExecutor(max_workers=args.workers, initializer=configure, initargs=(repo,)) as pool:
            jobs = [pool.submit(validate_fold, out, quantile_source, dataset, seed,
                                whiten_distances=args.whiten_distances) for dataset, seed in folds]
            for future in as_completed(jobs):
                name, seed, count = future.result()
                print(f"[VAL DONE] {name} seed={seed} ({count} trials)", flush=True)

    selected = selections(out, folds)
    if args.phase == "validation":
        return 0
    if args.allow_paging:
        memory_budget = lambda: max(0.0, windows_available_commit_gib() - PAGING_RESERVE_GIB)
    else:
        physical_budget = max(0.0, psutil.virtual_memory().available / GIB - RAM_RESERVE_GIB)
        memory_budget = lambda: physical_budget
    with ProcessPoolExecutor(max_workers=args.workers, initializer=configure, initargs=(repo,)) as pool:
        records, pending = test_all(pool, out, quantile_source, selected, args.workers, memory_budget,
                                    whiten_distances=args.whiten_distances)
    write_summary(out, records, datasets, seeds, whiten_distances=args.whiten_distances)

    if pending:
        reserve = PAGING_RESERVE_GIB if args.allow_paging else RAM_RESERVE_GIB
        required = max(cost for cost, _ in pending) + reserve
        resource = "Windows commit headroom" if args.allow_paging else "available RAM"
        print(f"{len(pending)} test fits pending. The largest needs about {required:.1f} GiB of {resource}. "
              f"Close memory-heavy applications and retry the test command. Results: {out}", file=sys.stderr)
        return 2
    print(f"Complete. See {out / 'summary.csv'}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
