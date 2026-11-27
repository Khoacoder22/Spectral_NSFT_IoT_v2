import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

import run_s1_fair as spectral
import run_nnfst_s1_fair as nnfst


REPO = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO / "results" / "gamma_focus"
OUT = REPO / "results" / "rerank1600"

DATASETS = ("5G_NIDD", "N_BaIoT")
SEEDS = (42, 43, 44)
SOURCE_GAMMAS = [0.001, 0.003, 0.01]
METRICS = ("mcc", "macro_f1", "accuracy")
TOP_K = 3
TRAIN_LIMIT = 1600

SOURCES = {
    "Spectral NFST": ("results_spectral", "validation.csv", "feature", "parameter"),
    "nNFST": ("results_nnfst", "validation_runs.csv", "poly", "r"),
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def config(row, poly_column="poly", parameter_column="parameter"):
    return {
        "scaler": row["scaler"],
        "poly": int(row[poly_column]),
        "gamma": float(row["gamma"]),
        "parameter": int(row[parameter_column]),
    }


def fold_key(row):
    return row["model"], row["dataset"], int(row["seed"])


def rank_key(row):
    return (
        -float(row["mcc"]),
        spectral.SCALERS.index(row["scaler"]),
        row["poly"],
        row["parameter"],
        row["gamma"],
    )


def fit_scores(model, settings, arrays):
    if model == "Spectral NFST":
        estimator = spectral.make_model(settings["gamma"], settings["parameter"])
        scores, _, _ = spectral.fit_and_score(estimator, arrays)
    else:
        scores = nnfst.score(
            {
                "r": settings["parameter"],
                "gamma": settings["gamma"],
                "kernel": spectral.KERNEL,
                "relative_tol": nnfst.RELATIVE_TOL,
            },
            arrays,
        )
    return {metric: float(scores[metric]) for metric in METRICS}


def validate(task):
    from nnfst_competitor16_pipeline import load_nested_inner

    model, dataset, seed, shortlist = task
    name = spectral.dataset_key(dataset)
    path = OUT / "checkpoints" / "validation" / f"{model}_{name}_{seed}.json"
    saved = spectral.read_json(path)
    if saved is not None:
        return saved

    prepared = {}
    results = []
    for settings in shortlist:
        split_key = settings["scaler"], settings["poly"]
        if split_key not in prepared:
            prepared[split_key] = load_nested_inner(
                dataset, spectral.LIMIT, *split_key, seed,
                spectral.VALIDATION_FRACTION, TRAIN_LIMIT,
            )[:4]
        scores = fit_scores(model, settings, prepared[split_key])
        results.append({
            "model": model, "dataset": name, "seed": seed, **settings, **scores,
        })

    spectral.write_json(path, results)
    print(model, name, seed, "validation MCC", round(min(results, key=rank_key)["mcc"], 6), flush=True)
    return results


def evaluate(winner, previous, allow_paging):
    import psutil
    from run_nnfst_paper import load_prepared

    model, name, seed = fold_key(winner)
    settings = config(winner)
    path = OUT / "checkpoints" / "test" / f"{model}_{name}_{seed}.json"
    saved = spectral.read_json(path)
    if saved is not None:
        if config(saved) != settings:
            raise ValueError(f"Cấu hình test đã đổi: {path}")
        return saved

    if config(previous) == settings:
        scores = {metric: float(previous[metric]) for metric in METRICS}
        source = "reused_test"
    else:
        dataset = name.removesuffix(f"_{spectral.LIMIT}")
        arrays = load_prepared(
            dataset, spectral.LIMIT, settings["scaler"], settings["poly"], seed
        )

        if allow_paging:
            available = spectral.windows_available_commit_gib()
            reserve = spectral.PAGING_RESERVE_GIB
        else:
            available = psutil.virtual_memory().available / spectral.GIB
            reserve = spectral.RAM_RESERVE_GIB

        buffers = 8 if model == "Spectral NFST" else 12
        required = 0.4 + buffers * 8 * len(arrays[1]) ** 2 / spectral.GIB + reserve
        if available < required:
            raise SystemExit(
                f"{model} {name} seed {seed}: cần khoảng {required:.1f} GiB, "
                f"đang có {available:.1f} GiB. Các lượt đã xong đã được lưu."
            )

        scores = fit_scores(model, settings, arrays)
        source = "new_test"

    result = {
        "model": model, "dataset": name, "seed": seed, **settings,
        "validation_mcc": float(winner["mcc"]), **scores, "source": source,
    }
    spectral.write_json(path, result)
    print(model, name, seed, "test MCC", round(scores["mcc"], 6), source, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("validation", "test"), required=True)
    parser.add_argument("--allow-paging", action="store_true")
    args = parser.parse_args()
    spectral.configure(REPO)

    live = spectral.protocol_stamp(REPO)
    live["spectral_protocol"]["gammas"] = SOURCE_GAMMAS

    inputs = {}
    tasks = []
    old_tests = {}

    for model, (directory, validation_file, poly_column, parameter_column) in SOURCES.items():
        source = SOURCE_ROOT / directory
        for filename in ("protocol.json", validation_file, "test_runs.csv"):
            path = source / filename
            if not path.is_file():
                parser.error(f"Thiếu file nguồn: {path}")
            inputs[f"{directory}/{filename}"] = sha256(path.read_bytes()).hexdigest()

        protocol = spectral.read_json(source / "protocol.json")
        if model == "Spectral NFST":
            if protocol != live:
                parser.error("Protocol Spectral NFST cũ không khớp code hoặc dữ liệu hiện tại.")
        else:
            code = dict(live["repo_code"])
            code["nnfst_paper.py"] = sha256(
                (REPO / "code" / "nnfst_paper.py").read_bytes()
            ).hexdigest()
            if (protocol["repo"], protocol["datasets"], protocol["repo_code"]) != (
                live["repo"], live["datasets"], code
            ):
                parser.error("Protocol nNFST cũ không khớp code hoặc dữ liệu hiện tại.")
            if protocol["nnfst_protocol"]["gammas"] != SOURCE_GAMMAS:
                parser.error("Dải gamma nguồn của nNFST không khớp.")

        validation = read_csv(source / validation_file)
        previous = read_csv(source / "test_runs.csv")
        for dataset in DATASETS:
            name = spectral.dataset_key(dataset)
            for seed in SEEDS:
                key = model, name, seed
                candidates = [
                    {**config(row, poly_column, parameter_column), "mcc": float(row["mcc"])}
                    for row in validation
                    if row["dataset"] == name and int(row["seed"]) == seed
                ]
                matches = [
                    row for row in previous
                    if row["dataset"] == name and int(row["seed"]) == seed
                ]
                if len(candidates) < TOP_K or len(matches) != 1:
                    parser.error(f"Thiếu kết quả nguồn cho {key}.")

                shortlist = [
                    config(row) for row in sorted(candidates, key=rank_key)[:TOP_K]
                ]
                tasks.append((model, dataset, seed, shortlist))
                old_tests[key] = {
                    **config(matches[0], poly_column, parameter_column),
                    **{metric: float(matches[0][metric]) for metric in METRICS},
                }

    stamp = {"version": 1, "top_k": TOP_K, "train_limit": TRAIN_LIMIT, "inputs": inputs}
    spectral.check_protocol(OUT, stamp, parser, dry_run=False)
    selected_file = OUT / "selected.csv"

    if args.phase == "validation":
        with ProcessPoolExecutor(
            max_workers=2, initializer=spectral.configure, initargs=(REPO,)
        ) as pool:
            groups = list(pool.map(validate, tasks))
        spectral.write_csv(OUT / "validation_runs.csv", [row for group in groups for row in group])
        spectral.write_csv(selected_file, [min(group, key=rank_key) for group in groups])
        print(f"Validation complete: {selected_file}")
        return

    if not selected_file.is_file():
        parser.error("Chạy --phase validation trước.")
    winners = read_csv(selected_file)
    if len(winners) != len(old_tests) or {fold_key(row) for row in winners} != set(old_tests):
        parser.error("Cần đủ cấu hình đã chọn cho cả hai mô hình.")

    results = [
        evaluate(row, old_tests[fold_key(row)], args.allow_paging)
        for row in winners
    ]

    summary = []
    for model in SOURCES:
        for dataset in DATASETS:
            name = spectral.dataset_key(dataset)
            rows = [row for row in results if row["model"] == model and row["dataset"] == name]
            item = {"model": model, "dataset": name, "n_seeds": len(rows)}
            for metric in METRICS:
                values = [row[metric] for row in rows]
                item[f"{metric}_mean"] = mean(values)
                item[f"{metric}_sample_std"] = stdev(values)
            summary.append(item)

    spectral.write_csv(OUT / "test_runs.csv", results)
    spectral.write_csv(OUT / "summary.csv", summary)
    print(f"Test complete: {OUT / 'summary.csv'}")


if __name__ == "__main__":
    main()