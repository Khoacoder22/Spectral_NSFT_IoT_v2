import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

import rerank1600 as runner


spectral = runner.spectral
REPO = Path(__file__).resolve().parents[1]
INPUT = REPO / "results" / "rerank1600_bot_iot" / "inputs"
OUT = REPO / "results" / "rerank1600_iotid20"

DATASET = "IoTID20"
SEEDS = (42, 43, 44)
TRAIN_LIMIT = 1600
TOP_K = 3

SOURCES = {
    "Spectral NFST": ("s1_fair_3scalers", "validation.csv", "feature", "parameter"),
    "nNFST": ("nnfst_s1_3scalers", "validation_runs.csv", "poly", "r"),
}


def validate(model, seed, candidates):
    import numpy as np
    from nnfst_competitor16_pipeline import load_nested_inner

    prepared = {}
    shortlist = []

    def arrays(config):
        key = config["scaler"], config["poly"]
        if key not in prepared:
            prepared[key] = load_nested_inner(
                DATASET, spectral.LIMIT, *key, seed,
                spectral.VALIDATION_FRACTION, TRAIN_LIMIT,
            )[:4]
        return prepared[key]

    for candidate in sorted(candidates, key=runner.rank_key):
        matching = [
            item for item in shortlist
            if all(item[k] == candidate[k] for k in ("scaler", "gamma", "parameter"))
        ]
        if any(
            all(np.array_equal(a, b) for a, b in zip(arrays(candidate), arrays(item)))
            for item in matching
        ):
            continue

        shortlist.append(candidate)
        if len(shortlist) == TOP_K:
            break

    if len(shortlist) != TOP_K:
        raise ValueError(f"Thiếu {TOP_K} cấu hình khác nhau cho {model}, seed {seed}.")

    results = []
    for candidate in shortlist:
        settings = runner.config(candidate)
        scores = runner.fit_scores(model, settings, arrays(settings))
        results.append({
            "model": model,
            "dataset": spectral.dataset_key(DATASET),
            "seed": seed,
            **settings,
            **scores,
        })

    best = min(results, key=runner.rank_key)
    print(model, seed, f"validation MCC={best['mcc']:.6f}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("validation", "test"), required=True)
    parser.add_argument("--allow-paging", action="store_true")
    args = parser.parse_args()

    spectral.configure(REPO)
    runner.OUT = OUT
    dataset_key = spectral.dataset_key(DATASET)

    live = spectral.protocol_stamp(REPO)
    fingerprints = {}
    jobs = {}
    old_tests = {}

    for model, (folder, val_file, poly_column, parameter_column) in SOURCES.items():
        source = INPUT / folder
        for filename in ("protocol.json", val_file, "test_runs.csv"):
            path = source / filename
            if not path.is_file():
                parser.error(f"Thiếu file nguồn: {path}")
            fingerprints[f"{folder}/{filename}"] = sha256(path.read_bytes()).hexdigest()

        protocol = spectral.read_json(source / "protocol.json")
        if model == "Spectral NFST":
            if protocol != live:
                parser.error("Protocol Spectral NFST không khớp code hoặc dữ liệu.")
        else:
            code = dict(live["repo_code"])
            code["nnfst_paper.py"] = sha256(
                (REPO / "code" / "nnfst_paper.py").read_bytes()
            ).hexdigest()
            if (protocol["repo"], protocol["datasets"], protocol["repo_code"]) != (
                live["repo"], live["datasets"], code
            ):
                parser.error("Protocol nNFST không khớp code hoặc dữ liệu.")

        validation = runner.read_csv(source / val_file)
        previous = runner.read_csv(source / "test_runs.csv")
        for seed in SEEDS:
            key = model, dataset_key, seed
            jobs[key] = [
                {**runner.config(row, poly_column, parameter_column), "mcc": float(row["mcc"])}
                for row in validation
                if row["dataset"] == dataset_key and int(row["seed"]) == seed
            ]
            prior = [
                row for row in previous
                if row["dataset"] == dataset_key and int(row["seed"]) == seed
            ]
            if len(jobs[key]) < TOP_K or len(prior) != 1:
                parser.error(f"Thiếu kết quả nguồn cho {key}.")
            old_tests[key] = {
                **runner.config(prior[0], poly_column, parameter_column),
                **{metric: float(prior[0][metric]) for metric in runner.METRICS},
            }

    stamp = {
        "version": 1,
        "dataset": dataset_key,
        "top_k": TOP_K,
        "train_limit": TRAIN_LIMIT,
        "deduplication": "exact_prepared_arrays",
        "inputs": fingerprints,
    }
    spectral.check_protocol(OUT, stamp, parser, dry_run=False)
    selected_file = OUT / "selected.csv"

    if args.phase == "validation":
        groups = [validate(model, seed, jobs[model, data, seed])
                  for model, data, seed in jobs]
        spectral.write_csv(OUT / "validation_runs.csv", [row for group in groups for row in group])
        spectral.write_csv(selected_file, [min(group, key=runner.rank_key) for group in groups])
        print(f"Validation complete: {selected_file}")
        return

    if not selected_file.is_file():
        parser.error("Chạy --phase validation trước.")

    selected = runner.read_csv(selected_file)
    if len(selected) != len(jobs) or {runner.fold_key(row) for row in selected} != set(jobs):
        parser.error("Cần đủ sáu cấu hình validation của hai mô hình.")

    results = [
        runner.evaluate(row, old_tests[runner.fold_key(row)], args.allow_paging)
        for row in selected
    ]

    summary = []
    for model in SOURCES:
        rows = [row for row in results if row["model"] == model]
        item = {"model": model, "dataset": dataset_key, "n_seeds": len(rows)}
        for metric in runner.METRICS:
            values = [row[metric] for row in rows]
            item[f"{metric}_mean"] = mean(values)
            item[f"{metric}_sample_std"] = stdev(values)
        summary.append(item)

    spectral.write_csv(OUT / "test_runs.csv", results)
    spectral.write_csv(OUT / "summary.csv", summary)
    print(f"Test complete: {OUT / 'summary.csv'}")


if __name__ == "__main__":
    main()