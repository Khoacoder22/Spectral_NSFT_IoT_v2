"""Re-fit the eight fixed Spectral NFST configurations using the Table 7 test runner."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys


MODEL = "Spectral NFST"
QUANTILE = "QuantileTransformer"
# scaler, feature (poly), gamma, permitted Q values
CONFIGS = {
    "5G_NIDD": (QUANTILE, -1, 0.01, (2, 3, 4, 5)),
    "BoT_IoT": (QUANTILE, -1, 0.01, (2,)),
    "CIC_IoT2023": (QUANTILE, -1, 0.1, (3,)),
    "Edge_IIoTset": (QUANTILE, -1, 0.001, (5,)),
    "IoTID20": (QUANTILE, -1, 0.01, (2,)),
    "N_BaIoT": (QUANTILE, -1, 0.001, (2,)),
    "ToN_IoT": ("StandardScaler", 0, 0.01, (3,)),
    "UNSW_NB15": (QUANTILE, 0, 0.1, (4,)),
}
SEEDS = (42, 43, 44)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def choose_on_validation(runner, source):
    saved = runner.read_json(source / "protocol.json")
    live = runner.protocol_stamp(runner.ROOT)
    live.pop("spectral_protocol")
    live["runner_sources"] = {
        path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in saved["runner_sources"]
    }
    if live != saved:
        raise ValueError("The model, test runner or datasets differ from the saved validation run.")
    selected = {}
    for dataset, (scaler, poly, gamma, qs) in CONFIGS.items():
        for seed in SEEDS:
            path = source / "validation" / dataset / str(seed) / MODEL / f"{scaler}_{poly}.json"
            candidates = {}
            for row in runner.read_json(path):
                params = json.loads(row["params"])
                q = params["n_components"]
                if params["gamma"] != gamma or q not in qs:
                    continue
                if (row["dataset"], row["seed"], row["model"], row["scaler"], row["poly"]) != (
                    dataset, seed, MODEL, scaler, poly
                ) or q in candidates or row["error"] or not all(
                    row[k] is not None and math.isfinite(row[k]) for k in runner.METRICS
                ):
                    raise ValueError(f"Invalid validation row in {path}, Q={q}.")
                candidates[q] = row
            if set(candidates) != set(qs):
                raise ValueError(f"Missing validation Q values in {path}: {set(qs) - candidates.keys()}")
            q = max(qs, key=lambda i: tuple(candidates[i][m] for m in runner.METRICS) + (-i,))
            selected[dataset, seed, MODEL] = candidates[q]
            print(f"{dataset:13} {seed}  {scaler:20} poly={poly:2}  gamma={gamma:g}  "
                  f"Q={q}  val_MCC={candidates[q]['mcc']:.6f}")
    return selected, live


def reference_scores(results):
    # The same nNFST result versions used in the user's latest Table 7.
    pilots = {
        "5G_NIDD": "rerank1600", "N_BaIoT": "rerank1600",
        "BoT_IoT": "rerank1600_bot_iot", "IoTID20": "rerank1600_iotid20",
    }
    base = results / "rerank1600_bot_iot" / "inputs" / "nnfst_s1_3scalers" / "test_runs.csv"
    refs = {}
    for dataset in CONFIGS:
        path = results / pilots[dataset] / "test_runs.csv" if dataset in pilots else base
        rows = [v for v in read_csv(path) if v["model"] == "nNFST"
                and v["dataset"] == dataset + "_1000"]
        if sorted(int(v["seed"]) for v in rows) != list(SEEDS):
            raise ValueError(f"Incomplete nNFST reference for {dataset}.")
        refs[dataset] = [float(v["mcc"]) for v in rows]
    return refs


def compare(runner, out, results, refs):
    archived = read_csv(results / "spectral_nfst_analysis" / "all_numeric_results.csv")
    old = {(v["Dataset"], int(v["Seed"]), v["Scaler"], int(v["Feature"]), float(v["Gamma"]),
            int(v["Q"])): float(v["MCC"]) for v in archived if v["Kernel"] == runner.KERNEL}
    baselines = read_csv(results / "table7_s1_equal_tuning" / "summary.csv")
    runs = read_csv(out / "test_runs.csv")
    report = []
    for dataset in CONFIGS:
        rows = [v for v in runs if v["dataset"] == dataset and v["model"] == MODEL]
        if sorted(int(v["seed"]) for v in rows) != list(SEEDS):
            raise ValueError(f"Incomplete test for {dataset}")
        historical = []
        for v in rows:
            params = json.loads(v["params"])
            key = (dataset + "_1000", int(v["seed"]), v["scaler"], int(v["poly"]),
                   params["gamma"], params["n_components"])
            historical.append(old[key])
        scores = [float(v["mcc"]) for v in rows]
        avg, sd = mean(scores), stdev(scores)
        rival = mean(refs[dataset])
        other = [v for v in baselines if v["dataset"] == dataset and v["model"] not in (MODEL, "nNFST")]
        if len(other) != 10 or len({v["model"] for v in other}) != 10 or any(
            int(v["n_seeds"]) != 3 for v in other
        ):
            raise ValueError(f"Expected ten completed baselines for {dataset}")
        # Dense rank by displayed mean, then lower displayed sample SD, exactly as in Table 7.
        def rank_key(mcc, sample_sd):
            return (float(f"{mcc:.4f}"), -float(f"{sample_sd:.4f}"))
        ranks = {rank_key(float(v["mcc_mean"]), float(v["mcc_sample_std"])) for v in other}
        ranks.add(rank_key(rival, stdev(refs[dataset])))
        ours = rank_key(avg, sd)
        rank = 1 + sum(k > ours for k in ranks)
        item = dict(dataset=dataset, spectral_mcc=avg, historical_same_config_mcc=mean(historical),
                    delta_vs_historical=avg - mean(historical), nnfst_mcc=rival,
                    delta_vs_nnfst=avg - rival, rank_of_12=rank)
        report.append(item)
        print(f"{dataset:13} Spectral={avg:.4f}  historical={mean(historical):.4f}  "
              f"nNFST={rival:.4f}  delta={avg-rival:+.6f}  rank={rank}/12")
    runner.write_csv(out / "comparison.csv", report)
    wins = sum(item["delta_vs_nnfst"] > 0 for item in report)
    print(f"Spectral above nNFST by mean test MCC: {wins}/8. See {out / 'comparison.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--allow-paging", action="store_true")
    parser.add_argument("--nbaiot-924", action="store_true")
    args = parser.parse_args()
    repo = Path.cwd()
    if not (repo / "code" / "run_table7_spectral_fullgrid.py").is_file():
        parser.error("Run from the Spectral-NFST repository root.")
    sys.path.insert(0, str(repo / "code"))
    if args.nbaiot_924:
        import run_table7_s1_equal_tuning as s1
        from run_adaptive_maxst_s1 import split_data
        from threadpoolctl import threadpool_limits

        df, _ = s1.load_dataset("N_BaIoT", limit=1000)
        scaler, poly, gamma, (q,) = CONFIGS["N_BaIoT"]

        params = {"gamma": gamma, "n_components": q}
        rows = []

        with threadpool_limits(limits=1):
            for seed in SEEDS:
                raw = split_data(df, seed, "validation")

                if len(raw[3]) != 924:
                    raise ValueError("Expected 924 validation samples")

                if args.plan:
                    print(seed, "validation=924", "q=", q)
                    continue

                data = s1.prepare(
                    raw, scaler, poly, seed, validation=True
                )

                if (len(data[1]), len(data[3])) != (800, 924):
                    raise ValueError("Expected 800 fit and 924 validation")

                score = s1.fit_score(MODEL, params, data, seed)
                rows.append(score)
                print(seed, "fit=800 val=924", score)

        if rows:
            for key in s1.METRICS:
                print(key, round(mean(row[key] for row in rows), 6))

        return 0
    import run_table7_spectral_fullgrid as runner

    results = repo / "results"
    out = results / "table7_image_configs_recheck"
    selected, protocol = choose_on_validation(runner, results / "table7_spectral_gamma_ext")
    refs = reference_scores(results)
    protocol["fixed_recheck"] = {"version": 1, "selected": list(selected.values())}
    if (out / "test").exists() and not (out / "protocol.json").is_file():
        parser.error(f"Existing checkpoints in {out} have no protocol manifest.")
    runner.check_protocol(out, protocol, parser, dry_run=args.plan)
    if args.plan:
        print(f"Plan OK: {len(selected)} tests, one fit at a time. Output: {out}")
        return 0
    runner.write_csv(out / "selected_for_recheck.csv", list(selected.values()))
    pending = runner.run_tests(out, list(selected), selected, args.allow_paging)
    complete = runner.save_tests(out)
    if pending or complete != 8:
        print(f"Complete datasets: {complete}/8. Resume with the same command.")
        return 2
    compare(runner, out, results, refs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
