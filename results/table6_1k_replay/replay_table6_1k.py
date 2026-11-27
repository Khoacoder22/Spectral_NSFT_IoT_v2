"""Repeat Table 6 validation and test for eight 1K datasets using the repo runners."""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--allow-paging", action="store_true")
    args = parser.parse_args()
    repo = Path.cwd()
    results = repo / "results"
    source = results / "table7_spectral_gamma_ext"
    helper_dir = results / "table6_validation_followup"
    out = results / "table6_1k_replay"
    sys.path[:0] = [str(repo / "code"), str(helper_dir)]
    import run_table7_spectral_fullgrid as runner
    import validate_table6_configs as val
    from threadpoolctl import threadpool_limits

    stamp, winners, _ = val.checked_reference(runner, source)
    stamp.update(
        experiment="fixed-table6-1k-replay", validation="followup",
        scripts={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (Path(__file__), Path(val.__file__))},
        folds=[[d, s, list(val.TABLE[d]), list(w)] for (d, s), w in sorted(winners.items())],
    )
    if out.exists() and any(p.name in ("test", "validation") for p in out.iterdir()) and not (out / "protocol.json").is_file():
        parser.error(f"Missing protocol.json in {out}")
    runner.check_protocol(out, stamp, parser, dry_run=args.plan)
    print(f"8 datasets | 3 splits each | validation then test | {out}", flush=True)
    for dataset, (scaler, poly, gamma, q) in val.TABLE.items():
        print(f"  {dataset:13} {scaler:20} gamma={gamma:g} Q={q} poly={poly}")
    if args.plan:
        return 0

    rows, selected = [], {}
    with threadpool_limits(limits=1):
        for dataset, cfg in val.TABLE.items():
            scaler, poly, gamma, q = cfg
            for seed in val.SEEDS:
                path = out / "validation" / dataset / f"{seed}.json"
                row = runner.read_json(path)
                if row is None:
                    print(f"[VALIDATION] {dataset} {seed}", flush=True)
                    row = val.fit_pair(runner, dataset, seed, cfg, winners[dataset, seed], "followup")
                    runner.write_json(path, row)
                rows.append(row)
                selected[dataset, seed, val.MODEL] = {
                    "scaler": scaler, "poly": poly, "mcc": row["table6_mcc"],
                    "params": json.dumps({"gamma": gamma, "n_components": q}),
                }
        runner.write_csv(out / "validation_runs.csv", rows)
        pending = runner.run_tests(out, selected.keys(), selected, args.allow_paging and os.name == "nt")
    complete = runner.save_tests(out)
    if pending or complete != len(val.TABLE):
        print(f"Complete test datasets: {complete}/8. Resume with the same command.", flush=True)
        return 2

    # Read prior six-gamma test scores only after completing the fixed-config fits.
    reference = {}
    for row in val.read_csv(source / "test_runs.csv"):
        if row["model"] == val.MODEL:
            key = row["dataset"], int(row["seed"])
            if key in reference or val.config(row) != winners[key] or not math.isfinite(float(row["mcc"])):
                raise ValueError(f"Invalid six-gamma test reference: {key}")
            reference[key] = float(row["mcc"])
    if reference.keys() != winners.keys():
        raise ValueError("Missing six-gamma test reference.")
    summary = val.read_csv(out / "summary.csv")
    comparisons = []
    print("Dataset        Val fixed  Val 6gamma  Test fixed Test 6gamma   Delta test")
    for test in summary:
        dataset = test["dataset"]
        group = [r for r in rows if r["dataset"] == dataset]
        fixed_val = mean(r["table6_mcc"] for r in group)
        grid_val = mean(r["six_gamma_mcc"] for r in group)
        fixed_test = float(test["mcc_mean"])
        grid_test = mean(reference[dataset, s] for s in val.SEEDS)
        comparisons.append(dict(dataset=dataset, val_table6=fixed_val, val_six_gamma=grid_val,
                                test_table6=fixed_test, test_six_gamma=grid_test,
                                delta_validation=fixed_val-grid_val, delta_test=fixed_test-grid_test))
        print(f"{dataset:13} {fixed_val:9.4f} {grid_val:10.4f} {fixed_test:11.4f} "
              f"{grid_test:11.4f} {fixed_test-grid_test:+12.6f}")
    runner.write_csv(out / "comparison.csv", comparisons)
    print(f"Complete. See {out / 'comparison.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
