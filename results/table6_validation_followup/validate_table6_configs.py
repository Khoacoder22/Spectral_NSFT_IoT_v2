"""Paired Spectral NFST validation of the fixed Table 6 settings and the saved six-gamma winners."""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


MODEL = "Spectral NFST"
SEEDS = (42, 43, 44)
FOLLOWUP_OFFSET = 707_707
QT = "QuantileTransformer"
# scaler, poly, gamma, Q
TABLE = {
    "5G_NIDD": (QT, -1, 0.01, 2),
    "BoT_IoT": (QT, -1, 0.01, 2),
    "CIC_IoT2023": (QT, -1, 0.1, 3),
    "Edge_IIoTset": (QT, -1, 0.001, 5),
    "IoTID20": (QT, -1, 0.01, 2),
    "N_BaIoT": (QT, -1, 0.001, 2),
    "ToN_IoT": ("StandardScaler", 0, 0.01, 3),
    "UNSW_NB15": (QT, 0, 0.1, 4),
}
METRICS = ("mcc", "macro_f1", "accuracy")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def config(row):
    params = json.loads(row["params"])
    return row["scaler"], int(row["poly"]), float(params["gamma"]), int(params["n_components"])


def checked_reference(runner, source):
    manifest = runner.read_json(source / "protocol.json")
    live = runner.protocol_stamp(runner.ROOT)
    live.pop("spectral_protocol")
    live["runner_sources"] = {
        p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in manifest["runner_sources"]
    }
    if live != manifest:
        raise ValueError("Data or implementation differs from the saved six-gamma run.")
    scores = defaultdict(dict)
    for row in read_csv(source / "validation_runs.csv"):
        if row["model"] != MODEL or row.get("error") or not row["mcc"]:
            continue
        group = scores[row["dataset"], int(row["seed"])]
        cfg, mcc = config(row), float(row["mcc"])
        if cfg in group or not math.isfinite(mcc):
            raise ValueError(f"Invalid saved validation row: {row}")
        group[cfg] = mcc
    winners = {}
    for row in read_csv(source / "selected_on_validation.csv"):
        if row["model"] != MODEL:
            continue
        dataset, seed = row["dataset"], int(row["seed"])
        key, cfg = (dataset, seed), config(row)
        group = scores[key]
        if key in winners or TABLE[dataset] not in group or group[cfg] != max(group.values()) or group[cfg] != float(row["mcc"]):
            raise ValueError(f"Invalid validation winner or missing fixed configuration: {key}")
        winners[key] = cfg
    if set(winners) != {(d, s) for d in TABLE for s in SEEDS}:
        raise ValueError("Expected eight 1K datasets and seeds 42, 43 and 44.")
    return live, winners, scores


def split_for_validation(runner, dataset, seed, mode):
    old = runner.raw_split(dataset, seed, validation=True)
    if mode == "original":
        return old
    # Reserve fresh validation row indices within the original inner-training pool.
    # The old inner-validation and outer-test rows are both excluded for this fold.
    from sklearn.model_selection import train_test_split
    x, y, _, old_val_y = old
    x_fit, x_val, y_fit, y_val = train_test_split(
        x, y, test_size=len(old_val_y), stratify=y, random_state=seed + FOLLOWUP_OFFSET,
    )
    return x_fit, y_fit, x_val, y_val


def fit_pair(runner, dataset, seed, candidate, winner, mode):
    raw = split_for_validation(runner, dataset, seed, mode)
    prepared, scores = {}, {}
    for cfg in dict.fromkeys((candidate, winner)):
        scaler, poly, gamma, q = cfg
        prep_key = (scaler, poly)
        if prep_key not in prepared:
            prepared[prep_key] = runner.prepare(raw, scaler, poly, seed, validation=True)
        result = runner.fit_score(MODEL, {"gamma": gamma, "n_components": q}, prepared[prep_key], seed)
        scores[cfg] = {k: float(result[k]) for k in METRICS}
        if not all(math.isfinite(v) for v in scores[cfg].values()):
            raise ValueError(f"Invalid score for {dataset}, {seed}, {cfg}")
    row = {"dataset": dataset, "seed": seed, "split": mode}
    for label, cfg in (("table6", candidate), ("six_gamma", winner)):
        for k, v in zip(("scaler", "poly", "gamma", "Q"), cfg):
            row[f"{label}_{k}"] = v
        row.update({f"{label}_{k}": v for k, v in scores[cfg].items()})
    row["delta_mcc"] = row["table6_mcc"] - row["six_gamma_mcc"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("followup", "original"), default="followup")
    parser.add_argument("--plan", action="store_true", help="Show existing validation means without fitting")
    args = parser.parse_args()
    repo = Path.cwd()
    if not (repo / "code" / "run_table7_spectral_fullgrid.py").is_file():
        parser.error("Run from the Spectral-NFST repository root.")
    sys.path.insert(0, str(repo / "code"))
    import run_table7_spectral_fullgrid as runner
    from threadpoolctl import threadpool_limits

    source = repo / "results" / "table7_spectral_gamma_ext"
    out = repo / "results" / f"table6_validation_{args.split}"
    live, winners, original = checked_reference(runner, source)
    print("Prior validation MCC means (Table 6 / six-gamma winner):")
    for d, cfg in TABLE.items():
        fixed = mean(original[d, s][cfg] for s in SEEDS)
        old = mean(original[d, s][winners[d, s]] for s in SEEDS)
        print(f"{d:14s} {fixed:.4f} / {old:.4f}")
    if args.plan:
        return
    stamp = dict(version=1, split=args.split, offset=FOLLOWUP_OFFSET, seeds=list(SEEDS),
                 fits=[[d,s,list(TABLE[d]),list(winners[d,s])] for d in TABLE for s in SEEDS],
                 protocol=live, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if (out / "folds").exists() and not (out / "protocol.json").is_file():
        parser.error("Output has checkpoints without a protocol manifest.")
    runner.check_protocol(out, stamp, parser, dry_run=False)
    rows, summary = [], []
    with threadpool_limits(limits=1):
        for d, cfg in TABLE.items():
            group = []
            for seed in SEEDS:
                path = out / "folds" / d / f"{seed}.json"
                row = runner.read_json(path)
                if row is None:
                    print(f"[START VAL] {d} {seed}", flush=True)
                    row = fit_pair(runner, d, seed, cfg, winners[d,seed], args.split)
                    runner.write_json(path, row)
                group.append(row)
                print(f"[VAL] {d} {seed} table6={row['table6_mcc']:.5f} "
                      f"six_gamma={row['six_gamma_mcc']:.5f} delta={row['delta_mcc']:+.5f}", flush=True)
            rows.extend(group)
            record = {"dataset": d, "n_seeds": len(group)}
            for lab in ("table6", "six_gamma"):
                for metric in METRICS:
                    values = [r[f"{lab}_{metric}"] for r in group]
                    record[f"{lab}_{metric}_mean"] = mean(values)
                    record[f"{lab}_{metric}_sd"] = stdev(values)
            record["delta_mcc"] = mean(r["delta_mcc"] for r in group)
            summary.append(record)
            runner.write_csv(out / "validation_runs.csv", rows)
            runner.write_csv(out / "summary.csv", summary)
    better = sum(r["delta_mcc"] > 0 for r in summary)
    print(f"Table 6 higher on {better}/8 datasets by mean validation MCC. See {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
