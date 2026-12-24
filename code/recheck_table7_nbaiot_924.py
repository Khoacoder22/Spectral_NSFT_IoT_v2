"""Table 7 S1, N-BaIoT only. Recompute validation on the nNFST inner splits.

From the project root:
    python recheck_table7_nbaiot_924.py --plan
    python recheck_table7_nbaiot_924.py
    python recheck_table7_nbaiot_924.py --grid90

Default: evaluate the original fixed setting. --grid90 separately ranks all
90 Spectral candidates. No test scoring or changes to previous experiments.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path.cwd()
if not (ROOT / "code" / "run_table7_2k_12models.py").is_file():
    raise SystemExit("Start PowerShell in the Spectral-NFST project root.")
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "code"))
import run_table7_2k_12models as r

MODEL = "Spectral NFST"
QUANTILE = "QuantileTransformer"
# scaler, feature (poly), gamma, permitted Q values
CONFIGS = {"N_BaIoT": (QUANTILE, -1, 0.001, (2,))}
DS = "N_BaIoT"
SEEDS = (42, 43, 44)
CAP, N_VAL = 800, 924
KERNEL = "l05_exponential_kernel"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def partitions(df):
    """Use the intersection of the three outer training sets, as in nNFST."""
    y = df["Label"].to_numpy()
    ids = r.np.arange(len(df))
    excluded = r.np.zeros(len(df), dtype=bool)
    for seed in SEEDS:
        _, test = r.s1.train_test_split(ids, stratify=y, test_size=0.2, random_state=seed)
        excluded[test] = True
    pool = ids[~excluded]
    check(len(df) == 9000 and len(pool) == 4618, "Wrong N-BaIoT data or outer split")
    inner = {}
    for seed in SEEDS:
        tr, va = r.s1.train_test_split(pool, stratify=y[pool], test_size=0.2,
                                       random_state=seed + 101101)
        check(len(tr) == 3694 and len(va) == N_VAL and not excluded[tr].any()
              and not excluded[va].any() and not r.np.intersect1d(tr, va).size,
              f"Unexpected inner split for seed {seed}")
        inner[seed] = tr, va
    return inner


def fixed_config():
    scaler, poly, gamma, qs = CONFIGS[DS]
    q, = qs
    return scaler, poly, dict(kernel=KERNEL, gamma=gamma, n_components=q)


def evaluate(df, inner, grid, out):
    X = df.iloc[:, :-1].to_numpy(dtype=r.np.float64)
    y = df["Label"].to_numpy()
    rows = []
    for seed in SEEDS:
        tr, va = inner[seed]
        raw = X[tr], y[tr], X[va], y[va]
        prev = None
        for i, (scaler, poly, params) in enumerate(grid):
            if prev != (scaler, poly):
                arrays = r.s1.prepare(raw, scaler, poly, seed, validation=True)
                prev = scaler, poly
            n_train, n_eval = len(arrays[1]), len(arrays[3])
            check((n_train, n_eval) == (CAP, N_VAL), "Unexpected fit or validation size")
            scores = r.run_model(MODEL, params, arrays)
            check(all(math.isfinite(scores[k]) for k in r.METRICS), "Non-finite metric")
            row = dict(dataset=DS, seed=seed, model=MODEL, scaler=scaler, poly=poly,
                       params=json.dumps(params, sort_keys=True), n_train=n_train,
                       n_eval=n_eval, index=i, **scores)
            rows.append(row)
            if (i + 1) % 15 == 0 or i + 1 == len(grid):
                print(f"seed={seed} {i+1}/{len(grid)} fit={n_train} val={n_eval}", flush=True)
        r.write_csv(out / "validation_runs.csv", rows)
    return rows


def summarize(rows, grid, out):
    ranking = []
    for i, (scaler, poly, params) in enumerate(grid):
        group = [v for v in rows if v["index"] == i]
        check(tuple(v["seed"] for v in group) == SEEDS, "Incomplete seed group")
        ranking.append(dict(dataset=DS, model=MODEL, index=i, n_train=CAP, n_eval=N_VAL,
                            scaler=scaler, poly=poly, gamma=params["gamma"],
                            q=params["n_components"], n_seeds=len(group),
                            **{k + "_mean": mean(v[k] for v in group) for k in r.METRICS},
                            mcc_sd=stdev(v["mcc"] for v in group)))
    ranking.sort(key=lambda x: (-x["mcc_mean"], x["mcc_sd"], x["index"]))
    if len(grid) > 1:
        r.write_csv(out / "validation_ranking.csv",
                    [dict(rank=j, **v) for j, v in enumerate(ranking, 1)])
    original = grid.index(fixed_config())
    fixed = next(v for v in ranking if v["index"] == original)
    r.write_csv(out / "fixed_summary.csv", [fixed])
    r.write_csv(out / "fixed_by_seed.csv", [v for v in rows if v["index"] == original])
    chosen = ranking[0]
    selected = [v for v in rows if v["index"] == chosen["index"]]
    r.write_csv(out / "selected_for_recheck.csv", selected)
    r.write_csv(out / "summary.csv", [chosen])
    print("Original fixed setting", fixed)
    if len(grid) > 1:
        print("Highest mean validation MCC across 90 settings", chosen)
    print("Validation only. No test metrics updated.", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Check splits without fitting or writing")
    parser.add_argument("--grid90", action="store_true", help="Rank the original 90-setting supplementary grid")
    parser.add_argument("--out", type=Path, help="New output directory")
    args = parser.parse_args()
    reference = ROOT / "results" / "table7_nnfst_shared_six_90x3" / "protocol.json"
    stamp = r.read_json(reference)
    path = ROOT / "data" / r._DATASET_FILES[DS, 1000]
    check(stamp and stamp["seeds"] == list(SEEDS) and stamp["cap"] == CAP
          and stamp["datasets"][path.name] == r.digest(path), "nNFST data or protocol mismatch")
    check(r.s1.FIT_CAP == CAP and r.s1.KERNEL == KERNEL, "Unexpected project defaults")
    grid = list(r.spectral_grid()) if args.grid90 else [fixed_config()]
    check(len(grid) == len({json.dumps(x, sort_keys=True) for x in grid}) ==
          (90 if args.grid90 else 1) and fixed_config() in grid, "Unexpected spectral grid")
    df, actual = r.s1.load_dataset(DS, limit=1000)
    check(actual == 1000, "Wrong N-BaIoT variant")
    inner = partitions(df)
    print(f"{DS} | pool=4618 | raw train=3694 | fit={CAP} | validation={N_VAL}"
          f" | {len(grid)} setting(s) x 3 seeds | no test")
    if args.plan:
        return
    mode = "grid90" if args.grid90 else "fixed"
    if args.out is None:
        from datetime import datetime
        name = mode + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out = ROOT / "results" / "table7_nbaiot_924" / name
    else:
        out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    protocol = dict(dataset=DS, model=MODEL, seeds=SEEDS, mode=mode, grid=grid,
                    outer_test_fraction=0.2, inner_val_fraction=0.2, offset=101101,
                    pool="intersection of outer training row IDs", pool_size=4618,
                    n_train=CAP, n_eval=N_VAL, test_scored=False, data_sha256=r.digest(path),
                    reference_sha256=r.digest(reference), script_sha256=r.digest(Path(__file__)),
                    selection="fixed" if not args.grid90 else "mean MCC desc, sample SD asc, index asc")
    r.write_json(out / "protocol.json", protocol)
    r.write_json(out / "split_indices.json",
                 {str(s): dict(raw_train=tr.tolist(), validation=va.tolist())
                  for s, (tr, va) in inner.items()})
    with r.threadpool_limits(limits=1):
        rows = evaluate(df, inner, grid, out)
    summarize(rows, grid, out)


if __name__ == "__main__":
    main()
