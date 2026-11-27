"""Run from the Spectral-NFST repo root. --plan only reads existing results."""
import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "code"))
import run_table7_spectral_fullgrid as r

MODEL = "Spectral NFST"
OLD = r.ROOT / "results" / "table7_spectral_fullgrid"
OUT = r.ROOT / "results" / "table7_spectral_gamma_ext"
# These two runner versions were compared: only the Spectral gamma grid differs.
OLD_HASH = "5639b30f24818ce81bd831ae61c4d9231eb2067f2ef20d35d1f758cb2e670cd4"
NEW_HASH = "aa0e77ec085f0a3eccf5ee426f769065d43b4dc4cd5e274376e9e6b79a5e11ae"


def verify_protocol():
    old = r.read_json(OLD / "protocol.json")
    current = r.protocol_stamp(r.ROOT)
    current.pop("spectral_protocol")
    sources = old["runner_sources"]
    runner = str(Path(r.__file__).resolve())
    if sources[runner] != OLD_HASH:
        raise ValueError("Unexpected source runner in the old results.")
    current["runner_sources"] = {
        path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in sources
    }
    expected = dict(old, runner_sources={**sources, runner: NEW_HASH})
    if current != expected or r.read_json(OUT / "protocol.json", current) != current:
        raise ValueError("Data, code or output protocol differs from the verified runs.")
    return current


def param_key(params):
    return params["gamma"], params["n_components"]


def read_group(dataset, seed, scaler, poly):
    rel = Path(dataset) / str(seed) / MODEL / f"{scaler}_{poly}.json"
    final = OUT / "validation" / rel
    partial = OUT / "resume_partial" / rel
    known = {}
    for path in (OLD / "validation" / rel, partial, final):
        for row in r.read_json(path, []):
            identity = row["dataset"], row["seed"], row["model"], row["scaler"], row["poly"]
            if identity != (dataset, seed, MODEL, scaler, poly):
                raise ValueError(f"Invalid validation record in {path}")
            key = param_key(json.loads(row["params"]))
            if key in known and known[key] != row:
                raise ValueError(f"Conflicting saved scores: {path}, {key}")
            known[key] = row
    todo = [p for p in r.GRID[MODEL] if param_key(p) not in known]
    return known, todo, partial, final


def finish_fold(fold):
    dataset, seed = fold
    raw = None
    trained = 0
    for scaler, poly in r.PREP:
        known, todo, partial, final = read_group(dataset, seed, scaler, poly)
        if todo:
            if raw is None:
                raw = r.raw_split(dataset, seed, validation=True)
            arrays = r.prepare(raw, scaler, poly, seed, validation=True)
            for params in todo:
                scores = r.fit_score(MODEL, params, arrays, seed)
                row = dict(dataset=dataset, seed=seed, model=MODEL, scaler=scaler,
                           poly=poly, params=json.dumps(params), n_train=len(arrays[1]),
                           n_eval=len(arrays[3]), error="", **scores)
                if not all(math.isfinite(row[m]) for m in r.METRICS):
                    raise ValueError(f"Non-finite validation score: {fold}, {params}")
                known[param_key(params)] = row
                r.write_json(partial, list(known.values()))
                trained += 1
        # Use the stock runner's grid order, including for ties.
        ordered = [known[param_key(p)] for p in r.GRID[MODEL]]
        if r.read_json(final) != ordered:
            r.write_json(final, ordered)
        if partial.exists():
            partial.unlink()
    print(f"[VAL DONE] {dataset} seed={seed} | new fits: {trained}", flush=True)


def matches_test(row, winner):
    return (row is not None
            and all(row[k] == winner[k] for k in ("dataset", "seed", "model", "scaler", "poly"))
            and json.loads(row["params"]) == json.loads(winner["params"])
            and row["validation_mcc"] == winner["mcc"]
            and all(math.isfinite(row[m]) for m in r.METRICS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    stamp = verify_protocol()
    folds = list(product(r.DATASETS, r.SEEDS))
    total = len(folds) * len(r.PREP) * len(r.GRID[MODEL])
    missing = sum(len(read_group(d, s, sc, p)[1])
                  for d, s in folds for sc, p in r.PREP)
    print(f"Validation: {total} total | {total-missing} saved | {missing} to fit", flush=True)
    if args.plan:
        return 0

    if not (OUT / "protocol.json").is_file():
        r.write_json(OUT / "protocol.json", stamp)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(finish_fold, folds, chunksize=1))
    selected = r.collect_validation(OUT)
    keys = [(d, s, MODEL) for d, s in folds]
    if any(k not in selected for k in keys):
        raise ValueError("Missing selected configuration; test phase skipped.")

    reused = 0
    for key in keys:
        dataset, seed, model = key
        rel = Path("test") / dataset / str(seed) / f"{model}.json"
        winner = selected[key]
        if (OUT / rel).exists():
            if not matches_test(r.read_json(OUT / rel), winner):
                raise ValueError(f"Existing test does not match validation: {OUT / rel}")
        else:
            previous = r.read_json(OLD / rel)
            if matches_test(previous, winner):
                r.write_json(OUT / rel, previous)
                reused += 1
    print(f"Prior full-grid tests reused in this invocation: {reused}", flush=True)
    try:
        pending = r.run_tests(OUT, keys, selected, os.name == "nt")
    finally:
        complete = r.save_tests(OUT)
        print(f"Complete dataset/model pairs: {complete} | {OUT / 'summary.csv'}", flush=True)
    return 2 if pending else 0


if __name__ == "__main__":
    raise SystemExit(main())
