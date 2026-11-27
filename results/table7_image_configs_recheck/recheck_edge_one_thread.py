"""Resume only the three Table 7 Edge tests with one thread and a 1.5 GiB reserve."""
import gc
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch


REPO = Path.cwd()
OUT = REPO / "results" / "table7_image_configs_recheck"
MODEL = "Spectral NFST"
DATASET = "Edge_IIoTset"
RESERVE_GIB = 1.5


def run_edge(runner, out, keys, selected, paging):
    if out != OUT or not paging or os.name != "nt":
        raise SystemExit("Run from the repository root on Windows with --allow-paging.")
    pending = []
    for dataset, seed, model in keys:
        path = out / "test" / dataset / str(seed) / (model + ".json")
        if path.is_file():
            continue
        if (dataset, model) != (DATASET, MODEL):
            raise SystemExit(f"Unexpected missing test: {dataset} {seed} {model}.")
        pending.append((seed, path, selected[dataset, seed, model]))
    for seed, path, cfg in pending:
        if not test_one(runner, seed, path, cfg):
            return 1
        gc.collect()
    return 0


def test_one(runner, seed, path, cfg):
    params = json.loads(cfg["params"])
    if (cfg["scaler"], cfg["poly"], params) != (
        "QuantileTransformer", -1, {"gamma": 0.001, "n_components": 5}
    ):
        raise SystemExit(f"Unexpected selected settings for {DATASET} seed {seed}.")
    print(f"[PREP] {DATASET} seed={seed}", flush=True)
    arrays = runner.prepare(runner.raw_split(DATASET, seed, validation=False),
                            cfg["scaler"], cfg["poly"], seed, validation=False)
    gc.collect()
    n_train, n_test = len(arrays[1]), len(arrays[3])
    required = runner.BUFFERS[MODEL] * 8 * n_train ** 2 / runner.GIB + RESERVE_GIB
    deadline = time.monotonic() + 300
    while True:
        available = runner.windows_available_commit_gib()
        if available >= required:
            break
        print(f"[WAIT] need {required:.2f} GiB including reserve; available {available:.2f} GiB",
              flush=True)
        if time.monotonic() >= deadline:
            return False
        time.sleep(15)
    print(f"[TEST START] {DATASET} seed={seed}, n_train={n_train}, n_test={n_test}, "
          f"available={available:.2f} GiB, threshold={required:.2f} GiB", flush=True)
    try:
        scores = runner.fit_score(MODEL, params, arrays, seed)
    except MemoryError:
        print("[PENDING FIT] Windows could not allocate memory. Free more commit or extend the page file.",
              flush=True)
        return False
    runner.write_json(path, {
        "dataset": DATASET, "seed": seed, "model": MODEL, "scaler": cfg["scaler"],
        "poly": cfg["poly"], "params": cfg["params"], "validation_mcc": cfg["mcc"],
        "n_train": n_train, "n_test": n_test, **scores,
    })
    print(f"[TEST DONE] seed={seed} MCC={scores['mcc']:.4f} ACC={scores['accuracy']:.2f}%", flush=True)
    return True


def main():
    if not (OUT / "recheck_table7_image_configs.py").is_file():
        raise SystemExit("Run from D:\\Research-new\\Spectral-NFST.")
    sys.path[:0] = [str(OUT), str(REPO / "code")]
    import run_table7_spectral_fullgrid as runner
    import recheck_table7_image_configs as recheck
    from functools import partial
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1), patch.object(runner, "run_tests", partial(run_edge, runner)):
        return recheck.main()


if __name__ == "__main__":
    raise SystemExit(main())
