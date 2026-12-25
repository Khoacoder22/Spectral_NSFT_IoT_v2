"""Recompute Table 9 SVD for N-BaIoT q=5 only. Start at the Spectral-NFST root."""
import argparse
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
root = Path.cwd()
if not (root / "code/run_table9_svd.py").is_file():
    raise SystemExit(r"Start in D:\Research-new\Spectral-NFST")
sys.path.insert(0, str(root / "code"))
import run_table9_svd as t

OLD = t.RES / "table9_s1_svd"
OUT = t.RES / "table9_s1_svd_nbaiot_q5"
DS = "N_BaIoT_1000"


def reference(seed):
    # Only a comparison for the test log. The classifier never receives this score.
    path = t.RES / "spectral_nfst_result" / f"{DS}_QuantileTransformer_Q5_seed{seed}.csv"
    rows = [r for r in t.read_csv(path)
            if (r["Dataset"], r["Kernel"], r["Scaler"], int(r["Seed"]), int(r["Q"]),
                int(r["Feature"]), r["Gamma"]) ==
               (DS, t.KERNEL, "QuantileTransformer", seed, 5, -1, "0.001")]
    if len(rows) != 1 or float(rows[0]["Gamma used"]) != 0.001:
        raise ValueError(f"Expected one matching q=5 reference in {path}")
    value = float(rows[0]["F1 Macro"])
    if not 0 <= value <= 100:
        raise ValueError(f"Invalid F1 in {path}")
    return value


def make_plan():
    old = t.read_json(OLD / "protocol.json")
    if not old or old != t.protocol(old["jobs"]):
        raise ValueError("The old SVD protocol, sources or package versions differ.")
    plan = []
    saved = {}
    for j in old["jobs"]:
        ds, seed = j["dataset"], j["seed"]
        if j["split_sha256"] != t.SPLITS[f"{ds}_{seed}"]:
            raise ValueError(f"Unexpected split for {ds}, seed {seed}")
        if ds == DS:
            if (j["kernel"], j["gamma"], j["scaler"], j["poly"], j["n_train"], j["n_test"]) != (
                    t.KERNEL, 0.001, "QuantileTransformer", -1, 6880, 1800):
                raise ValueError("Unexpected N-BaIoT S1 settings.")
            j = dict(j, q=5, table7_f1=reference(seed))
        else:
            name = f"{ds}_{seed}.json"
            rec = t.read_json(OLD / "runs" / name)
            if not rec or rec["config"] != j or rec["solver"] != old["solver"]:
                raise ValueError(f"Missing or mismatched saved result: {name}")
            saved[name] = rec
        plan.append(j)
    t.SETTINGS = [(n, size, 5 if n == "N_BaIoT" else q, g) for n, size, q, g in t.SETTINGS]
    expected = sorted((f"{n}_{size}", seed, q, g)
                      for n, size, q, g in t.SETTINGS for seed in t.SEEDS)
    if len(saved) != 21 or sorted((j["dataset"], j["seed"], j["q"], j["gamma"])
                                   for j in plan) != expected:
        raise ValueError("Expected 21 cached jobs and 3 N-BaIoT jobs.")
    return plan, saved


def run(plan, saved):
    OUT.mkdir(parents=True, exist_ok=True)
    if OUT.resolve() == OLD.resolve():
        raise ValueError("The output must be separate from the original.")
    with (OUT / "run.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        manifest = t.protocol(plan)
        path = OUT / "protocol.json"
        if path.exists():
            if t.read_json(path) != manifest:
                raise ValueError("Output protocol changed. No results overwritten.")
        else:
            if any(p.name != "run.lock" for p in OUT.iterdir()):
                raise ValueError("Output folder is not empty and has no protocol.")
            t.write_json(path, manifest)
        for name, record in saved.items():
            dest = OUT / "runs" / name
            if dest.exists():
                if t.read_json(dest) != record:
                    raise ValueError(f"Different saved result: {dest}")
            else:
                t.write_json(dest, record)
        t.SCRATCH = OUT
        # run_all verifies all cached predictions against the original S1 test labels.
        # Never fit another dataset if a cached record is missing or invalid.
        solve_original = t.solve
        def only_nbaiot(job, arrays, log):
            if job["dataset"] != DS or job["q"] != 5:
                raise ValueError("Only N-BaIoT q=5 may be fitted here.")
            return solve_original(job, arrays, log)
        t.solve = only_nbaiot
        try:
            t.run_all(plan, OUT)
        finally:
            t.solve = solve_original
        row, = [r for r in t.read_csv(OUT / "Table9_SVD_means.csv") if r["dataset"] == "N-BaIoT"]
        print("N-BaIoT q=5 | " + " | ".join(f"{m}={float(row[m]):.2f}" for m in t.METHODS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check inputs and saved results only.")
    args = parser.parse_args()
    plan, saved = make_plan()
    print("Table 9 SVD | N-BaIoT q=5 gamma=0.001 | 3 seeds | 21 other checkpoints reused")
    print("Output:", OUT)
    if not any(x["prefix"] == "libscipy_openblas" for x in t.threadpool_info()):
        raise RuntimeError("Use the project's SciPy with OpenBLAS.")
    t.mapped.disk = t.disk
    with t.threadpool_limits(limits=1):
        with tempfile.TemporaryDirectory() as tmp:
            t.SCRATCH = Path(tmp)
            t.self_test()
        if args.check:
            for j in plan:
                ds, seed = j["dataset"], j["seed"]
                y = t.inputs(j)[3]
                if ds == DS:
                    print(f"{ds} seed={seed} q=5 train={j['n_train']} test={len(y)} ref={j['table7_f1']:.8f}")
                else:
                    rec = saved[f"{ds}_{seed}.json"]
                    for m in t.METHODS:
                        if not math.isclose(t.macro(y, rec["predictions"][m]), rec["scores"][m],
                                            abs_tol=1e-10, rel_tol=0):
                            raise ValueError(f"Invalid {ds}, {seed}, {m}")
            print("OK: 24 splits and 21 saved checkpoints verified. No dataset was fitted.")
            print(f"Free space: {shutil.disk_usage(t.RES).free / 1e9:.1f} GB (25 GB needed).")
            return
        run(plan, saved)


if __name__ == "__main__":
    main()
