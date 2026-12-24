"""Table 9 S1, all four strategies using the same full SVD on each split.

From the Spectral-NFST project root, run
    python -B -u code/run_table9_svd.py --check
    python -B -u code/run_table9_svd.py
Re-run the second command to resume completed dataset/seed pairs.
The script may also be located outside the project. No prior Table 9
scores are imported. Table 7 scores are read only for comparison.
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT = Path.cwd()
CODE = ROOT / "code"
RES = ROOT / "results"
if not (CODE / "table9_s1/mapped.py").is_file():
    raise SystemExit(r"Start in D:\Research-new\Spectral-NFST with code\table9_s1 installed.")
if not __debug__:
    raise SystemExit("Run without -O so the project checks stay enabled.")
sys.dont_write_bytecode = True
sys.path[:0] = [str(CODE), str(CODE / "table9_s1")]
from run_s1_fair import (configure, read_json, write_json, write_csv,
                         windows_available_commit_gib)

configure(ROOT)
from run_table7_2k_12models import split
from run_table7_s1_equal_tuning import prepare
from cpai.datasets import load_dataset
from cpai.models import SpectralNFST
from table9_s1.run import partitions
import mapped
import numpy as np
import scipy
import sklearn
from scipy.linalg import eigh, svd
from scipy.spatial.distance import cdist
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits, threadpool_info

SEEDS = (42, 43, 44)
METHODS = ("None", "Random", "k-means", "MaxST")
MODEL = "Spectral NFST"
KERNEL = "l05_exponential_kernel"
# Dataset name as loaded by the project, samples per class, grouped q, gamma.
SETTINGS = [
    ("BoT_IoT", 1000, 2, 0.0122),
    ("IoTID20", 2000, 3, 0.0007),
    ("ToN_IoT", 2000, 2, 0.00124),
    ("N_BaIoT", 1000, 2, 0.001),
    ("CIC_IoT2023", 1000, 3, 0.072),
    ("Edge_IIoTset", 1000, 5, 0.0015),
    ("5G_NIDD", 1000, 2, 0.053),
    ("UNSW_NB15", 1000, 2, 0.074),
]
# SHA-256 of the original X_train, y_train, X_test, y_test in C byte order.
# These checks bind the run to the same S1 splits, without using cached scores.
SPLITS = {
    "5G_NIDD_1000_42": "abff4540c4a8b83f737106dcb5a426bd9179aab8df273c0a1f43cc9ad46ee4db",
    "5G_NIDD_1000_43": "04bc9de060df34541047cf45d2eaa4b333a617e99817c0834f2a94f0239fb7db",
    "5G_NIDD_1000_44": "e87e968227635e7a8df67a4febf5ca86c20347ac72ddf7de555db34c910b6110",
    "BoT_IoT_1000_42": "2919efa800c5191c17e4ccf96f50adcc7feec3da51fe89fe73a3f66a8d632713",
    "BoT_IoT_1000_43": "f72883e675566ad86888a8c58447ba65b74898e8eeace557bd1ac7224376fd51",
    "BoT_IoT_1000_44": "44eb6e7a62f7ff6f5ae13e4bab352dea2db6a8eb4556afbf7febe4d226e9a812",
    "CIC_IoT2023_1000_42": "e7d346f87519ae7e3f683ed136f0014c76a1e4d42b356d6ccfaa2138b74aadff",
    "CIC_IoT2023_1000_43": "265fd55ac8c2b340fe6953547e20a7c3a04e4a7a715c0738c8a5b28ecdcf9a05",
    "CIC_IoT2023_1000_44": "c8def5f18c1869e40450aaabf9f12d8821e7a2223f62d63433d947d134b68f0e",
    "Edge_IIoTset_1000_42": "505c3078047b5f251e6097745b3616525363a8d0e3da8285d1d3ebec36459cae",
    "Edge_IIoTset_1000_43": "28731ca35c72c26be5a119528b2eab7f5829ec162590d4568fa09cc2baaea046",
    "Edge_IIoTset_1000_44": "936185d5230ef3161d3cb882dd6fd1f4f9a143501327c3d3a265b08dd49dcfea",
    "IoTID20_2000_42": "799c56b8a37cf8d11a671161962acb2299b866538a9f37c34611599bd8ce6847",
    "IoTID20_2000_43": "c7c2061e354196dd25a6ecca4db40d3ec7d3b1c83a283d4cd0975b20e7a33c89",
    "IoTID20_2000_44": "4d244bf0608c1d0df287b1b92f3e9006ff41570b76570ffdd6fdd8dc9b021934",
    "N_BaIoT_1000_42": "1f59277597f0d4dfa220368ffcdf8d5a8975e9c844d00c03047b636c1bcc271b",
    "N_BaIoT_1000_43": "51b1d7e54dff6515bd690f037c118bdc683b7abf2a86a79d20fbe4186595389d",
    "N_BaIoT_1000_44": "06339a3dfca4b74c1f9a1bcdb3358a39c939d1b05a022db923aa9a94b4ae244d",
    "ToN_IoT_2000_42": "665b5b7f265e445e86650af83f9b67fb28c8647b4fa8624db6a9f293a9f85f85",
    "ToN_IoT_2000_43": "37a7bb69a4bca987fae2fbb96d85bc96bbd2dee4552b6de28c49cb1da0473a3c",
    "ToN_IoT_2000_44": "876115b06deb691e315c2b2aa77c9c1b571edae7526495063914ed7ba0a6c99c",
    "UNSW_NB15_1000_42": "38db22a08b783544e4b51e72450f725987cf30d78ac07ebe7a466428054713a3",
    "UNSW_NB15_1000_43": "1affca4b2cb31c23e21e0258500b48129c82a21e9750416b339e157b405596ec",
    "UNSW_NB15_1000_44": "4d5f595a1478dfae71e975a39928668e5458421213c9928bdcc540168dcb336c"
}

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def jobs():
    summary = read_csv(RES / "S1_Test_Summary.csv")
    result = []
    for name, limit, q, gamma in SETTINGS:
        ds = f"{name}_{limit}"
        meta, = [t for t in summary if t["dataset"] == ds and t["model"] == MODEL]
        scaler = "StandardScaler" if name == "5G_NIDD" else "QuantileTransformer"
        poly = 0 if name == "UNSW_NB15" else -1
        if (int(meta["q"]), float(meta["gamma"]), meta["kernel"], meta["scaler"],
                int(meta["poly"])) != (q, gamma, KERNEL, scaler, poly):
            raise ValueError(f"Current S1 settings differ from this Table 9 design for {ds}.")
        src = ROOT / meta["metrics_source"]
        if name == "UNSW_NB15":
            src = RES / "UNSW_NB15_q2_gamma0074.csv"
        refs = [t for t in read_csv(src) if t["dataset"] in (ds, name)
                and t.get("model", MODEL) == MODEL]
        if sorted(int(t["seed"]) for t in refs) != list(SEEDS):
            raise ValueError(f"Missing or repeated Table 7 seeds for {ds}")
        if not math.isclose(mean(float(t["macro_f1"]) for t in refs),
                            float(meta["macro_f1_mean"]), rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"Inconsistent Table 7 mean for {ds}")
        for r in sorted(refs, key=lambda t: int(t["seed"])):
            p = json.loads(r["params"]) if r.get("params") else r
            if (int(p.get("n_components") or p["parameter"]), float(p["gamma"]),
                    p["kernel"], r["scaler"], int(r["poly"])) != (q, gamma, KERNEL, scaler, poly):
                raise ValueError(f"Table 7 parameters differ for {ds}, seed {r['seed']}")
            seed = int(r["seed"])
            result.append(dict(dataset=ds, seed=seed, q=q, gamma=gamma, kernel=KERNEL,
                               scaler=scaler, poly=poly, n_train=int(r["n_train"]),
                               n_test=int(r["n_eval"]), table7_f1=float(r["macro_f1"]),
                               split_sha256=SPLITS[f"{ds}_{seed}"]))
    return result


def inputs(job):
    ds, seed = job["dataset"], job["seed"]
    name, limit = ds.rsplit("_", 1)
    frame, _ = load_dataset(name, int(limit))
    arrays = prepare(split(frame, seed, False), job["scaler"], job["poly"], seed, False)
    h = hashlib.sha256()
    for a in arrays:
        if not np.isfinite(a).all():
            raise ValueError(f"Non-finite inputs for {ds} seed {seed}")
        h.update(a.tobytes())
    if (h.hexdigest() != job["split_sha256"] or len(arrays[1]) != job["n_train"]
            or len(arrays[3]) != job["n_test"]):
        raise ValueError(f"Prepared S1 data changed for {ds} seed {seed}. Check software and data.")
    return arrays


def disk(shape, order="C"):
    # All large work arrays live on the output drive and close automatically.
    with tempfile.TemporaryFile(dir=SCRATCH) as handle:
        return np.memmap(handle, shape=shape, order=order, dtype=np.float64, mode="w+")


def solve(job, arrays, log):
    X, y, T, z = arrays
    n, q = len(y), job["q"]
    model = SpectralNFST(n_components=q, gamma=job["gamma"], kernel=job["kernel"])
    model._resolve_gamma(X)
    log(f"kernel n={n}, q={q}, gamma={job['gamma']}")
    K = model._spectral_kernel(X)
    # Original balanced random assignments and per-class KMeans (n_init=10).
    groups, parents = partitions(X, y, q, job["seed"], K, np.arange(n))
    classes, groups["None"] = np.unique(y, return_inverse=True)
    K -= K.mean(axis=1, keepdims=True)
    A = disk((n, n), "F")
    for j in range(0, n, 256):
        A[:, j:j+256] = K[:, j:j+256]
    del K
    log("SVD of centered kernel (this may take a long time)")
    U, s = mapped.mapped_svd(A)
    del A
    if not np.isfinite(s).all() or s[0] <= 0:
        raise ArithmeticError("Invalid singular values")
    rank = int(np.count_nonzero(s > n * np.finfo(np.float64).eps * s[0]))
    if rank < len(parents) - 1:
        raise ArithmeticError(f"Insufficient kernel rank {rank}")
    V = U[:, :rank]
    del U
    log(f"rank={rank}")
    K = model._spectral_kernel(X)
    KV = disk((n, rank))
    np.matmul(K, V, out=KV)
    del K
    cross = model._spectral_kernel(X, T)
    predictions = {}
    for method in ("MaxST", "Random", "k-means", "None"):
        ids = groups[method]
        target = classes if method == "None" else parents
        m = len(target)
        size = np.bincount(ids, minlength=m).astype(float)
        if len(size) != m or size.min() <= 0 or not np.array_equal(target[ids], y):
            raise ValueError(f"Invalid subgroups for {method}")
        H = np.zeros((n, m))
        H[np.arange(n), ids] = 1 / np.sqrt(size[ids])
        residual = disk((n, rank))
        np.matmul(H, H.T @ KV, out=residual)
        np.subtract(KV, residual, out=residual)
        sw = disk((rank, rank), "F")
        np.matmul(residual.T, residual, out=sw)
        del residual
        log(f"eigh {method}")
        values, alpha = eigh(sw, overwrite_a=True, check_finite=False,
                             subset_by_index=(0, m-2))
        del sw
        centers = (H / np.sqrt(size)).T @ (KV @ alpha)
        test = cross.T @ (V @ alpha)
        distances = cdist(test, centers)
        if not np.isfinite(values).all() or not np.isfinite(distances).all():
            raise ArithmeticError(f"Non-finite projection for {method}")
        pred = target[distances.argmin(axis=1)]
        predictions[method] = pred
        log(f"{method}: macro-F1={macro(z, pred):.8f}%")
    return rank, predictions


def macro(truth, pred):
    return 100.0 * float(f1_score(truth, pred, average="macro", zero_division=0))

def self_test():
    rng = np.random.default_rng(857)
    A = disk((125, 125), "F")
    A[:] = rng.normal(size=A.shape)
    u0, s0, _ = svd(A, full_matrices=False)
    u, s = mapped.mapped_svd(A)
    if not np.array_equal(s, s0) or not np.array_equal(u, u0):
        raise ArithmeticError("The disk SVD differs from scipy.linalg.svd on the test matrix.")
    # Compare all strategies against the project's in-memory classifier on toy data.
    X, y = rng.normal(size=(90, 5)), np.repeat(np.arange(3), 30)
    T, z = rng.normal(size=(36, 5)), np.repeat(np.arange(3), 12)
    cfg = dict(q=3, seed=42, gamma=0.02, kernel=KERNEL)
    _, pred = solve(cfg, (X, y, T, z), lambda msg: None)
    params = dict(kernel=KERNEL, gamma=cfg["gamma"])
    direct = SpectralNFST(n_components=3, **params).fit(X, y)
    groups, parents = partitions(X, y, 3, 42, direct._spectral_kernel(X), np.arange(len(y)))
    for method in METHODS:
        if method == "MaxST":
            expected = direct.predict(T)
        else:
            labels = y if method == "None" else groups[method]
            expected = SpectralNFST(n_components=1, **params).fit(X, labels).predict(T)
            if method != "None":
                expected = parents[expected]
        if not np.array_equal(pred[method], expected):
            raise ArithmeticError(f"Reference predictions differ for {method}")
    print("Self-test OK: disk SVD and all four strategies on synthetic data.")


def protocol(plan):
    files = [Path(__file__), CODE/"table9_s1/run.py", CODE/"table9_s1/mapped.py",
             CODE/"cpai/models.py", CODE/"cpai/datasets.py", CODE/"cpai/preprocessing.py",
             CODE/"cpai/gaussian_elim.py", CODE/"run_table7_2k_12models.py",
             CODE/"run_table7_s1_equal_tuning.py"]
    return dict(solver="SVD-dgesdd+eigh", jobs=plan, threads=1,
                versions=[sys.version.split()[0], np.__version__, scipy.__version__, sklearn.__version__],
                sources={p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                         for p in files})


def export(out, done):
    rows = []
    for record in done:
        cfg = record["config"]
        scores = record["scores"]
        diff = scores["MaxST"] - cfg["table7_f1"]
        rows.append(dict(**cfg, solver="SVD+eigh", rank=record["rank"],
                         **{m+"_F1_pct": scores[m] for m in METHODS},
                         MaxST_minus_Table7_pp=diff, seconds=record["seconds"]))
    write_csv(out/"Table9_SVD_by_seed.csv", rows)
    if len(done) != 24:
        return
    summary = []
    for name, limit, q, gamma in SETTINGS:
        ds = f"{name}_{limit}"
        block = [r for r in rows if r["dataset"] == ds]
        if sorted(r["seed"] for r in block) != list(SEEDS):
            raise ValueError(f"Need 3 unique seeds for {ds}")
        avg = {m: mean(r[m+"_F1_pct"] for r in block) for m in METHODS}
        summary.append(dict(dataset=name.replace("_", "-"), q=q, gamma=gamma, **avg,
                            MaxST_minus_Table7_pp=mean(r["MaxST_minus_Table7_pp"] for r in block)))
    write_csv(out/"Table9_SVD_means.csv", summary)
    def line(label, vals):
        return label+" & "+" & ".join(vals)+r" \\"
    tex = [
        r"\begin{table*}[!htbp]", r"\centering",
        r"\caption{Effect of the sub-grouping strategy on Spectral NFST in S1. "
        r"Test macro-F1 (\%) is averaged over seeds 42, 43 and 44. "
        r"All strategies use the same kernel, preprocessing and SVD-based projection procedure "
        r"within each dataset. The listed $q$ applies to Random, $k$-means and MaxST.}",
        r"\label{tab:ablation_grouping}", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l*{8}{r}@{}}",
        r"\toprule", line("Sub-grouping", [r["dataset"] for r in summary]),
        r"\midrule", line("$q$", [str(r["q"]) for r in summary]), r"\midrule"]
    labels = [r"None ($q=1$)", "Random", r"$k$-means", r"\textbf{MaxST (ours)}"]
    for method, label in zip(METHODS, labels):
        tex.append(line(label, [f"{r[method]:.2f}" for r in summary]))
        print(tex[-1])
    tex += [r"\bottomrule", r"\end{tabular*}", r"\end{table*}"]
    temp = out/"Table9_SVD.tex.tmp"
    temp.write_text("\n".join(tex)+"\n", encoding="utf-8")
    temp.replace(out/"Table9_SVD.tex")
    changes = [r for r in rows if abs(r["MaxST_minus_Table7_pp"]) >= 1e-9]
    print(f"MaxST differs from Table 7 in {len(changes)}/24 runs.")
    for r in changes:
        print("CHECK", r["dataset"], r["seed"], "delta", r["MaxST_minus_Table7_pp"], "pp")
    print("All reported scores are from SVD. Output:", out)


def run_all(plan, out):
    manifest = protocol(plan)
    path = out/"protocol.json"
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError("The protocol changed. Use --out with a new directory.")
    else:
        if any(p.name != "run.lock" for p in out.iterdir()):
            raise ValueError("Use a new output folder for this experiment.")
        write_json(path, manifest)
    done = []
    for i, job in enumerate(plan, 1):
        ds, seed = job["dataset"], job["seed"]
        filename = out/"runs"/f"{ds}_{seed}.json"
        print(f"\n[{i:02d}/24] {ds} seed={seed}", flush=True)
        record = read_json(filename)
        if record is None:
            if shutil.disk_usage(out).free < 25_000_000_000:
                raise RuntimeError("Keep at least 25 GB free on the output drive, then resume.")
            start = perf_counter()
            def log(msg):
                print(f"  {perf_counter()-start:8.1f}s  {msg}", flush=True)
            arrays = inputs(job)
            if os.name == "nt" and windows_available_commit_gib()*2**30 < job["n_train"]**2*8 + 680e6:
                raise RuntimeError("Insufficient Windows commit. Close other applications and resume.")
            rank, predictions = solve(job, arrays, log)
            truth = arrays[3]
            record = dict(config=job, solver=manifest["solver"], rank=rank,
                          scores={m: macro(truth, predictions[m]) for m in METHODS},
                          predictions={m: predictions[m].tolist() for m in METHODS},
                          seconds=perf_counter()-start)
            write_json(filename, record)
            del arrays, predictions
        else:
            print("  Checking saved SVD checkpoint")
            truth = inputs(job)[3]
        if (record["config"] != job or record["solver"] != manifest["solver"]
                or set(record["scores"]) != set(METHODS) or record["rank"] <= 0):
            raise ValueError(f"Invalid checkpoint: {filename}")
        for m in METHODS:
            v = record["scores"][m]
            if not 0 <= v <= 100 or abs(v-macro(truth, record["predictions"][m])) > 1e-10:
                raise ValueError(f"Invalid {m} result in {filename}")
        delta = record["scores"]["MaxST"] - job["table7_f1"]
        if abs(delta) >= 1e-9:
            print(f"  CHECK: MaxST vs Table 7 = {delta:+.9f} pp. Keeping SVD result.")
        done.append(record)
        export(out, done)
        gc.collect()


def main():
    global SCRATCH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check SVD and S1 inputs only.")
    parser.add_argument("--out", type=Path, default=RES/"table9_s1_svd")
    args = parser.parse_args()
    plan = jobs()
    print("Table 9 | 8 datasets x 3 seeds x 4 strategies | 24 full SVDs")
    print("NumPy", np.__version__, "SciPy", scipy.__version__, "sklearn", sklearn.__version__)
    if not any(t["prefix"] == "libscipy_openblas" for t in threadpool_info()):
        raise RuntimeError("Use the project's SciPy 1.15.3 with OpenBLAS for mapped.py.")
    # Only redirect this process's temporary files. No project source is modified.
    mapped.disk = disk
    with threadpool_limits(limits=1):
        with tempfile.TemporaryDirectory() as tmp:
            SCRATCH = Path(tmp)
            self_test()
        if args.check:
            for i, job in enumerate(plan, 1):
                inputs(job)
                print(f"[{i:02d}/24] verified {job['dataset']} seed={job['seed']}", flush=True)
            print("All 24 S1 splits match. No experiment was started.")
            return
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=True)
        SCRATCH = out
        print("Output:", out)
        with (out/"run.lock").open("a+b") as lock:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise RuntimeError("This output directory is already in use.") from exc
            run_all(plan, out)


if __name__ == "__main__":
    main()
