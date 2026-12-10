"""Table 7 S1 extension: the two 2k datasets, using the current repository implementations."""
import argparse
import hashlib
import json
import math
import os
import sys
from itertools import product
from pathlib import Path

ROOT = Path.cwd()
CODE = ROOT / "code"
if not (CODE / "run_table7_spectral_fullgrid.py").is_file():
    raise SystemExit("Run from the Spectral-NFST repository root.")
sys.path.insert(0, str(CODE))
for variable in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import run_table7_spectral_fullgrid as fixed
import run_nnfst_s1_fair as nn
from cpai.datasets import _DATASET_FILES
from run_s1_fair import check_protocol, fit_and_score, protocol_stamp, read_json, write_csv, write_json
import shutil
import tempfile
from time import perf_counter
import numpy as np
from scipy.linalg import eigh, svd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import KernelCenterer
from cpai.kernels import compute_kernel
from threadpoolctl import threadpool_limits

s1 = fixed.s1
LIMIT = 2000
SPECTRAL_Q = {"IoTID20": 5, "ToN_IoT": 2}
MODELS = (*fixed.MODELS, "Spectral NFST", "nNFST")
OUT = ROOT / "results" / "table7_s1_2k_12models"
SEEDS = (42, 43, 44)


def candidates(model, dataset):
    if model == "Spectral NFST":
        yield "QuantileTransformer", -1, {"kernel": s1.KERNEL, "gamma": 0.001,
                                         "n_components": SPECTRAL_Q[dataset]}
    elif model == "nNFST":
        for scaler, poly, gamma, r in product(nn.SCALERS, nn.FEATURES, nn.GAMMAS, nn.R_VALUES):
            yield scaler, poly, {"kernel": nn.KERNEL, "gamma": gamma, "r": r,
                                 "relative_tol": nn.RELATIVE_TOL, "max_eigensize": 0}
    else:
        _, params = fixed.make_model(model)
        yield fixed.SCALER, fixed.POLY, params


def split(df, seed, validation):
    X = df.iloc[:, :-1].to_numpy(dtype=s1.np.float64)
    y = df["Label"].to_numpy()
    train, other = s1.train_test_split(s1.np.arange(len(y)), test_size=.2,
                                      stratify=y, random_state=seed)
    if validation:
        train, other = s1.train_test_split(train, test_size=.2, stratify=y[train],
                                          random_state=seed + 101_101)
    return X[train], y[train], X[other], y[other]


def run_model(model, params, arrays):
    if model == "Spectral NFST":
        estimator = s1.SpectralNFST(**params)
    elif model == "nNFST":
        estimator = s1.NNFSTPaper(**params)
    else:
        estimator, _ = fixed.make_model(model)
        if model == "LGBM":
            estimator.set_params(n_jobs=1)
    scores, fit_time, pred_time = fit_and_score(estimator, arrays)
    if not all(math.isfinite(scores[m]) for m in s1.METRICS):
        raise ValueError("Non-finite score")
    return dict(**scores, fit_seconds=fit_time, predict_seconds=pred_time)


def blocks(n, width=192):
    for i in range(0, n, width):
        yield slice(i, min(i + width, n))


def matrix(folder, name, shape, dtype=np.float64):
    return np.memmap(folder / name, mode="w+", dtype=dtype, shape=shape)


def status(msg):
    print(msg, flush=True)


def knfst_fit(model, X, y, folder):
    # Preserve the repo's general eigensolver, transpose (including for complex
    # eigenvectors), absolute SVD tolerance, and smallest-eigenvector fallback.
    n = len(y)
    status("  [1/3] KNFST kernel and eigensystem")
    K = matrix(folder, "gram", (n, n))
    K[:] = compute_kernel(X, kernel=model.kernel)
    centered = matrix(folder, "centered", (n, n))
    centered[:] = K
    centerer = KernelCenterer().fit(centered)
    centerer.transform(centered, copy=False)
    vals, vecs = np.linalg.eig(centered)
    del centered
    (folder / "centered").unlink()
    keep = np.flatnonzero(vals > 1e-12)
    r = len(keep)
    if not r:
        raise ValueError("Empty KNFST kernel basis")
    # Build B = (I-M) @ basis with the same centering weights.
    basis = matrix(folder, "basis", (n, r), vecs.dtype)
    for s in blocks(r):
        basis[:, s] = vecs[:, keep[s]] * (1 / np.sqrt(vals[keep[s]]))
    del vecs, vals
    B = matrix(folder, "B", (n, r), basis.dtype)
    for s in blocks(n):
        C = np.full((s.stop - s.start, n), -1.0 / n, dtype=basis.dtype)
        ix = np.arange(s.stop - s.start)
        C[ix, ix+s.start] = 1.0 - 1.0/n
        B[s] = C @ basis
    del basis, C
    (folder / "basis").unlink()
    status("  [2/3] KNFST within-class scatter and null space")
    left = matrix(folder, "left", (r, n), B.dtype)
    for s in blocks(n):
        left[:, s] = B.T @ np.ascontiguousarray(K[:, s], dtype=B.dtype)
    H = matrix(folder, "H", (r, n), B.dtype)
    classes, inv, counts = np.unique(y, return_inverse=True, return_counts=True)
    for s in blocks(n):
        R = np.zeros((n, s.stop - s.start), dtype=B.dtype)
        for j, label in enumerate(inv[s]):
            R[inv == label, j] = -1.0 / counts[label]
            R[j+s.start, j] += 1.0
        H[:, s] = left @ R
    del left, R
    (folder / "left").unlink()
    S = matrix(folder, "scatter", (r, r), H.dtype)
    for s in blocks(r):
        S[s] = H[s] @ H.T
    del H
    (folder / "H").unlink()
    u, sig, vh = svd(S, full_matrices=False, lapack_driver="gesvd", check_finite=False)
    del u
    null = vh[sig <= 1e-12].T
    del vh
    if null.shape[1] == 0:
        _, null = eigh(S, lower=True, subset_by_index=(0, 0), check_finite=False)
    status("  [3/3] KNFST class centers")
    P = B @ null
    totals = np.zeros((len(classes), P.shape[1]), dtype=P.dtype)
    for s in blocks(n):
        np.add.at(totals, inv[s], K[:, s].T @ P)
    model.X_train, model.proj, model.centroids = X, P, (totals / counts[:, None]).real


def symmetrize(A):
    # Read both blocks before overwriting either side.
    for i in range(0, len(A), 192):
        a = slice(i, i + 192)
        for j in range(i, len(A), 192):
            b = slice(j, j + 192)
            v = (A[a, b] + A[b, a].T) * 0.5
            A[a, b] = v
            if i != j:
                A[b, a] = v.T


def nnfst_fit(model, X, y, folder):
    n = len(X)
    ids, parents = model._build_component_labels(X, y)
    q = len(parents)
    counts = np.bincount(ids, minlength=q)
    group = csr_matrix((1 / np.sqrt(counts[ids]), (np.arange(n), ids)), shape=(n, q))
    status("  [1/3] nNFST kernel")
    K = matrix(folder, "gram", (n, n))
    for s in blocks(n):
        K[s] = model._kernel(X[s], X)
    km = K.mean(axis=0)
    grand = float(km.mean())
    for s in blocks(n):
        K[s] = K[s] - km[None, :] - km[s, None] + grand
    symmetrize(K)
    status("  [2/3] nNFST eigensystem")
    w, U = np.linalg.eigh(K)
    del K
    (folder / "gram").unlink()
    keep = np.flatnonzero(w > max(1e-12, model.relative_tol * max(float(w[-1]), 0)))
    if not len(keep):
        raise ValueError("Empty centered kernel basis")
    r = len(keep)
    root = np.sqrt(w[keep])
    basis = matrix(folder, "basis", (n, r))
    Z = matrix(folder, "Z", (n, r))
    E = matrix(folder, "E", (n, r))
    for s in blocks(r):
        vectors = U[:, keep[s]]
        basis[:, s] = vectors / root[s]
        z = vectors * root[s]
        Z[:, s] = z
        E[:, s] = z - group @ (group.T @ z)
    del U, vectors, z
    C = matrix(folder, "scatter", (r, r))
    for s in blocks(r):
        C[s] = E[:, s].T @ E
    del E
    (folder / "E").unlink()
    status("  [3/3] nNFST null directions and base points")
    symmetrize(C)
    ew, V = np.linalg.eigh(C)
    del C
    null = V[:, ew <= max(1e-12, model.relative_tol * max(float(ew[-1]), 0))]
    del V
    if not null.shape[1]:
        raise ValueError("No null directions found")
    variation = np.empty(null.shape[1])
    for s in blocks(len(variation)):
        variation[s] = np.sum((Z @ null[:, s]) ** 2, axis=0)
    good = variation > max(1e-12, model.relative_tol * float(variation.max()))
    null = null[:, good]
    if not null.shape[1]:
        raise ValueError("No valid projection directions")
    if null.shape[1] > q - 1:
        null = null[:, np.argsort(variation[good])[::-1][:q-1]]
    model.X_fit_ = X
    model.kernel_column_mean_, model.kernel_grand_mean_ = km, grand
    model.coefficients_ = basis @ null
    model.n_projection_dims_ = null.shape[1]
    model.component_class_ = parents
    model.base_points_ = np.asarray(group.T @ (Z @ null)) / np.sqrt(counts)[:, None]


def lowmem_score(name, params, arrays):
    X, y, T, truth = arrays
    model = s1.NNFSTPaper(**params) if name == "nNFST" else fixed.make_model(name)[0]
    t0 = perf_counter()
    scratch = OUT / "lowmem_tmp"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="fit_") as work:
        # Release the traceback's references to mapped files before Windows cleanup.
        failure = None
        try:
            (nnfst_fit if name == "nNFST" else knfst_fit)(model, X, y, Path(work))
        except (MemoryError, ValueError, np.linalg.LinAlgError, OSError) as exc:
            failure = type(exc), str(exc)
        if failure:
            kind, msg = failure
            raise kind(msg)
    t1 = perf_counter()
    pred = np.concatenate([model.predict(T[s]) for s in blocks(len(T), 128)])
    t2 = perf_counter()
    return dict(mcc=float(s1.matthews_corrcoef(truth, pred)),
                macro_f1=100 * float(s1.f1_score(truth, pred, average="macro", zero_division=0)),
                accuracy=100 * float(s1.accuracy_score(truth, pred)),
                fit_seconds=t1-t0, predict_seconds=t2-t1)


def fold(df, dataset, seed, phase, selected, paging):
    validation = phase == "validation"
    tag = f"{dataset}_{LIMIT}"
    raw = split(df, seed, validation)
    jobs = {}
    for model in MODELS:
        key = tag, seed, model
        configs = candidates(model, dataset) if validation else []
        if not validation and key in selected:
            row = selected[key]
            configs = [(row["scaler"], row["poly"], json.loads(row["params"]))]
        for index, (scaler, poly, params) in enumerate(configs):
            path = OUT / phase / tag / str(seed)
            path = path / model / f"{index}.json" if validation else path / f"{model}.json"
            if not path.is_file():
                jobs.setdefault((scaler, poly), []).append((model, params, path))

    for (scaler, poly), tasks in jobs.items():
        arrays = s1.prepare(raw, scaler, poly, seed, validation)
        for model, params, path in tasks:
            n = len(arrays[1])
            disk_fit = not validation and dataset == "ToN_IoT" and model in ("KNFST", "nNFST")
            buffers = s1.BUFFERS.get(model, 0)
            if disk_fit:
                buffers = 8 if model == "KNFST" else 6
                disk = 2 + (10 if model == "KNFST" else 5) * 8 * n**2 / s1.GIB
                if shutil.disk_usage(OUT).free / s1.GIB < disk:
                    print(f"[PENDING DISK] {model} needs about {disk:.1f} GiB free")
                    continue
            if buffers:
                available = (s1.windows_available_commit_gib() if paging
                             else s1.psutil.virtual_memory().available / s1.GIB)
                need = buffers * 8 * n ** 2 / s1.GIB + (2 if paging else .5)
                if available < need:
                    print(f"[PENDING RAM] {phase} {tag} {seed} {model}: {need:.1f} GiB "
                          f"estimated, {available:.1f} available", flush=True)
                    continue
            row = dict(dataset=tag, seed=seed, model=model, scaler=scaler, poly=poly,
                       params=json.dumps(params, sort_keys=True), n_train=n, n_eval=len(arrays[3]))
            if not validation:
                print(f"[TEST START] {tag} {seed} {model}", flush=True)
            try:
                if disk_fit:
                    val_arrays = s1.prepare(split(df, seed, True), scaler, poly, seed, True)
                    check = lowmem_score(model, params, val_arrays)
                    del val_arrays
                    ref = selected[tag, seed, model]
                    if any(not math.isclose(check[m], ref[m], abs_tol=1e-8, rel_tol=0)
                           for m in s1.METRICS):
                        raise ValueError(f"Low-memory validation mismatch: {check}")
                    print("[CHECK OK] Full-data test starting", flush=True)
                    row.update(lowmem_score(model, params, arrays))
                    write_json(OUT / "lowmem_info" / tag / str(seed) / f"{model}.json",
                               dict(method="disk_backed_v1", params=params, n_train=n,
                                    source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
                else:
                    row.update(run_model(model, params, arrays))
            except MemoryError as exc:
                print(f"[PENDING MEMORY] {tag} {seed} {model}: {exc}", flush=True)
                continue
            except (ValueError, s1.np.linalg.LinAlgError) as exc:
                print(f"[FAILED] {phase} {tag} {seed} {model} {params}: {exc}", flush=True)
                if not validation:
                    continue
                row.update(mcc=None, macro_f1=None, accuracy=None, fit_seconds=None,
                           predict_seconds=None, error=str(exc))
            if validation:
                row.setdefault("error", "")
            else:
                row["validation_mcc"] = selected[tag, seed, model]["mcc"]
            write_json(path, row)
        del arrays
        print(f"[SAVED] {phase} {tag} {seed} {scaler} poly={poly}", flush=True)


def selections():
    rows = []
    chosen = {}
    for ds, seed, model in product(SPECTRAL_Q, SEEDS, MODELS):
        dataset = f"{ds}_{LIMIT}"
        folder = OUT / "validation" / dataset / str(seed) / model
        group = [read_json(p) for p in sorted(folder.glob("*.json"))]
        rows.extend(group)
        valid = [r for r in group if r["mcc"] is not None]
        if valid and len(group) == len(list(candidates(model, ds))):
            def rank(r):
                p = json.loads(r["params"])
                return (-r["mcc"], nn.SCALERS.index(r["scaler"]), r["poly"],
                        p.get("r", 0), p.get("gamma") or 0)
            chosen[dataset, seed, model] = min(valid, key=rank)
    write_csv(OUT / "validation_runs.csv", rows)
    write_csv(OUT / "selected_on_validation.csv", list(chosen.values()))
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--allow-paging", action="store_true")
    args = parser.parse_args()
    tables = {}
    stamp = protocol_stamp(ROOT)
    stamp["datasets"] = {}
    for ds in SPECTRAL_Q:
        file = ROOT / "data" / _DATASET_FILES[ds, LIMIT]
        tables[ds], actual = s1.load_dataset(ds, limit=LIMIT)
        assert actual == LIMIT
        stamp["datasets"][file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        print(f"{file.name}: {len(tables[ds])} rows | "
              f"{tables[ds]['Label'].nunique()} classes | Spectral Q={SPECTRAL_Q[ds]}")
    for name in ("run_s1_fair.py", "run_nnfst_s1_fair.py", "run_table7_s1_equal_tuning.py",
                 "run_table7_spectral_fullgrid.py", "nnfst_paper.py", "cpai/baselines.py"):
        stamp["repo_code"][name] = hashlib.sha256((CODE / name).read_bytes()).hexdigest()
    stamp["runner_2k"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    expected = len(tables) * len(SEEDS) * len(MODELS)
    print(f"{expected} test fits | {len(MODELS)} models | output: {OUT}", flush=True)
    for ds, model in product(tables, MODELS):
        list(candidates(model, ds))
    if OUT.exists() and any(OUT.iterdir()) and not (OUT / "protocol.json").is_file():
        parser.error("Output already contains files without a protocol.json")
    # Only migrate from the reviewed original runner, with identical data and dependencies.
    legacy_hash = "f8bda85eb73de1a2c6802d05753d49ab543af8215d95ac2e3fc2ac666c78a53e"
    previous = read_json(OUT / "protocol.json")
    if previous == {**stamp, "runner_2k": legacy_hash}:
        print("Compatible original checkpoints found.", flush=True)
        if not args.plan and not (OUT / "protocol_before_lowmem.json").exists():
            write_json(OUT / "protocol_before_lowmem.json", previous)
    else:
        check_protocol(OUT, stamp, parser, dry_run=True)
    if not args.plan:
        write_json(OUT / "protocol.json", stamp)
    saved = sum((OUT / "test" / f"{ds}_{LIMIT}" / str(seed) / f"{name}.json").is_file()
                for ds, seed, name in product(tables, SEEDS, MODELS))
    print(f"Completed tests: {saved}/{expected} | pending: {expected-saved}", flush=True)
    if args.plan:
        return 0
    paging = args.allow_paging and os.name == "nt"
    with threadpool_limits(limits=1):
        for ds, seed in product(tables, SEEDS):
            fold(tables[ds], ds, seed, "validation", {}, paging)
        chosen = selections()
        print(f"Selected: {len(chosen)}/{expected}", flush=True)
        try:
            for ds, seed in product(tables, SEEDS):
                fold(tables[ds], ds, seed, "test", chosen, paging)
        finally:
            complete = s1.save_tests(OUT)
    print(f"Complete dataset/model pairs: {complete}/{len(tables) * len(MODELS)}", flush=True)
    return 0 if complete == len(tables) * len(MODELS) else 2


if __name__ == "__main__":
    raise SystemExit(main())

