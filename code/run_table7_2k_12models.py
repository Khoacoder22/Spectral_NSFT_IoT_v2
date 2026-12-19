"""Table 7 S1. Run both 2k datasets or tune only Spectral NFST on IoTID20-2k."""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

# Set thread limits before importing NumPy, SciPy or the estimators.
THREAD_VARS = (
    "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
)
for variable in THREAD_VARS:
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
if not (CODE / "run_table7_spectral_fullgrid.py").is_file():
    raise SystemExit("Paste this code into code/run_table7_2k_12models.py.")
sys.path.insert(0, str(CODE))

import numpy as np
from scipy.linalg import eigh, svd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import KernelCenterer
from threadpoolctl import threadpool_limits

import run_nnfst_s1_fair as nn
import run_table7_spectral_fullgrid as fixed
from cpai.datasets import _DATASET_FILES
from cpai.kernels import compute_kernel
from run_s1_fair import (
    check_protocol, fit_and_score, protocol_stamp, read_json, write_csv, write_json,
)

s1 = fixed.s1
LIMIT = 2000
SEEDS = (42, 43, 44)
SPECTRAL = "Spectral NFST"
SPECTRAL_Q = {"IoTID20": 5, "ToN_IoT": 2}
MODELS = (*fixed.MODELS, SPECTRAL, "nNFST")
GAMMAS = (0.001, 0.003, 0.01, 0.1)
Q_VALUES = (2, 3, 4, 5)
METRICS = (*s1.METRICS, "fit_seconds", "predict_seconds")

# Existing timing scripts import OUT to read the original Table 7 records.
OUT = ROOT / "results" / "table7_s1_2k_12models"
FULL_OUT = OUT.with_name("table7_s1_2k_12models_v2")
TUNE_OUT = OUT.with_name("table7_iotid20_2k_spectral_90")


def status(message):
    print(message, flush=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# 1. Search space and splits

def spectral_grid():
    """72 full-grid settings plus 18 extra settings at gamma=0.003."""
    for i, (scaler, poly) in enumerate(product(nn.SCALERS, nn.FEATURES)):
        for gamma, q in product(GAMMAS, Q_VALUES):
            # Rotate the omitted Q for the extra gamma only: 15 settings per pair.
            if gamma == 0.003 and q == Q_VALUES[i % len(Q_VALUES)]:
                continue
            yield scaler, poly, dict(kernel=s1.KERNEL, gamma=gamma, n_components=q)


def candidates(model, dataset, tune=False):
    if model == SPECTRAL:
        if tune:
            if dataset != "IoTID20":
                raise ValueError("The 90-setting search is for IoTID20-2k only.")
            yield from spectral_grid()
        else:
            params = dict(kernel=s1.KERNEL, gamma=0.001, n_components=SPECTRAL_Q[dataset])
            yield "QuantileTransformer", -1, params
    elif model == "nNFST":
        for scaler, poly, gamma, r in product(nn.SCALERS, nn.FEATURES, nn.GAMMAS, nn.R_VALUES):
            yield scaler, poly, dict(
                kernel=nn.KERNEL, gamma=gamma, r=r, relative_tol=nn.RELATIVE_TOL, max_eigensize=0,
            )
    else:
        _, params = fixed.make_model(model)
        yield fixed.SCALER, fixed.POLY, params


def split(df, seed, validation):
    X = df.iloc[:, :-1].to_numpy(dtype=np.float64)
    y = df["Label"].to_numpy()
    train, other = s1.train_test_split(
        np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed,
    )
    if validation:
        train, other = s1.train_test_split(
            train, test_size=0.2, stratify=y[train], random_state=seed + 101_101,
        )
    return X[train], y[train], X[other], y[other]


def run_model(model, params, arrays):
    if model == SPECTRAL:
        estimator = s1.SpectralNFST(**params)
    elif model == "nNFST":
        estimator = s1.NNFSTPaper(**params)
    else:
        estimator, _ = fixed.make_model(model)
        if model == "LGBM":
            estimator.set_params(n_jobs=1)

    scores, fit_time, pred_time = fit_and_score(estimator, arrays)
    if not all(math.isfinite(scores[k]) for k in s1.METRICS):
        raise ValueError("Non-finite classification score")
    return dict(**scores, fit_seconds=fit_time, predict_seconds=pred_time)


# 2. Disk-backed fitting for KNFST and nNFST on ToN-IoT-2k

def blocks(n, width=192):
    for i in range(0, n, width):
        yield slice(i, min(i + width, n))


def matrix(folder, name, shape, dtype=np.float64):
    return np.memmap(folder / name, mode="w+", dtype=dtype, shape=shape)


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
        C[ix, ix + s.start] = 1.0 - 1.0 / n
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
            R[j + s.start, j] += 1.0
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
        null = null[:, np.argsort(variation[good])[::-1][:q - 1]]
    model.X_fit_ = X
    model.kernel_column_mean_, model.kernel_grand_mean_ = km, grand
    model.coefficients_ = basis @ null
    model.n_projection_dims_ = null.shape[1]
    model.component_class_ = parents
    model.base_points_ = np.asarray(group.T @ (Z @ null)) / np.sqrt(counts)[:, None]


def lowmem_score(name, params, arrays, out):
    X, y, T, truth = arrays
    model = s1.NNFSTPaper(**params) if name == "nNFST" else fixed.make_model(name)[0]
    fit = nnfst_fit if name == "nNFST" else knfst_fit
    t0 = perf_counter()
    scratch = out / "lowmem_tmp"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="fit_") as work:
        # Release the traceback's references to mapped files before Windows cleanup.
        failure = None
        try:
            fit(model, X, y, Path(work))
        except (MemoryError, ValueError, np.linalg.LinAlgError, OSError) as exc:
            failure = type(exc), str(exc)
        if failure:
            kind, msg = failure
            raise kind(msg)
    t1 = perf_counter()
    pred = np.concatenate([model.predict(T[s]) for s in blocks(len(T), 128)])
    t2 = perf_counter()
    return dict(
        mcc=float(s1.matthews_corrcoef(truth, pred)),
        macro_f1=100 * float(s1.f1_score(truth, pred, average="macro", zero_division=0)),
        accuracy=100 * float(s1.accuracy_score(truth, pred)),
        fit_seconds=t1 - t0,
        predict_seconds=t2 - t1,
    )


# 3. Checkpoints and resource checks

@dataclass(frozen=True)
class Trial:
    dataset: str
    seed: int
    model: str
    scaler: str
    poly: int
    params: dict
    index: int
    validation_mcc: float | None = None

    @property
    def tag(self):
        return f"{self.dataset}_{LIMIT}"

    @property
    def validation(self):
        return self.validation_mcc is None

    @property
    def disk_fit(self):
        return not self.validation and self.dataset == "ToN_IoT" and self.model in ("KNFST", "nNFST")

    def path(self, out):
        if self.validation:
            return out / "validation" / self.tag / str(self.seed) / self.model / f"{self.index}.json"
        return out / "test" / self.tag / str(self.seed) / f"{self.model}.json"

    def fields(self):
        row = dict(dataset=self.tag, seed=self.seed, model=self.model, scaler=self.scaler,
                   poly=self.poly, params=json.dumps(self.params, sort_keys=True))
        if not self.validation:
            row["validation_mcc"] = self.validation_mcc
        return row


def verify(row, task):
    if any(row.get(k) != v for k, v in task.fields().items()):
        raise ValueError(f"Configuration mismatch for {task.tag}, {task.seed}, {task.model}")
    if any(row.get(k) is None or not math.isfinite(row[k]) for k in METRICS):
        raise ValueError(f"Missing or non-finite scores for {task.tag}, {task.seed}, {task.model}")


def resources_ok(task, n, out, paging):
    buffers = s1.BUFFERS.get(task.model, 0)
    matrix_gib = 8 * n**2 / s1.GIB
    if task.disk_fit:
        buffers, disk_buffers = (8, 10) if task.model == "KNFST" else (6, 5)
        disk = 2 + disk_buffers * matrix_gib
        if shutil.disk_usage(out).free / s1.GIB < disk:
            status(f"[PENDING DISK] {task.model} needs about {disk:.1f} GiB free")
            return False
    if not buffers:
        return True

    available = (s1.windows_available_commit_gib() if paging
                 else s1.psutil.virtual_memory().available / s1.GIB)
    need = buffers * matrix_gib + (2 if paging else 0.5)
    if available < need:
        status(f"[PENDING RAM] {task.tag} seed={task.seed} {task.model} | "
               f"need {need:.1f} GiB, available {available:.1f} GiB")
        return False
    return True


def evaluate(task, arrays, df, out, reference):
    if not task.disk_fit:
        return run_model(task.model, task.params, arrays)

    # Check the disk-backed implementation against this seed's validation result.
    raw = split(df, task.seed, True)
    small = s1.prepare(raw, task.scaler, task.poly, task.seed, validation=True)
    check = lowmem_score(task.model, task.params, small, out)
    del raw, small
    if any(not math.isclose(check[m], reference[m], abs_tol=1e-8, rel_tol=0) for m in s1.METRICS):
        raise ValueError(f"Low-memory validation mismatch for {task.model}, seed={task.seed}")
    status("[CHECK OK] Full-data test starting")
    result = lowmem_score(task.model, task.params, arrays, out)
    info = dict(method="disk_backed_v1", params=task.params, n_train=len(arrays[1]),
                source=digest(Path(__file__)))
    write_json(out / "lowmem_info" / task.tag / str(task.seed) / f"{task.model}.json", info)
    return result


def run_fold(df, tasks, out, paging, *, read_only=False, references=None):
    """Reuse preprocessing only within one split, scaler and poly combination."""
    rows = []
    pending = defaultdict(list)
    for task in tasks:
        row = read_json(task.path(out))
        if row is not None:
            verify(row, task)
            rows.append(row)
        elif not read_only:
            pending[task.scaler, task.poly].append(task)

    if not pending:
        return rows

    first = tasks[0]
    raw = split(df, first.seed, first.validation)
    phase = "VAL" if first.validation else "TEST"
    for (scaler, poly), group in pending.items():
        arrays = s1.prepare(raw, scaler, poly, first.seed, validation=first.validation)
        n = len(arrays[1])
        for task in group:
            if not resources_ok(task, n, out, paging):
                continue
            label = f"{task.tag} | seed={task.seed} | {task.model}"
            if not task.validation:
                status(f"[TEST START] {label} | n_train={n}")
            try:
                ref = references[task.model] if task.disk_fit else None
                scores = evaluate(task, arrays, df, out, ref)
                row = dict(**task.fields(), n_train=n, n_eval=len(arrays[3]), **scores)
                verify(row, task)
            except MemoryError:
                status(f"[PENDING MEMORY] {label}")
                continue
            except (ValueError, np.linalg.LinAlgError) as exc:
                status(f"[FAILED] {label} | {task.params} | {exc}")
                continue

            write_json(task.path(out), row)
            rows.append(row)
            if not task.validation:
                status(f"[TEST DONE] MCC={row['mcc']:.4f} F1={row['macro_f1']:.2f}% "
                       f"ACC={row['accuracy']:.2f}% fit={row['fit_seconds']:.2f}s "
                       f"predict={row['predict_seconds']:.3f}s")
        del arrays
        status(f"[{phase}] {first.tag} seed={first.seed} | {len(rows)}/{len(tasks)} saved")
    return rows


# 4. Validation, per-seed selection and held-out test

def rank_key(row):
    params = json.loads(row["params"])
    size = params.get("n_components", params.get("r", 0))
    return (-row["mcc"], nn.SCALERS.index(row["scaler"]), row["poly"], size, params.get("gamma") or 0)


def validate(tables, grids, out, paging, read_only):
    all_rows, winners = [], {}
    for ds, seed in product(tables, SEEDS):
        tasks = [
            Trial(ds, seed, model, scaler, poly, params, i)
            for model, settings in grids[ds].items()
            for i, (scaler, poly, params) in enumerate(settings)
        ]
        rows = run_fold(tables[ds], tasks, out, paging, read_only=read_only)
        all_rows.extend(rows)
        for model, settings in grids[ds].items():
            group = [r for r in rows if r["model"] == model]
            if len(group) != len(settings):
                status(f"[INCOMPLETE] {ds} seed={seed} {model}: {len(group)}/{len(settings)}")
                continue
            best = min(group, key=rank_key)
            winners[ds, seed, model] = best
            status(f"[SELECTED] {ds} seed={seed} {model} | {best['scaler']} "
                   f"poly={best['poly']} {best['params']} | val_MCC={best['mcc']:.6f}")

    if not read_only:
        all_rows.sort(key=lambda r: (r["dataset"], r["seed"], r["model"], rank_key(r)))
        write_csv(out / "validation_runs.csv", all_rows)
        write_csv(out / "selected_on_validation.csv", list(winners.values()))
    return winners


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["model"]].append(row)

    summary = []
    for (dataset, model), runs in sorted(groups.items()):
        if sorted(r["seed"] for r in runs) != list(SEEDS):
            continue
        item = dict(dataset=dataset, model=model, n_seeds=len(runs))
        for metric in METRICS:
            values = [r[metric] for r in runs]
            item[f"{metric}_mean"] = mean(values)
            item[f"{metric}_sample_std"] = stdev(values)
        summary.append(item)
    return summary


def held_out(tables, grids, winners, out, paging):
    rows = []
    for ds, seed in product(tables, SEEDS):
        refs = {model: winners[ds, seed, model] for model in grids[ds]}
        tasks = [
            Trial(ds, seed, model, r["scaler"], r["poly"], json.loads(r["params"]), 0, r["mcc"])
            for model, r in refs.items()
        ]
        rows.extend(run_fold(tables[ds], tasks, out, paging, references=refs))
        rows.sort(key=lambda r: (r["dataset"], r["model"], r["seed"]))
        write_csv(out / "test_runs.csv", rows)

    summary = summarize(rows)
    write_csv(out / "summary.csv", summary)
    for item in summary:
        status(f"[MEAN] {item['dataset']} {item['model']} | MCC={item['mcc_mean']:.4f} "
               f"F1={item['macro_f1_mean']:.2f}% ACC={item['accuracy_mean']:.2f}% "
               f"fit={item['fit_seconds_mean']:.2f}s predict={item['predict_seconds_mean']:.3f}s")
    return len(rows)


# 5. Command line and reproducibility

def build_plan(tune):
    datasets = ("IoTID20",) if tune else tuple(SPECTRAL_Q)
    models = (SPECTRAL,) if tune else MODELS
    tables, grids = {}, {}
    stamp = protocol_stamp(ROOT)
    stamp.pop("spectral_protocol", None)
    stamp["datasets"] = {}
    stamp["seeds"] = list(SEEDS)
    stamp["validation_fit_cap"] = s1.FIT_CAP
    stamp["runner_2k"] = digest(Path(__file__))

    for name in ("run_s1_fair.py", "run_nnfst_s1_fair.py", "run_table7_s1_equal_tuning.py",
                 "run_table7_spectral_fullgrid.py", "nnfst_paper.py", "cpai/baselines.py"):
        stamp["repo_code"][name] = digest(CODE / name)

    for ds in datasets:
        path = ROOT / "data" / _DATASET_FILES[ds, LIMIT]
        frame, actual = s1.load_dataset(ds, limit=LIMIT)
        if actual != LIMIT:
            raise ValueError(f"Wrong dataset variant: {path.name}")
        tables[ds] = frame
        stamp["datasets"][path.name] = digest(path)
        grids[ds] = {}
        for model in models:
            settings = list(candidates(model, ds, tune))
            unique = {json.dumps(setting, sort_keys=True) for setting in settings}
            if not settings or len(unique) != len(settings):
                raise ValueError(f"Empty or duplicated search grid: {ds}, {model}")
            if tune and len(settings) != 90:
                raise ValueError("Expected 90 distinct Spectral NFST settings per seed.")
            grids[ds][model] = settings
        status(f"{path.name} | {len(frame)} rows | {frame['Label'].nunique()} classes")

    # Normalize tuples to lists so a JSON round trip preserves the manifest.
    stamp["settings"] = json.loads(json.dumps(grids, sort_keys=True))
    return tables, grids, stamp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tune-iotid20", action="store_true", help="Only Spectral NFST on IoTID20-2k")
    parser.add_argument("--phase", choices=("validation", "test", "both"), default="both")
    parser.add_argument("--plan", action="store_true", help="Check the plan without training or writing")
    parser.add_argument("--allow-paging", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    out = (args.out or (TUNE_OUT if args.tune_iotid20 else FULL_OUT)).resolve()
    if out == OUT.resolve() or OUT.resolve() in out.parents:
        parser.error("The original Table 7 results are read-only. Choose a separate output folder.")
    if out.exists() and not out.is_dir():
        parser.error("Output must be a directory.")
    manifest = out / "protocol.json"
    if out.exists() and any(out.iterdir()) and not manifest.is_file():
        parser.error("Use an empty folder or a folder with a matching protocol.json.")

    tables, grids, stamp = build_plan(args.tune_iotid20)
    check_protocol(out, stamp, parser, dry_run=True)
    n_val = len(SEEDS) * sum(len(grid) for models in grids.values() for grid in models.values())
    n_test = len(SEEDS) * sum(len(models) for models in grids.values())
    status(f"Validation: {n_val} | Test: {n_test} | Seeds: {SEEDS} | Threads: 1")
    status(f"Output: {out}")
    if args.plan:
        return 0

    read_only = args.phase == "test"
    if read_only and not manifest.is_file():
        parser.error("Run validation first with the same options and output folder.")
    if not read_only:
        write_json(manifest, stamp)

    paging = args.allow_paging and os.name == "nt"
    with threadpool_limits(limits=1):
        winners = validate(tables, grids, out, paging, read_only)
        status(f"Selected: {len(winners)}/{n_test}")
        if len(winners) != n_test:
            status("Validation incomplete. Resume with --phase both.")
            return 2
        if args.phase == "validation":
            return 0
        done = held_out(tables, grids, winners, out, paging)

    status(f"Test: {done}/{n_test} | {out}")
    if done != n_test:
        status("Test incomplete. Resume with the same command.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
