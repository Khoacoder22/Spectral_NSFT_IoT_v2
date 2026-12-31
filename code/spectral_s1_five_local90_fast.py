import argparse
import csv
import gc
import hashlib
import io
import json
import math
import multiprocessing
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from decimal import Decimal
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from typing import NamedTuple

sys.dont_write_bytecode = True
for env in (
    "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ[env] = "1"

HERE = Path(__file__).resolve()
ROOT = HERE.parent.parent if HERE.parent.name.lower() == "code" else Path.cwd()
CODE = ROOT / "code"
OUT_ROOT = ROOT / "results" / "s1_paired_cap800_3200_local90"

if not (CODE / "run_table7_2k_12models.py").is_file():
    raise SystemExit(r"Mở PowerShell ở D:\Research-new\Spectral-NFST hoặc đặt tệp trong code.")

sys.path.insert(0, str(CODE))

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.linalg import cho_factor, cho_solve, eigh, qr
from scipy.linalg.blas import dsyrk
from scipy.linalg.lapack import dpocon
from scipy.sparse import csr_matrix

import run_table7_2k_12models as r
from cpai.models import SpectralNFST, _maxst_components


DEFAULT_CAP = 3200
SEEDS = (42, 43, 44)
KERNEL = "l05_exponential_kernel"
SP = "Spectral NFST"
NN = "nNFST"
MODELS = (SP, NN)
QT = "QuantileTransformer"
SS = "StandardScaler"
SCALERS = (QT, SS)

# Spectral: 9 q x 2 scaler x 5 gamma. nNFST: 5 r x 2 scaler x 9 gamma.
Q_VALUES = tuple(range(2, 11))
R_VALUES = (5, 10, 15, 20, 30)
AXES = {SP: ("q", Q_VALUES), NN: ("r", R_VALUES)}
PERCENT = {
    SP: (90, 95, 100, 105, 110),
    NN: (90, 92.5, 95, 97.5, 100, 102.5, 105, 107.5, 110),
}
N_CONFIG = 90
N_VAL = N_CONFIG * len(SEEDS)
CHECKS = ("macro_f1", "mcc", "accuracy")
METRICS = CHECKS + ("fit_seconds", "predict_seconds")
FAST_TEST = ("BoT_IoT", "CIC_IoT2023", "UNSW_NB15")
NN_DISK_TEST = ("ToN_IoT",)


class Center(NamedTuple):
    """Cấu hình gốc trong lưới S1 gồm 90 cấu hình, không tính lần thử bổ sung."""

    gamma: str
    value: int      
    poly: int        # -1 tắt, 0 bật lọc độc lập tuyến tính
    scaler: str

class Dataset(NamedTuple):
    limit: int       
    spectral: Center
    nnfst: Center

    def center(self, model):
        return self.spectral if model == SP else self.nnfst
# Tên dataset            Phiên bản   Spectral NFST                    nNFST
DATASETS = {
    "BoT_IoT":      Dataset(1000, Center("0.0122",  2, -1, QT), Center("0.01",     30, -1, QT)),
    "IoTID20":      Dataset(2000, Center("0.0007",  3, -1, QT), Center("0.01",     30, -1, SS)),
    "ToN_IoT":      Dataset(2000, Center("0.00124", 2, -1, QT), Center("0.01",     15,  0, SS)),
    "N_BaIoT":      Dataset(1000, Center("0.001",   5, -1, QT), Center("0.001",    15,  0, QT)),
    "CIC_IoT2023":  Dataset(1000, Center("0.072",   3, -1, QT), Center("0.01",     30, -1, QT)),
    "Edge_IIoTset": Dataset(1000, Center("0.0015",  5, -1, QT), Center("0.03",     20, -1, QT)),
    "5G_NIDD":      Dataset(1000, Center("0.06",    2, -1, SS), Center("0.000425", 10, -1, SS)),
    "UNSW_NB15":    Dataset(1000, Center("0.072",   3,  0, QT), Center("0.01",     10, -1, QT)),
}
DEFAULT_DATASETS = ("BoT_IoT", "5G_NIDD", "UNSW_NB15")
TARGET_CAP = {ds: 800 if ds in DEFAULT_DATASETS else DEFAULT_CAP for ds in DATASETS}


def require(ok, why):
    if not ok:
        raise SystemExit(why)


def grid(ds, model, cap):
    """Giữ thứ tự ID gốc. Cấu hình 100% chỉ là một ứng viên trong lưới."""
    spec = DATASETS[ds]
    center = spec.center(model)
    axis, values = AXES[model]
    rows = []
    for value, scaler, pct in product(values, SCALERS, PERCENT[model]):
        gamma = Decimal(center.gamma) * Decimal(str(pct)) / 100
        original = (value, scaler, pct) == (center.value, center.scaler, 100)
        rows.append({
            "dataset": f"{ds}_{spec.limit}",
            "model": model,
            "config_id": len(rows) + 1,
            "q": value if model == SP else None,
            "r": value if model == NN else None,
            "scaler": scaler,
            "poly": center.poly,
            "filter": "on" if center.poly == 0 else "off",
            "kernel": KERNEL,
            "gamma_center": float(center.gamma),
            "gamma_percent": pct,
            "gamma": float(gamma),
            "previous_S1_choice": int(original),
            "validation_train_cap": cap,
            "seed_1": SEEDS[0],
            "seed_2": SEEDS[1],
            "seed_3": SEEDS[2],
        })
    unique = {(c[axis], c["scaler"], c["gamma"]) for c in rows}
    require(len(rows) == len(unique) == N_CONFIG, f"Bad grid: {ds} {model}")
    require(sum(c["previous_S1_choice"] for c in rows) == 1, f"Missing center: {ds} {model}")
    return rows


def params(c):
    kernel = {"kernel": c["kernel"], "gamma": c["gamma"]}
    if c["model"] == NN:
        return dict(kernel, r=c["r"], relative_tol=1e-9, max_eigensize=0)
    return dict(kernel, n_components=c["q"])


# 2. Mã nhận diện lần chạy và lưu kết quả

def stable(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        require(bool(value), f"No rows for {path.name}")
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=list(value[0]))
        writer.writeheader()
        writer.writerows(value)
        content = "\ufeff" + buf.getvalue()
    else:
        content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        f.write(content)
    for i in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == 5:
                raise PermissionError(f"Close {path} in Excel and repeat the command.")
            time.sleep(0.2 * (i + 1))


def protocol():
    """Đổi mã, dữ liệu hoặc phiên bản thư viện sẽ tạo một thư mục mới."""
    sources = (
        "run_table7_2k_12models.py", "run_table7_s1_equal_tuning.py",
        "run_table7_spectral_fullgrid.py", "run_s1_fair.py", "run_nnfst_paper.py",
        "nNFST.py", "cpai/models.py", "cpai/kernels.py", "cpai/datasets.py",
        "cpai/preprocessing.py", "cpai/gaussian_elim.py",
    )
    data = {}
    for ds, spec in DATASETS.items():
        path = ROOT / "data" / r._DATASET_FILES[ds, spec.limit]
        data[ds] = file_digest(path) if path.is_file() else None

    return {
        "script": file_digest(HERE),
        "sources": {name: file_digest(CODE / name) for name in sources},
        "data": data,
        "versions": [np.__version__, scipy.__version__, sklearn.__version__, pd.__version__],
        "settings": {ds: spec._asdict() for ds, spec in DATASETS.items()},
        "target_cap": TARGET_CAP,
        "cap_policy": "Common feasible per-dataset count after LOF and optional filtering",
        "seeds": SEEDS,
        "kernel": KERNEL,
        "scalers": SCALERS,
        "q": Q_VALUES,
        "r": R_VALUES,
        "gamma_percent": PERCENT,
        "fast_test_candidates": FAST_TEST,
        "nn_disk_test": NN_DISK_TEST,
        "validation": "20% of shared outer training pool, seed + 101101",
        "selection": "Highest mean validation MCC, lowest sample SD, lowest config_id",
    }


@contextmanager
def run_lock(out):
    """Khóa ghi tự nhả khi tiến trình kết thúc trên Windows hoặc Linux."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / "runner.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"1")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit("Another run is using this experiment folder.") from exc
        yield


def model_dir(out, ds, model):
    return out / ds / ("spectral" if model == SP else "nnfst")


def val_path(out, ds, c, seed):
    folder = model_dir(out, ds, c["model"]) / "validation"
    return folder / f"{seed}_{c['config_id']:02d}.json"


# 3. Chia dữ liệu và xác định giới hạn chung sau tiền xử lý

class Splits(NamedTuple):
    X: np.ndarray
    y: np.ndarray
    inner: dict
    outer: dict


def load_splits(ds):
    limit = DATASETS[ds].limit
    frame, actual = r.s1.load_dataset(ds, limit=limit)
    require(actual == limit, f"{ds}: dataset variant mismatch")
    X = frame.iloc[:, :-1].to_numpy(dtype=np.float64)
    y = frame["Label"].to_numpy()
    ids = np.arange(len(y))
    excluded = np.zeros(len(y), dtype=bool)
    inner, outer = {}, {}

    # Không cho bất kỳ dòng test ngoài nào của cả 3 seed vào vòng chọn cấu hình.
    for seed in SEEDS:
        train, test = r.s1.train_test_split(ids, stratify=y, test_size=0.2, random_state=seed)
        outer[seed] = train, test
        excluded[test] = True

    pool = ids[~excluded]
    for seed in SEEDS:
        train, val = r.s1.train_test_split(
            pool, stratify=y[pool], test_size=0.2, random_state=seed + 101101
        )
        require(
            not excluded[train].any() and not excluded[val].any()
            and not np.intersect1d(train, val).size,
            f"{ds}: invalid inner split for seed {seed}",
        )
        inner[seed] = train, val
    return Splits(X, y, inner, outer)


def preprocess(data, indices, scaler, poly, seed):
    """Tách hai bước tiền xử lý và lấy mẫu để không sửa biến FIT_CAP toàn cục."""
    train, evaluate = indices
    raw = data.X[train], data.y[train], data.X[evaluate], data.y[evaluate]
    # indices đã xác định inner/outer. False chỉ tắt lấy mẫu bên trong hàm gốc.
    A, b, V, w = r.s1.prepare(raw, scaler, poly, seed, validation=False)
    require(
        len(A) == len(b) and len(V) == len(w) == len(evaluate)
        and np.isfinite(A).all() and np.isfinite(V).all(),
        f"Invalid preprocessing: seed={seed}, scaler={scaler}, poly={poly}",
    )
    return A, b, V, w


def common_cap(measurements):
    """Giới hạn chung lớn nhất không vượt TARGET_CAP, đủ để lấy mẫu phân tầng."""
    sizes = [(m["available"], m["n_classes"]) for m in measurements]
    cap = min(TARGET_CAP[measurements[0]["dataset"]], min(n for n, _ in sizes))
    # Khi lấy toàn bộ n mẫu thì không chia. Nếu có phần dư, sklearn cần
    # số mẫu dư ít nhất bằng số lớp để thực hiện train_test_split phân tầng.
    while any(0 < n - cap < k for n, k in sizes):
        cap -= 1
    require(cap >= 2 * max(k for _, k in sizes), "Too few rows for stratified sampling")
    return cap


def contexts(ds):
    filters = {DATASETS[ds].center(model).poly for model in MODELS}
    return list(product(SEEDS, SCALERS, sorted(filters)))


def measure_cap(ds):
    print(f"[CAP CHECK] {ds} | preprocessing inner splits ...", flush=True)
    data = load_splits(ds)
    measurements = []
    for seed, scaler, poly in contexts(ds):
        arrays = preprocess(data, data.inner[seed], scaler, poly, seed)
        labels, truth = arrays[1], arrays[3]
        measurements.append({
            "dataset": ds,
            "seed": seed,
            "scaler": scaler,
            "poly": poly,
            "available": len(labels),
            "n_classes": len(np.unique(labels)),
            "n_eval": len(truth),
        })
        del arrays
    return measurements


def resolve_cap(out, ds, mode):
    """Đọc lại số mẫu đã xác nhận khi tiếp tục cùng thí nghiệm."""
    path = out / ds / "validation_cap.json"
    if path.is_file():
        info = read(path)
        rows = info["measurements"]
        keys = [(m["seed"], m["scaler"], m["poly"]) for m in rows]
        require(keys == contexts(ds) and all(m["dataset"] == ds for m in rows),
                f"{ds}: inconsistent cap audit")
        require(info["cap"] == common_cap(rows) and info["target"] == TARGET_CAP[ds],
                f"{ds}: inconsistent saved cap")
    else:
        require(mode != "test", f"{ds}: missing cap audit. Run --validate first.")
        rows = measure_cap(ds)
        info = {"target": TARGET_CAP[ds], "cap": common_cap(rows), "measurements": rows}
        if mode != "plan":
            save(path, info)

    cap = info["cap"]
    print(f"[FINAL CAP] {ds:<14} {cap:>4} / {TARGET_CAP[ds]} for both models", flush=True)
    return info


def prepare(ds, data, c, seed, validation):
    indices = (data.inner if validation else data.outer)[seed]
    A, b, V, w = preprocess(data, indices, c["scaler"], c["poly"], seed)
    if validation:
        cap = c["validation_train_cap"]
        require(len(b) >= cap, f"{ds}: insufficient rows for cap={cap}")
        # Cùng hàm và cùng offset seed với run_table7_s1_equal_tuning.py.
        A, b = r.s1.sample_training(A, b, cap, seed + 303_303)
        require(len(b) == cap, f"{ds}: unexpected sample count for seed {seed}")
    else:
        require(len(b) > c["validation_train_cap"], f"{ds}: check full training split")

    if c["model"] == SP:
        counts = np.unique(b, return_counts=True)[1]
        needed = max(Q_VALUES) if validation else c["q"]
        require(int(counts.min()) >= needed,
                f"{ds} {seed} {c['scaler']}: too few training rows per class: {counts}")
    return A, b, V, w


# 4. Bộ giải S1 và đo thời gian fit, predict

def safe_numeric(ok, why):
    if not ok:
        raise np.linalg.LinAlgError(why)


def available_gib():
    if os.name == "nt":
        return r.s1.windows_available_commit_gib()
    return r.s1.psutil.virtual_memory().available / 2**30


def check_memory(n, fast=False, model=SP, disk=None):
    # Same buffer estimates as the Table 7 implementations.
    unit = 8 * n**2 / 2**30
    buffers = (4 if fast else 9) if model == SP else (6 if disk else 12)
    need = buffers * unit + (2 if os.name == "nt" else 0.5)
    free = available_gib()
    if free < need:
        raise MemoryError(f"{model}: estimate {need:.1f} GiB, available {free:.1f} GiB. "
                          "Free memory and resume. For validation use --workers 1.")
    if disk and shutil.disk_usage(disk).free / 2**30 < 2 + 5 * unit:
        raise OSError(f"{model}: need about {2 + 5 * unit:.1f} GiB free in {disk}")


def reduced_projection(T, inv, roots, ids, groups):
    """Orthonormal solution in the same centered kernel range as the reference.

    Let S[i,j]=1/sqrt(count[j]) for sample i with unique-row index j.
    K = S T S.T, S.T S = I. The range of K(I-11.T/n) is S times the
    orthogonal complement of a = solve(T, roots). T is SPD on distinct rows.
    Keep all multiplicities and the original full-sample MaxST memberships.
    """
    n, u = len(inv), len(T)
    safe_numeric(u >= groups, "insufficient kernel rank")
    sizes = np.bincount(ids, minlength=groups)
    safe_numeric(np.all(sizes > 0), "empty group")
    # L maps coordinates in the S basis to exact per-component sample means.
    L = csr_matrix((1.0 / (sizes[ids] * roots[inv]), (ids, inv)), shape=(groups, u))
    means = L @ T
    norm1 = float(T.sum(axis=0).max())  # nonnegative symmetric matrix
    factor = cho_factor(T, lower=True, overwrite_a=False, check_finite=False)
    rc, info = dpocon(factor[0], norm1, uplo="L")
    safe_numeric(info == 0 and rc > n * np.finfo(float).eps, "near-singular kernel")
    a = cho_solve(factor, roots, check_finite=False)
    a /= np.linalg.norm(a)
    safe_numeric(np.isfinite(a).all(), "invalid range vector")
    if L.nnz == u:
        # No duplicate row belongs to two components. KZ constant in each group
        # iff the reduced Z lies in span(T^-1 S.T B), B the membership matrix.
        # One column is redundant after including a. QR drops that direction.
        omit = int(np.argmax(sizes))
        cols = np.arange(groups) != omit
        rhs = L[cols].T.toarray() * np.sqrt(sizes[cols])
        Z = cho_solve(factor, rhs, check_finite=False)
        del factor
        basis, upper = qr(np.column_stack((a, Z)), mode="economic", check_finite=False)
        safe_numeric(np.min(np.abs(np.diag(upper))) > 1e-12, "dependent QR columns")
        Z = basis[:, 1:]
        mode = "Cholesky-QR"
        # Verify the within-component residual on all samples, not test data.
        profiles = T @ Z
        residual = profiles[inv] / roots[inv, None] - (means @ Z)[ids]
        safe_numeric(np.linalg.norm(residual) <= 1e-7 * max(1.0, np.linalg.norm(profiles)),
                     "null residual too large")
    else:
        # Conflicting memberships: do not average labels or assume a full null
        # space. A Householder transform supplies the centered basis, then solve
        # the same smallest-eigenvectors problem as the original implementation.
        del factor
        v = a.copy()
        v[0] += math.copysign(1.0, v[0])
        v /= np.linalg.norm(v)
        residual = np.empty((n, u - 1), dtype=float)
        for start in range(0, n, 128):
            s = slice(start, start + 128)
            block = T[inv[s]] / roots[inv[s], None] - means[ids[s]]
            residual[s] = block[:, 1:] - (2.0 * (block @ v))[:, None] * v[None, 1:]
        gram = dsyrk(1.0, residual.T, lower=1)
        del residual
        take = min(groups, u - 1)
        eig, vectors = eigh(gram, lower=True, subset_by_index=(0, take - 1),
                            overwrite_a=True, check_finite=False)
        del gram
        if take == groups:
            gap = eig[-1] - eig[-2]
            safe_numeric(gap > 1e-12 * max(1.0, abs(eig[-1])), "ambiguous spectral cutoff")
        Z = np.vstack((np.zeros((1, groups - 1)), vectors[:, :groups - 1]))
        Z -= 2.0 * v[:, None] * (v @ Z)[None, :]
        mode = "Cholesky-Householder-eigh"
    safe_numeric(
        np.linalg.norm(a @ Z) < 1e-7 and np.linalg.norm(Z.T @ Z - np.eye(groups - 1)) < 1e-7,
        "invalid basis",
    )
    return Z[inv] / roots[inv, None], means @ Z, mode


class FastSpectral(SpectralNFST):
    """Same L0.5 kernel, full-data MaxST and nearest-centroid prediction."""

    def fit(self, X, y):
        try:
            return self._fit_direct(X, y)
        except np.linalg.LinAlgError as err:
            reason = str(err)
        # A guarded fallback counts the entire attempt in fit time.
        gc.collect()
        check_memory(len(X), False)
        self.solver_ = "reference-fallback: " + reason
        return super().fit(X, y)

    def _fit_direct(self, X, y):
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y)
        require(self.kernel == KERNEL and self.gamma > 0 and self.rff_components is None
                and self.rank_tol is None and len(X) == len(y) and np.isfinite(X).all(),
                "Unexpected model/data in fast solver")
        self.X_train_ = X.copy()
        self._resolve_gamma(X)
        self.classes_ = np.unique(y)
        q = int(self.n_components)
        self.component_counts_ = np.full(len(self.classes_), q, dtype=int)
        groups = len(self.classes_) * q
        U, inv, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        # Only evaluate repeated kernel entries once, keeping the same graph order.
        T = self._spectral_kernel(U).T
        ids = np.empty(len(y), dtype=int)
        for j, label in enumerate(self.classes_):
            ix = np.flatnonzero(y == label)
            require(q <= len(ix), "Class too small for q")
            idx = inv[ix]
            ids[ix] = q * j + _maxst_components(T[np.ix_(idx, idx)], q)
        self.component_ids_ = ids
        self.component_labels_ = np.repeat(self.classes_, q)
        self.comp_sizes_ = np.bincount(ids, minlength=groups)
        self.component_indices_ = tuple(np.flatnonzero(ids == k) for k in range(groups))
        roots = np.sqrt(counts.astype(float))
        T *= roots[:, None]
        T *= roots[None, :]
        self.proj_, self.centroids_, self.solver_ = reduced_projection(T, inv, roots, ids, groups)
        safe_numeric(np.isfinite(self.proj_).all() and np.isfinite(self.centroids_).all(),
                     "non-finite result")
        return self


def compare_implementations(params, arrays):
    # Gate on identical validation predictions, partitions, and close distances.
    A, y, V, _ = arrays
    ref = SpectralNFST(**params).fit(A, y)
    quick = FastSpectral(**params).fit(A, y)
    d0, d1 = ref.component_distances(V), quick.component_distances(V)
    wrong = int(np.count_nonzero(ref.component_labels_[d0.argmin(1)] !=
                                 quick.component_labels_[d1.argmin(1)]))
    error = float(np.max(np.abs(d0 - d1)))
    ok = (not quick.solver_.startswith("reference") and wrong == 0 and
          np.array_equal(ref.component_ids_, quick.component_ids_) and
          np.allclose(d0, d1, rtol=1e-5, atol=1e-7))
    return dict(fast_ok=bool(ok), solver=quick.solver_, differing_labels=wrong,
                max_distance_diff=error)


def self_check():
    rng = np.random.default_rng(42)
    for case in ("distinct", "duplicates", "conflicts"):
        X = rng.normal(size=(240, 9))
        y = np.arange(len(X)) // 60
        if case != "distinct":
            X[1:5] = X[0]
        if case == "conflicts":
            X[66] = X[0]
            X[140] = X[70]
        V = rng.normal(size=(37, X.shape[1]))
        for q, g in ((2, 0.001), (3, 0.01), (5, 0.1)):
            cfg = dict(kernel=KERNEL, gamma=g, n_components=q)
            info = compare_implementations(cfg, (X, y, V, None))
            print(f"[SELF-CHECK] {case} Q={q} solver={info['solver']} "
                  f"max_diff={info['max_distance_diff']:.3g} label_diff={info['differing_labels']}")
            require(info["fast_ok"], "Synthetic equivalence check failed")


def calculate(c, seed, arrays, fast=False, disk=None):
    model = c["model"]
    check_memory(len(arrays[1]), fast, model, disk)
    if disk is not None:
        require(model == NN and not fast, "Disk mode is for nNFST only")
        measured = r.lowmem_score(NN, params(c), arrays, disk)
        solver = "nNFST-eigh-disk"
    else:
        if model == NN:
            clf = r.s1.NNFSTPaper(**params(c))
        else:
            clf = (FastSpectral if fast else SpectralNFST)(**params(c))
        scores, fit, pred = r.fit_and_score(clf, arrays)
        measured = dict(**scores, fit_seconds=fit, predict_seconds=pred)
        solver = "nNFST-eigh" if model == NN else getattr(clf, "solver_", "SVD")
        if solver.startswith("reference"):
            solver = "SVD (" + solver + ")"
    return dict(
        **c, seed=seed, solver=solver, n_train=len(arrays[1]), n_eval=len(arrays[3]), **measured
    )


# 5. Validation, lưu từng lượt và khóa cấu hình

def checked(row, c, seed, validation):
    n = row["n_train"]
    valid_size = n == c["validation_train_cap"] if validation else n > c["validation_train_cap"]
    require(
        all(row[k] == v for k, v in c.items())
        and row["seed"] == seed and row["n_eval"] > 0 and valid_size
        and all(math.isfinite(row[k]) for k in METRICS)
        and -1 <= row["mcc"] <= 1
        and 0 <= row["macro_f1"] <= 100 and 0 <= row["accuracy"] <= 100
        and min(row["fit_seconds"], row["predict_seconds"]) >= 0,
        f"Invalid checkpoint: {c['dataset']} {c['model']} #{c['config_id']} seed={seed}",
    )
    return row


def validate_block(task):
    """Một worker nhận trực tiếp cap trong từng cấu hình, kể cả trên Windows."""
    out, ds, seed, block = task
    first = block[0]
    arrays = None
    label = f"{ds} {first['model']} seed={seed} {first['scaler']}"
    with r.threadpool_limits(limits=1):
        for i, c in enumerate(block, 1):
            path = val_path(out, ds, c, seed)
            if path.exists():
                checked(read(path), c, seed, True)
                continue

            if arrays is None:
                arrays = prepare(ds, load_splits(ds), c, seed, validation=True)
                print(f"[VAL START] {label} n={len(arrays[1])}", flush=True)
            result = calculate(c, seed, arrays)
            save(path, checked(result, c, seed, True))
            if i % 5 == 0 or i == len(block):
                print(f"[VAL] {label} {i}/{len(block)}", flush=True)
    return len(block)


def validate_dataset(out, ds, grids, workers):
    jobs = []
    for model, seed, scaler in product(MODELS, SEEDS, SCALERS):
        block = [c for c in grids[model] if c["scaler"] == scaler]
        require(len({c["poly"] for c in block}) == 1, "Mixed filters in a worker block")
        jobs.append((out, ds, seed, block))

    print(f"[VALIDATION] {ds} | {len(MODELS) * N_VAL} fits | workers={workers}", flush=True)
    if workers == 1:
        count = sum(map(validate_block, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            count = sum(pool.map(validate_block, jobs))
    require(count == len(MODELS) * N_VAL, f"{ds}: incomplete validation")


def summarize(rows):
    require([row["seed"] for row in rows] == list(SEEDS), "Expected seeds 42, 43, 44")
    result = {"n_seeds": len(rows)}
    for key in METRICS:
        values = [row[key] for row in rows]
        result[key + "_mean"] = mean(values)
        result[key + "_sample_std"] = stdev(values)
    return result


def selection(out, ds, model, choices, write, parent=None):
    """Xếp hạng độc lập từng mô hình, chỉ dùng kết quả trên validation."""
    rows, ranked = [], []
    for c in choices:
        group = []
        for seed in SEEDS:
            source = parent if parent is not None and c["config_id"] <= 90 else out
            path = val_path(source, ds, c, seed)
            require(path.is_file(), f"Missing {path}. Run --validate first.")
            group.append(checked(read(path), c, seed, True))
        rows.extend(group)
        per_seed = {f"val_mcc_{x['seed']}": x["mcc"] for x in group}
        ranked.append({**c, **summarize(group), **per_seed})

    ranked.sort(key=lambda x: (-x["mcc_mean"], x["mcc_sample_std"], x["config_id"]))
    axis, values = AXES[model]
    best = {}
    for pos, candidate in enumerate(ranked, 1):
        candidate["rank"] = pos
        candidate["selected"] = int(pos == 1)
        best.setdefault(candidate[axis], candidate)

    winner = ranked[0]
    if parent is not None:
        values = (1,) + tuple(values)
    top = [best[v] for v in values]
    folder = model_dir(out, ds, model)
    lock = folder / "selected.json"
    if lock.exists():
        require(read(lock) == winner, f"{ds} {model}: locked selection differs from validation")
    elif write:
        save(lock, winner)
    else:
        raise SystemExit(f"{ds} {model}: no locked selection. Run --validate first.")

    if write:
        save(folder / "validation_runs.csv", rows)
        save(folder / "validation_ranking.csv", ranked)
        save(folder / f"best_by_{axis}.csv", top)
        save(folder / "selected_on_validation.csv", [winner])

    print(
        f"[SELECTED] {ds} {model} {axis}={winner[axis]} gamma={winner['gamma']} "
        f"{winner['scaler']} filter={winner['filter']} "
        f"MCC={winner['mcc_mean']:.8f} F1={winner['macro_f1_mean']:.3f}%",
        flush=True,
    )
    return winner, top, rows, ranked


def compare_to_center(ranked):
    """So sánh cấu hình gốc với cấu hình được chọn trên cùng giới hạn mẫu mới."""
    winner = ranked[0]
    old = next(c for c in ranked if c["previous_S1_choice"])
    row = {
        "dataset": winner["dataset"],
        "model": winner["model"],
        "cap": winner["validation_train_cap"],
        "original_rank": old["rank"],
    }
    keys = ("config_id", "scaler", "filter", "gamma", "q", "r", "mcc_mean", "macro_f1_mean")
    for label, c in (("original", old), ("selected", winner)):
        row.update({f"{label}_{k}": c[k] for k in keys})
    row["delta_mcc"] = winner["mcc_mean"] - old["mcc_mean"]
    row["delta_f1_pp"] = winner["macro_f1_mean"] - old["macro_f1_mean"]
    return row


# 6. Kiểm tra bộ giải trên validation rồi test tuần tự

def solver_gate(out, ds, data, c):
    model = c["model"]
    if ds not in (FAST_TEST if model == SP else NN_DISK_TEST):
        return False

    folder = model_dir(out, ds, model)
    path = folder / "solver_check.json"
    if not path.exists():
        checks = []
        for seed in SEEDS:
            print(f"[SOLVER CHECK] {ds} {model} seed={seed}", flush=True)
            arrays = prepare(ds, data, c, seed, validation=True)
            try:
                if model == SP:
                    report = compare_implementations(params(c), arrays)
                else:
                    # ToN-IoT 2K: kiểm tra phiên bản dùng đĩa theo quy trình Table 7.
                    reference = checked(read(val_path(out, ds, c, seed)), c, seed, True)
                    trial = checked(calculate(c, seed, arrays, disk=folder), c, seed, True)
                    diff = {k: abs(reference[k] - trial[k]) for k in CHECKS}
                    report = dict(
                        fast_ok=max(diff.values()) <= 1e-8,
                        solver=trial["solver"],
                        absolute_differences=diff,
                    )
            except (np.linalg.LinAlgError, FloatingPointError) as exc:
                report = dict(fast_ok=False, reason=str(exc))
            checks.append(dict(seed=seed, **report))
        save(path, dict(config=c, checks=checks))

    proof = read(path)
    require(
        proof["config"] == c and [x["seed"] for x in proof["checks"]] == list(SEEDS),
        f"{ds} {model}: inconsistent solver check",
    )
    return all(x["fast_ok"] for x in proof["checks"])


def run_test(out, ds, winner):
    model = winner["model"]
    folder = model_dir(out, ds, model)
    cap = winner["validation_train_cap"]
    choices = extended_grid(ds, cap) if model == SP and winner["q"] == 1 else grid(ds, model, cap)
    c = choices[winner["config_id"] - 1]
    require(all(winner[k] == v for k, v in c.items()), f"{ds} {model}: wrong selection")
    data, fast, disk = None, False, None
    rows = []
    for seed in SEEDS:
        path = folder / "test" / f"{seed}.json"
        if not path.exists():
            if data is None:
                data = load_splits(ds)
                approved = solver_gate(out, ds, data, c)
                fast = model == SP and approved
                disk = folder if model == NN and approved else None
            gc.collect()
            arrays = prepare(ds, data, c, seed, validation=False)
            print(
                f"[TEST START] {ds} {model} seed={seed} n_train={len(arrays[1])} "
                f"n_test={len(arrays[3])} fast={fast} disk={disk is not None}",
                flush=True,
            )
            rec = checked(calculate(c, seed, arrays, fast, disk), c, seed, False)
            del arrays
            rec["validation_mcc"] = winner[f"val_mcc_{seed}"]
            save(path, rec)

        rec = checked(read(path), c, seed, False)
        require(rec["validation_mcc"] == winner[f"val_mcc_{seed}"], "Wrong validation record")
        rows.append(rec)
        print(
            f"[TEST] {ds} {model} seed={seed} {rec['solver']} F1={rec['macro_f1']:.3f}% "
            f"MCC={rec['mcc']:.6f} fit={rec['fit_seconds']:.3f}s "
            f"predict={rec['predict_seconds']:.3f}s",
            flush=True,
        )

    summary = {
        "dataset": c["dataset"],
        "model": model,
        **summarize(rows),
        "scaler": c["scaler"],
        "poly": c["poly"],
        "kernel": c["kernel"],
        "gamma": c["gamma"],
        "q": c["q"],
        "r": c["r"],
        "config_id": c["config_id"],
        "validation_train_cap": c["validation_train_cap"],
        "validation_mcc_mean": winner["mcc_mean"],
        "solver_by_seed": " | ".join(str(x["solver"]) for x in rows),
    }
    save(folder / "test_runs.csv", rows)
    save(folder / "summary.csv", [summary])
    return summary, rows


def compare(summaries, report):
    pairs = {}
    for entry in summaries:
        pairs.setdefault(entry["dataset"], {})[entry["model"]] = entry

    comparisons = []
    for tag, pair in pairs.items():
        require(set(pair) == set(MODELS), f"Incomplete comparison for {tag}")
        spec, nn = pair[SP], pair[NN]
        row = {
            "dataset": tag,
            "spectral_config": spec["config_id"],
            "nnfst_config": nn["config_id"],
            "spectral_q": spec["q"],
            "nnfst_r": nn["r"],
            "spectral_gamma": spec["gamma"],
            "nnfst_gamma": nn["gamma"],
        }
        for key in METRICS:
            a, b = spec[key + "_mean"], nn[key + "_mean"]
            row["spectral_" + key] = a
            row["nnfst_" + key] = b
            row["delta_" + key] = a - b
        fit, base = spec["fit_seconds_mean"], nn["fit_seconds_mean"]
        row["speedup"] = base / fit if fit else None
        row["fit_saved_pct"] = 100 * (1 - fit / base) if base else None
        comparisons.append(row)
        print(
            f"[COMPARE] {tag} Spectral/nNFST MCC={spec['mcc_mean']:.6f}/{nn['mcc_mean']:.6f} "
            f"F1={spec['macro_f1_mean']:.3f}/{nn['macro_f1_mean']:.3f} fit={fit:.2f}/{base:.2f}s"
        )
    save(report / "comparison.csv", comparisons)


# 7. Điều phối và giao diện dòng lệnh

def report_dir(out, names):
    if names == DEFAULT_DATASETS:
        return out
    scope = "all8" if names == tuple(DATASETS) else "_".join(names)
    return out / "reports" / scope


def build_plan(out, names, mode):
    """Đếm các tệp đã lưu. Khi chạy thật, từng bản ghi được kiểm tra lại."""
    grids, audit = {}, []
    saved_val = saved_test = 0
    print("Run folder:", out, flush=True)
    print("Reports:", report_dir(out, names))
    print("Seeds:", SEEDS, "| target cap:", TARGET_CAP)
    print("Spectral NFST q =", Q_VALUES, "| nNFST r =", R_VALUES)
    print("Selection: highest mean MCC, lowest sample SD, lowest config_id.")
    for ds in names:
        info = resolve_cap(out, ds, mode)
        cap = info["cap"]
        audit.extend(dict(m, target_cap=TARGET_CAP[ds], actual_cap=cap) for m in info["measurements"])
        grids[ds] = {}
        for model in MODELS:
            choices = grid(ds, model, cap)
            grids[ds][model] = choices
            folder = model_dir(out, ds, model)
            n_val = sum(val_path(out, ds, c, s).is_file() for c in choices for s in SEEDS)
            n_test = sum((folder / "test" / f"{s}.json").is_file() for s in SEEDS)
            saved_val += n_val
            saved_test += n_test
            gammas = sorted({c["gamma"] for c in choices})
            print(
                f"  {choices[0]['dataset']} {model} filter={choices[0]['filter']} "
                f"validation={n_val}/{N_VAL} test={n_test}/{len(SEEDS)}\n"
                f"  gamma={gammas}",
                flush=True,
            )

    pairs = len(names) * len(MODELS)
    print(
        f"{pairs * N_CONFIG} configurations | {pairs * N_VAL} validation fits | "
        f"{pairs * len(SEEDS)} test fits | solver checks counted separately"
    )
    print(f"Saved files: validation={saved_val} test={saved_test}", flush=True)
    return grids, audit


def execute(args, names, out, stamp):
    protocol_path = out / "protocol.json"
    if protocol_path.is_file():
        require(stable(read(protocol_path)) == stable(stamp), "Protocol mismatch")
    else:
        require(args.mode != "test", "No matching validation. Use --validate first.")
        require(not any(p.name != "runner.lock" for p in out.iterdir()), "Unrecognized folder")
        save(protocol_path, stamp)

    grids, audit = build_plan(out, names, args.mode)
    report = report_dir(out, names)
    save(report / "validation_caps.csv", audit)
    save(report / "grid.csv", [c for ds in names for m in MODELS for c in grids[ds][m]])

    validate = args.mode in ("validate", "run")
    winners, top = {}, {SP: [], NN: []}
    runs, ranking, differences = [], [], []
    for ds in names:
        if validate:
            validate_dataset(out, ds, grids[ds], args.workers)
        for model in MODELS:
            winner, best, rows, ranked = selection(
                out, ds, model, grids[ds][model], write=validate
            )
            winners[ds, model] = winner
            top[model].extend(best)
            runs.extend(rows)
            ranking.extend(ranked)
            differences.append(compare_to_center(ranked))

    pairs = len(names) * len(MODELS)
    require(
        len(winners) == pairs and len(runs) == pairs * N_VAL and len(ranking) == pairs * N_CONFIG,
        "Incomplete validation",
    )
    save(report / "validation_runs.csv", runs)
    save(report / "validation_ranking.csv", ranking)
    save(report / "selected_on_validation.csv", list(winners.values()))
    save(report / "center_vs_selected.csv", differences)
    save(report / "best_by_q.csv", top[SP])
    save(report / "best_by_r.csv", top[NN])
    print("Locked selections:", report / "selected_on_validation.csv", flush=True)
    if args.mode == "validate":
        print("Validation complete. No test scored by this command.")
        return

    # Chỉ chấm test khi toàn bộ dataset và mô hình đã chọn đều có khóa hợp lệ.
    summaries, tests = [], []
    for (ds, model), winner in winners.items():
        summary, rows = run_test(out, ds, winner)
        summaries.append(summary)
        tests.extend(rows)
    require(len(tests) == pairs * len(SEEDS), "Incomplete test run")
    save(report / "test_runs.csv", tests)
    save(report / "summary.csv", summaries)
    compare(summaries, report)
    print(f"Complete: {len(tests)} tests. Results: {report / 'comparison.csv'}")


# 8. Bổ sung q=1 cho Spectral NFST. Hai thư mục gốc chỉ dùng để đọc.
PREVIOUS_90 = {
    800: ("s1_paired_cap800_3200_local90/088fab2c00e0",
          "e0dd1b345b5295b019ae34a03a50491106a4c4d8d2e922a56d6f84367b299cf8"),
    3200: ("s1_paired_cap3200_local90/c3ed8604b0ac",
           "c84c79b8c862e42a8ebbac954ecab34038fd3d07229697d4c762c64d5c0d2081"),
}


def extended_grid(ds, cap):
    # Sao chép đúng 5 gamma x 2 scaler từ khối q=2, không đổi ID 1..90.
    original = grid(ds, SP, cap)
    extra = [dict(c, q=1, config_id=i, previous_S1_choice=0)
             for i, c in enumerate((v for v in original if v["q"] == 2), 91)]
    choices = original + extra
    keys = {(c["q"], c["scaler"], c["gamma"]) for c in choices}
    require(len(choices) == len(keys) == 100, f"Bad extended grid: {ds}")
    return choices


def check_parent(ds, current):
    cap = TARGET_CAP[ds]
    subdir, digest = PREVIOUS_90[cap]
    old = ROOT / "results" / subdir
    meta = read(old / "protocol.json")
    require(meta["script"] == digest, f"{ds}: unexpected parent script")
    for k in ("sources", "versions", "seeds", "kernel", "scalers", "q",
              "gamma_percent", "validation", "selection", "cap_policy"):
        require(stable(meta[k]) == stable(current[k]), f"{ds}: incompatible {k}")
    for k in ("settings", "data"):
        require(stable(meta[k][ds]) == stable(current[k][ds]), f"{ds}: changed {k}")
    old_target = meta["target_cap"]
    if isinstance(old_target, dict):
        old_target = old_target[ds]
    require(old_target == cap and current["data"][ds], f"{ds}: cap or data mismatch")
    # 'test' buộc resolve_cap chỉ đọc biên bản đã có, không tạo biên bản mới.
    require(resolve_cap(old, ds, "test")["cap"] == cap, f"{ds}: wrong cap")
    return old


def q1_experiment(args):
    require(args.mode in ("plan", "validate", "test"),
            "Use --plan, --validate or --test separately with --add-q1.")
    require(args.all and not args.dataset, "Use --add-q1 --all for all eight datasets.")
    current = protocol()
    parents = {ds: check_parent(ds, current) for ds in DATASETS}
    stamp = dict(current, experiment="Spectral NFST only, q=1 extension",
                 original_q=Q_VALUES, q=Q_VALUES + (1,),
                 parent_dirs={ds: str(path) for ds, path in parents.items()})
    key = hashlib.sha256(stable(stamp).encode("utf-8")).hexdigest()[:12]
    out = ROOT / "results" / "s1_spectral_q1_10_local100" / key
    print("Output:", out, flush=True)
    grids, tasks = {}, {}
    reused = pending = 0
    for ds, old in parents.items():
        choices = extended_grid(ds, TARGET_CAP[ds])
        grids[ds] = choices
        for c, seed in product(choices[:90], SEEDS):
            path = val_path(old, ds, c, seed)
            require(path.is_file(), f"Missing old validation: {path}")
            checked(read(path), c, seed, True)
            reused += 1
        jobs = []
        for seed, scaler in product(SEEDS, SCALERS):
            block = [c for c in choices[90:] if c["scaler"] == scaler]
            for c in block:
                path = val_path(out, ds, c, seed)
                if path.is_file():
                    checked(read(path), c, seed, True)
                else:
                    pending += 1
            jobs.append((out, ds, seed, block))
        tasks[ds] = jobs
        print(f"{ds}: 270 previous fits | q=1 gamma={sorted({x['gamma'] for x in choices[90:]})}")
    print(f"Reused validation: {reused} | q=1 pending: {pending}/240 | nNFST fits: 0")
    if args.mode == "plan":
        print("Plan only. No fits or writes.")
        return
    validate = args.mode == "validate"
    manifest = out / "protocol.json"
    if not validate:
        require(not pending and manifest.is_file(), "Run --add-q1 --all --validate first.")
    with run_lock(out):
        if manifest.exists():
            require(stable(read(manifest)) == stable(stamp), "Protocol mismatch")
        else:
            require(validate and all(x.name == "runner.lock" for x in out.iterdir()),
                    "Unrecognized output folder")
            save(manifest, stamp)

        runs, ranking, best_q, chosen = [], [], [], {}
        for ds, jobs in tasks.items():
            if validate:
                print(f"[Q1] {ds} | checking 30 validation fits", flush=True)
                if args.workers == 1:
                    for job in jobs:
                        validate_block(job)
                else:
                    with ProcessPoolExecutor(max_workers=args.workers) as pool:
                        list(pool.map(validate_block, jobs))
            winner, top, rows, ranked = selection(
                out, ds, SP, grids[ds], write=validate, parent=parents[ds]
            )
            require(len(rows) == 300 and len(ranked) == 100 and len(top) == 10,
                    f"{ds}: incomplete ranking")
            chosen[ds] = winner
            runs.extend(rows)
            ranking.extend(ranked)
            best_q.extend(top)
        locked = out / "selected_on_validation.csv"
        if validate:
            save(out / "grid.csv", [c for g in grids.values() for c in g])
            save(out / "validation_runs.csv", runs)
            save(out / "validation_ranking.csv", ranking)
            save(out / "best_by_q.csv", best_q)
            save(locked, list(chosen.values()))
            print("Locked selections:", locked)
            print("New q=1 winners:", [d for d, w in chosen.items() if w["q"] == 1])
            print("Validation complete. No test scored.")
            return

        require(locked.is_file(), "Missing full report. Repeat --validate.")
        # Chỉ đọc test sau khi cả 8 lựa chọn đã được kiểm tra với selected.json.
        tests, summaries = [], []
        for ds, winner in chosen.items():
            reuse = winner["q"] != 1
            if reuse:
                previous = model_dir(parents[ds], ds, SP)
                require(read(previous / "selected.json") == winner,
                        f"{ds}: old winner differs. No automatic test reuse.")
                cfg = grids[ds][winner["config_id"] - 1]
                for seed in SEEDS:
                    src = previous / "test" / f"{seed}.json"
                    rec = checked(read(src), cfg, seed, False)
                    require(rec["validation_mcc"] == winner[f"val_mcc_{seed}"],
                            f"{ds}: mismatched test seed {seed}")
                    dest = model_dir(out, ds, SP) / "test" / src.name
                    if dest.is_file():
                        require(read(dest) == rec, f"{ds}: conflicting test checkpoint")
                    else:
                        save(dest, rec)
            print(f"[{'REUSE TEST' if reuse else 'Q1 TEST'}] {ds}", flush=True)
            summary, rows = run_test(out, ds, winner)
            origin = str(parents[ds]) if reuse else "q=1 selected by validation"
            summaries.append(dict(summary, test_origin=origin))
            tests.extend(dict(row, test_origin=origin) for row in rows)
        save(out / "test_runs.csv", tests)
        save(out / "summary.csv", summaries)
        print("Complete:", out / "summary.csv")


def parse_args():
    parser = argparse.ArgumentParser(
        description="S1 paired search | 90 configurations per model | 3 seeds | caps 800/3200"
    )
    parser.add_argument("--add-q1", action="store_true",
                        help="Reuse 90 Spectral configurations and add 10 q=1 configurations.")
    mode = parser.add_mutually_exclusive_group()
    for name, help_text in (
        ("plan", "Check inner training sizes and preview counts. No classifier fits or writes."),
        ("validate", "Run or resume validation and lock both models."),
        ("test", "Score previously locked selections only."),
        ("run", "Validate, lock, then test."),
        ("self-check", "Synthetic checks of Spectral solvers only."),
    ):
        mode.add_argument(
            "--" + name, dest="mode", action="store_const", const=name, help=help_text
        )
    parser.set_defaults(mode="plan")

    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--dataset", nargs="+", choices=list(DATASETS), help="Dataset names to run.")
    scope.add_argument("--all", action="store_true", help="Run all 8 datasets.")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1,
                        help="Validation workers. Tests always run one at a time.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "self-check":
        self_check()
        return

    require(
        r.SEEDS == SEEDS and r.SPECTRAL == SP and r.s1.KERNEL == KERNEL,
        "Incompatible S1 code",
    )
    names = tuple(DATASETS) if args.all else DEFAULT_DATASETS
    if args.dataset:
        names = tuple(ds for ds in DATASETS if ds in args.dataset)

    if args.add_q1:
        q1_experiment(args)
        return

    stamp = protocol()
    missing = [ds for ds in names if not stamp["data"][ds]]
    require(not missing, f"Missing data: {missing}")
    key = hashlib.sha256(stable(stamp).encode("utf-8")).hexdigest()[:12]
    out = OUT_ROOT / key

    if args.mode == "plan":
        build_plan(out, names, args.mode)
        print("Plan only. Preprocessing checked. No classifier fits or output written.")
        return
    if args.mode == "test":
        require((out / "protocol.json").is_file(), "No matching run. Use --validate first.")
    with run_lock(out):
        execute(args, names, out, stamp)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    with r.threadpool_limits(limits=1):
        main()
