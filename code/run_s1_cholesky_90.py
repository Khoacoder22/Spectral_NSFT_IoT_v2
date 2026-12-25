"""S1 fixed-config Spectral NFST, Cholesky family only. No search or SVD fallback.

From the Spectral-NFST root:
  python -B -u code/run_s1_cholesky_90.py --dataset CIC_IoT2023 --run
  python -B -u code/run_s1_cholesky_90.py --dataset all --check
  python -B -u code/run_s1_cholesky_90.py --dataset all --run
Uses the original fast projection in spectral_s1_five_local90_fast.py
(SHA256 2e0e415d4e1a95b0418ec8545b738819604ad3d055222ef5b1d57f01a0467554).
Only the direct fit path is enabled. No extra ridge, no test-based selection.
Verifies the locked configuration against exactly 90 validation candidates (three seeds each).
Table 9 predictions are only compared for matching configurations. Empty comparisons mean no match.
"""
import argparse
import json
from statistics import stdev
import gc
import hashlib
import math
import os
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT = Path.cwd()
if not (ROOT / 'code/run_table9_svd.py').is_file():
    raise SystemExit(r'Start in D:\Research-new\Spectral-NFST')
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'code'))
import run_table9_svd as t
import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, qr
from scipy.linalg.blas import dsyrk
from scipy.linalg.lapack import dpocon
from scipy.sparse import csr_matrix
from sklearn.metrics import accuracy_score, matthews_corrcoef
from cpai.models import SpectralNFST, _maxst_components

KERNEL = 'l05_exponential_kernel'
SEEDS = (42, 43, 44)
SVD = t.RES / 'table9_s1_svd_nbaiot_q5'
OUT = t.RES / 'table7_cholesky_90'
# name: (per-class file limit, q, gamma, scaler, poly)
QT = 'QuantileTransformer'
CONFIG = {
    'BoT_IoT': (1000, 2, .0122, QT, -1),
    'IoTID20': (2000, 3, .0007, QT, -1),
    'ToN_IoT': (2000, 2, .00124, QT, -1),
    'N_BaIoT': (1000, 5, .001, QT, -1),
    'CIC_IoT2023': (1000, 3, .072, QT, -1),
    'Edge_IIoTset': (1000, 5, .0015, QT, -1),
    '5G_NIDD': (1000, 2, .060, 'StandardScaler', -1),
    'UNSW_NB15': (1000, 3, .072, QT, 0),
}
KEYS = ('macro_f1_pct', 'mcc', 'accuracy_pct', 'fit_s', 'predict_s',
        'svd_f1_pct', 'delta_f1_pp', 'changed_vs_svd')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def safe_numeric(ok, why):
    if not ok:
        raise np.linalg.LinAlgError(why)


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
    safe_numeric(info == 0 and rc > n*np.finfo(float).eps, "near-singular kernel")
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
        safe_numeric(np.linalg.norm(residual) <= 1e-7 * max(1., np.linalg.norm(profiles)),
                     "null residual too large")
    else:
        # Conflicting memberships: do not average labels or assume a full null
        # space. A Householder transform supplies the centered basis, then solve
        # the same smallest-eigenvectors problem as the original implementation.
        del factor
        v = a.copy()
        v[0] += math.copysign(1., v[0])
        v /= np.linalg.norm(v)
        residual = np.empty((n, u-1), dtype=float)
        for start in range(0, n, 128):
            s = slice(start, start+128)
            block = T[inv[s]] / roots[inv[s], None] - means[ids[s]]
            residual[s] = block[:, 1:] - (2. * (block @ v))[:, None] * v[None, 1:]
        gram = dsyrk(1., residual.T, lower=1)
        del residual
        take = min(groups, u-1)
        eig, vectors = eigh(gram, lower=True, subset_by_index=(0, take-1),
                            overwrite_a=True, check_finite=False)
        del gram
        if take == groups:
            safe_numeric(eig[-1] - eig[-2] > 1e-12 * max(1., abs(eig[-1])), "ambiguous spectral cutoff")
        Z = np.vstack((np.zeros((1, groups-1)), vectors[:, :groups-1]))
        Z -= 2. * v[:, None] * (v @ Z)[None, :]
        mode = "Cholesky-Householder-eigh"
    safe_numeric(np.linalg.norm(a @ Z) < 1e-7 and
                 np.linalg.norm(Z.T @ Z - np.eye(groups-1)) < 1e-7, "invalid basis")
    return Z[inv] / roots[inv, None], means @ Z, mode


class CholeskySpectral(SpectralNFST):
    """Same L0.5 kernel, full-data MaxST and nearest-centroid prediction."""
    def fit(self, X, y):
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
            ids[ix] = q*j + _maxst_components(T[np.ix_(idx, idx)], q)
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


def verify_grid(name):
    if name in ('Edge_IIoTset', '5G_NIDD'):
        folder = 'table7_shared_pair_90x3'
    elif name == 'N_BaIoT':
        folder = 'grid90'
    else:
        folder = 'table7_spectral_local5_shared90_fast'
    path = t.RES / folder / 'validation_runs.csv'
    limit, q, g, scaler, poly = CONFIG[name]
    tag = name if folder == 'grid90' else f'{name}_{limit}'
    groups = {}
    for row in t.read_csv(path):
        if row['dataset'] != tag or row['model'] != 'Spectral NFST':
            continue
        params = json.loads(row['params'])
        require(params['kernel'] == KERNEL, 'Different kernel')
        key = (row['scaler'], int(row['poly']), float(params['gamma']), int(params['n_components']))
        group = groups.setdefault(key, {})
        seed = int(row['seed'])
        value = float(row['mcc'])
        require(seed in SEEDS and seed not in group and math.isfinite(value)
                and -1 <= value <= 1 and not row.get('error'), f'Invalid validation record in {path}')
        group[seed] = value
    require(len(groups) == 90 and all(len(v) == 3 for v in groups.values()),
            f'Expected 90 configs x 3 seeds for {name}')
    locked = (scaler, poly, g, q)
    def rank(key):
        vals = list(groups[key].values())
        return mean(vals), -stdev(vals)
    require(locked in groups and rank(locked) == max(map(rank, groups)),
            f'Locked configuration is not a validation winner for {name}')
    print(f'  Verified 90 configs x 3 seeds, winning mean MCC={rank(locked)[0]:.9f}')
    return dict(source=folder, count=90, mean_mcc=rank(locked)[0],
                validation_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def prepare_seed(name, seed):
    limit, q, gamma, scaler, poly = CONFIG[name]
    ds = f'{name}_{limit}'
    tag = f'{ds}_{seed}'
    ref = t.read_json(SVD / 'runs' / f'{tag}.json')
    require(ref is not None, f'Missing Table 9 SVD checkpoint: {tag}')
    job = dict(dataset=ds, seed=seed, q=q, gamma=gamma, scaler=scaler,
               poly=poly, kernel=KERNEL, split_sha256=t.SPLITS[tag])
    require(ref['solver'] == 'SVD-dgesdd+eigh' and
            all(ref['config'][k] == v for k, v in job.items() if k not in ('q', 'gamma')), f'Mismatched reference: {tag}')
    for key in ('n_train', 'n_test'):
        job[key] = ref['config'][key]
    data = t.inputs(job)  # verify original split hash and all finite values
    if (ref['config']['q'], ref['config']['gamma']) != (q, gamma):
        print('  Table 9 has a different q or gamma. Skipping the SVD comparison.')
        return job, data, None
    svd_pred = np.asarray(ref['predictions']['MaxST'])
    require(svd_pred.shape == data[3].shape and
            abs(t.macro(data[3], svd_pred) - ref['scores']['MaxST']) < 1e-10,
            f'Invalid SVD reference: {tag}')
    return job, data, svd_pred


def fit_one(job, data):
    X, y, test, truth = data
    model = CholeskySpectral(n_components=job['q'], gamma=job['gamma'], kernel=KERNEL)
    try:
        start = perf_counter()
        model.fit(X, y)
        fitted = perf_counter()
        # Same nearest-centroid rule as SpectralNFST.predict(), with a finite check.
        distances = model.component_distances(test)
        safe_numeric(np.isfinite(distances).all(), 'non-finite distances')
        pred = model.component_labels_[distances.argmin(axis=1)]
        end = perf_counter()
    except np.linalg.LinAlgError as exc:
        return dict(job=job, status='FAILED', reason=str(exc), solver='Cholesky attempt')
    return dict(job=job, status='OK', reason='', solver=model.solver_,
                fit_s=fitted-start, predict_s=end-fitted, predictions=pred.tolist())


def score(job, record, truth, svd_pred):
    require(record['job'] == job, 'Checkpoint configuration mismatch')
    row = dict(**job, solver=record['solver'], status=record['status'], reason=record['reason'])
    row.update({k: None for k in KEYS})
    row['svd_f1_pct'] = t.macro(truth, svd_pred) if svd_pred is not None else None
    if row['status'] != 'OK':
        require(row['status'] in ('FAILED', 'PENDING'), 'Unrecognized status')
        return row
    require(row['solver'] in ('Cholesky-QR', 'Cholesky-Householder-eigh'),
            'Unexpected solver in checkpoint')
    pred = np.asarray(record['predictions'])
    require(pred.shape == truth.shape and np.isfinite(pred).all(), 'Invalid predictions')
    row.update(macro_f1_pct=t.macro(truth, pred), mcc=float(matthews_corrcoef(truth, pred)),
               accuracy_pct=100*float(accuracy_score(truth, pred)),
               fit_s=record['fit_s'], predict_s=record['predict_s'],
               changed_vs_svd=int(np.count_nonzero(pred != svd_pred)) if svd_pred is not None else None)
    if svd_pred is not None:
        row['delta_f1_pp'] = row['macro_f1_pct'] - row['svd_f1_pct']
    require(all(math.isfinite(row[k]) for k in (KEYS if svd_pred is not None else KEYS[:5])), 'Non-finite score')
    return row


def summarize(folder, rows):
    ok = [r for r in rows if r['status'] == 'OK']
    success = sorted(r['seed'] for r in ok) == list(SEEDS)
    info = dict(dataset=rows[0]['dataset'], q=rows[0]['q'], gamma=rows[0]['gamma'],
                n_ok=len(ok), status='COMPLETE' if success else 'INCOMPLETE',
                solvers=' | '.join(sorted({r['solver'] for r in ok})))
    for k in KEYS:
        available = success and all(r[k] is not None for r in ok)
        if k == 'changed_vs_svd':
            info['total_changed_vs_svd'] = sum(r[k] for r in ok) if available else None
        else:
            info[k] = mean(r[k] for r in ok) if available else None
    t.write_csv(folder / 'by_seed.csv', rows)
    t.write_csv(folder / 'summary.csv', [info])
    return info


def run_dataset(name, retry, validation):
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'run.lock').open('a+b')
    with lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        manifest = t.protocol([])
        manifest.pop('jobs')
        manifest.update(validation=validation, dataset=name, settings=list(CONFIG[name]), kernel=KERNEL, seeds=list(SEEDS),
                        solver='Cholesky only, no SVD fallback', script=hashlib.sha256(
                            Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest())
        path = folder / 'protocol.json'
        if path.exists():
            require(t.read_json(path) == manifest, f'Protocol mismatch: {folder}')
        else:
            require(not any(p.name != 'run.lock' for p in folder.iterdir()),
                    f'Output folder has no protocol: {folder}')
            t.write_json(path, manifest)
        rows = []
        for seed in SEEDS:
            print(f'[{name} seed={seed}]', flush=True)
            job, data, baseline = prepare_seed(name, seed)
            target = folder / f'seed_{seed}.json'
            rec = t.read_json(target)
            fresh = rec is None or (retry and rec['status'] == 'FAILED')
            if fresh:
                gc.collect()
                try:
                    if os.name == 'nt':
                        need = 4 * 8 * job['n_train']**2 / 2**30 + 2
                        free = t.windows_available_commit_gib()
                        if free < need:
                            raise MemoryError(f'Windows commit {free:.1f} GiB free, estimate {need:.1f}')
                    rec = fit_one(job, data)
                except MemoryError as exc:
                    rec = dict(job=job, status='PENDING', reason=str(exc) or 'Out of memory',
                               solver='Cholesky attempt')
            row = score(job, rec, data[3], baseline)
            if fresh and rec['status'] != 'PENDING':
                t.write_json(target, rec)
            rows.append(row)
            if row['status'] == 'OK':
                print('  {solver}: F1={macro_f1_pct:.6f}% MCC={mcc:.6f} ACC={accuracy_pct:.4f}% '
                      'fit={fit_s:.2f}s pred={predict_s:.3f}s changed vs SVD={changed_vs_svd}'.format(**row))
            else:
                print(' ', row['status'], row['reason'], '(no SVD fallback)')
            info = summarize(folder, rows)
            del data, baseline
            gc.collect()
        if info['status'] == 'COMPLETE':
            print('  Mean: F1={macro_f1_pct:.6f}% MCC={mcc:.6f} ACC={accuracy_pct:.4f}% '
                  'fit={fit_s:.2f}s pred={predict_s:.3f}s SVD F1={svd_f1_pct}'.format(**info))
        else:
            print(f"  INCOMPLETE ({info['n_ok']}/3 OK). No three-seed mean.")
        print(folder / 'summary.csv')
        return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['all', *CONFIG], required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='Verify splits only. No fitting or writing.')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--retry-failed', action='store_true', help='Retry failed numerical checks.')
    args = parser.parse_args()
    names = list(CONFIG) if args.dataset == 'all' else [args.dataset]
    results = []
    with t.threadpool_limits(limits=1):
        for name in names:
            limit, q, g, scaler, poly = CONFIG[name]
            print(f'\n{name} q={q} gamma={g} scaler={scaler} poly={poly}')
            validation = verify_grid(name)
            if args.check:
                for seed in SEEDS:
                    job, data, _ = prepare_seed(name, seed)
                    print('  seed={seed} train={n_train} test={n_test} split OK'.format(**job))
                    del data
            else:
                results.append(run_dataset(name, args.retry_failed, validation))
    if args.check:
        print('All requested inputs verified. No models fitted.')
        return 0
    if args.dataset == 'all':
        t.write_csv(OUT / 'summary_all.csv', results)
        print(OUT / 'summary_all.csv')
    return 0 if all(v['status'] == 'COMPLETE' for v in results) else 2


if __name__ == '__main__':
    raise SystemExit(main())
