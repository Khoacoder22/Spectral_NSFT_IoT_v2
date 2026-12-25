"""Recheck CIC-IoT2023 S1 with the original, in-memory SpectralNFST only."""
import argparse
import gc
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

ROOT = Path.cwd()
if not (ROOT / 'code/run_table9_svd.py').is_file():
    raise SystemExit(r'Start in D:\Research-new\Spectral-NFST')
sys.path.insert(0, str(ROOT / 'code'))
# Use the same data preparation and split checks. Never call Table 9's solve().
import run_table9_svd as s
from cpai.models import SpectralNFST
from sklearn.metrics import accuracy_score, matthews_corrcoef

DS = 'CIC_IoT2023_1000'
T7 = s.RES / 'table7_spectral_local5_shared90_fast/test_runs.csv'
T9 = s.RES / 'table9_s1_svd_nbaiot_q5'
OUT = s.RES / 'table7_cic_original_svd_q3_g0072'
PARAMS = dict(n_components=3, gamma=0.072, kernel='l05_exponential_kernel')
SEEDS = (44, 42, 43)


def prepare_all():
    rows = [r for r in s.read_csv(T7) if r['dataset'] == DS and r['model'] == 'Spectral NFST']
    if sorted(int(r['seed']) for r in rows) != [42, 43, 44]:
        raise ValueError('Missing or duplicate Table 7 rows')
    prepared = {}
    for seed in SEEDS:
        r, = [v for v in rows if int(v['seed']) == seed]
        rec = s.read_json(T9 / 'runs' / f'{DS}_{seed}.json')
        cfg = rec['config']
        expected = dict(dataset=DS, seed=seed, q=3, gamma=0.072, kernel=PARAMS['kernel'],
                        scaler='QuantileTransformer', poly=-1, n_train=7640, n_test=2000,
                        split_sha256=s.SPLITS[f'{DS}_{seed}'])
        if (any(cfg[k] != v for k, v in expected.items()) or json.loads(r['params']) != PARAMS
                or r['scaler'] != cfg['scaler'] or int(r['poly']) != -1
                or (int(r['n_train']), int(r['n_eval'])) != (7640, 2000)
                or r['solver'] != 'Cholesky-QR' or rec['solver'] != 'SVD-dgesdd+eigh'
                or abs(float(r['macro_f1']) - cfg['table7_f1']) > 1e-10):
            raise ValueError(f'Settings differ for seed {seed}')
        arrays = s.inputs(cfg)  # checks all four arrays, their lengths and their SHA-256
        old = s.np.asarray(rec['predictions']['MaxST'])
        if abs(s.macro(arrays[3], old) - rec['scores']['MaxST']) > 1e-10:
            raise ValueError(f'Invalid reference predictions for seed {seed}')
        prepared[seed] = (cfg, arrays, old)
        print(f'Checked seed {seed}: train=7640 test=2000, q=3 gamma=0.072, split OK')
    return prepared


def run(data):
    protocol = s.protocol([data[i][0] for i in SEEDS])
    protocol['solver'] = 'cpai.models.SpectralNFST.fit (in-memory SVD + eigh)'
    protocol['script'] = hashlib.sha256(Path(__file__).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    path = OUT / 'protocol.json'
    if path.exists():
        if s.read_json(path) != protocol:
            raise ValueError('Existing run has a different protocol. Preserve it and use a new OUT.')
    elif any(p.name != 'run.lock' for p in OUT.iterdir()):
        raise ValueError('Unexpected files without a protocol in the output directory')
    else:
        s.write_json(path, protocol)

    rows = []
    for seed in SEEDS:
        cfg, (X, y, T, z), old = data[seed]
        target = OUT / f'seed_{seed}.json'
        if target.exists():
            rec = s.read_json(target)
            if rec['config'] != cfg:
                raise ValueError(f'Seed {seed}: incompatible checkpoint')
            print(f'Seed {seed}: reusing completed in-memory SVD run')
        else:
            print(f'Seed {seed}: fitting original SpectralNFST, one thread. Please wait...')
            model = SpectralNFST(**PARAMS)
            start = perf_counter()
            model.fit(X, y)
            fitted = perf_counter()
            pred = model.predict(T)
            finished = perf_counter()
            rec = dict(config=cfg, fit_seconds=fitted-start, predict_seconds=finished-fitted,
                       predictions=pred.tolist())
            del model
            gc.collect()
        pred = s.np.asarray(rec['predictions'])
        if pred.shape != z.shape or not s.np.isin(pred, s.np.unique(y)).all():
            raise ValueError('Invalid predictions')
        f1 = s.macro(z, pred)
        f9 = s.macro(z, old)
        row = dict(dataset=DS, seed=seed, q=3, gamma=0.072, macro_f1=f1,
                   mcc=float(matthews_corrcoef(z, pred)), accuracy=100*float(accuracy_score(z, pred)),
                   fit_seconds=rec['fit_seconds'], predict_seconds=rec['predict_seconds'],
                   table7_f1=cfg['table7_f1'], table9_f1=f9,
                   delta_vs_table7_pp=f1-cfg['table7_f1'], delta_vs_table9_pp=f1-f9,
                   differing_predictions_vs_table9=int(s.np.count_nonzero(pred != old)))
        if not all(math.isfinite(v) for k, v in row.items() if k != 'dataset'):
            raise ValueError('Invalid score or time')
        if not target.exists():
            s.write_json(target, rec)
        rows.append(row)
        s.write_csv(OUT / 'by_seed.csv', sorted(rows, key=lambda x: x['seed']))
        print(f"Seed {seed}: F1={f1:.8f}% | Table 7={row['table7_f1']:.8f}% | Table 9={f9:.8f}%")
    keys = ('macro_f1','mcc','accuracy','fit_seconds','predict_seconds','table7_f1','table9_f1',
            'delta_vs_table7_pp','delta_vs_table9_pp')
    avg = {k: mean(r[k] for r in rows) for k in keys}
    s.write_csv(OUT / 'summary.csv', [dict(dataset=DS, n_seeds=3, q=3, gamma=0.072, **avg)])
    print("Mean F1={macro_f1:.6f}% MCC={mcc:.6f} ACC={accuracy:.6f}% "
          "Fit={fit_seconds:.3f}s Pred={predict_seconds:.3f}s".format(**avg))
    print("Table 7={table7_f1:.6f}% | Table 9={table9_f1:.6f}%".format(**avg))
    print(OUT / 'summary.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--run', action='store_true')
    args = parser.parse_args()
    with s.threadpool_limits(limits=1):
        data = prepare_all()
        if os.name == 'nt':
            print(f'Available Windows commit: {s.windows_available_commit_gib():.2f} GiB')
        if args.check:
            print('Check complete. No training or output writes.')
            return
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / 'run.lock').open('a+b') as lock:
            if os.name == 'nt':
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            run(data)


if __name__ == '__main__':
    main()
