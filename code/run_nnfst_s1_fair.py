"""Tune nNFST on each 1K validation split, then evaluate its selected configuration."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
import sys

from run_s1_fair import (
    DATASETS, FEATURES, GAMMAS, GIB, KERNEL, LIMIT, METRICS, SCALERS, SEEDS, TUNING_LIMIT,
    VALIDATION_FRACTION, configure, dataset_key, fit_and_score, protocol_stamp,
    read_json, windows_available_commit_gib, write_csv, write_json,
)


R_VALUES = (5, 10, 15, 20, 30)
RELATIVE_TOL = 1e-9
MODEL = 'nNFST'
# These two revisions differ only in when fit() releases temporary arrays.
PREVIOUS_MODEL_SHA256 = '7f4e8a5c7d9b321bb91f78290ec5708709ff3ce6b080fe93eb609467a499bafc'
LOW_MEMORY_MODEL_SHA256 = '2e06c126422409c6b282d7a2df9855735a3ec135cfd14729ded033f710ad1185'


def validation_config(dataset, seed, scaler, feature, gamma, r):
    return {
        'dataset': dataset_key(dataset), 'seed': seed, 'scaler': scaler,
        'poly': feature, 'gamma': gamma, 'r': r, 'kernel': KERNEL,
        'relative_tol': RELATIVE_TOL, 'val_frac': VALIDATION_FRACTION,
        'tune_max_train': TUNING_LIMIT,
    }


def cache_paths(out, previous, legacy, phase, config):
    from nnfst_competitor16_pipeline import canonical_tag

    tag = canonical_tag(config)
    dataset = config['dataset']
    legacy_stage = {'validation': 'tuning_jobs', 'test': 'fulltrain_jobs'}[phase]
    checkpoint = Path('checkpoints') / phase / dataset / f'{tag}.json'
    return (out / checkpoint, previous / checkpoint if previous is not None else None,
            legacy / legacy_stage / dataset / f'{tag}.csv' if legacy else None)


def load_result(path, previous, archived, phase, config):
    for candidate in (path, previous):
        if candidate is None or (saved := read_json(candidate)) is None:
            continue
        if any(saved.get(key) != value for key, value in config.items()):
            raise ValueError(f'Checkpoint configuration mismatch: {candidate}')
        if candidate == previous:
            return {**saved, 'source': f'reused_prior_{phase}'}
        return saved
    if archived is None or not archived.is_file():
        return None

    from nnfst_competitor16_pipeline import IMPLEMENTATION_ID

    with archived.open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    if len(rows) != 1 or rows[0].get('Kernel_Implementation') != IMPLEMENTATION_ID:
        return None
    row = rows[0]
    expected = {
        'Data Type': config['dataset'], 'Seed': config['seed'], 'SCALER': config['scaler'],
        'Poly': config['poly'], 'Gamma': config['gamma'], 'r': config['r'],
        'Kernel': config['kernel'], 'Relative_Tol': config['relative_tol'],
    }
    if phase == 'validation':
        expected.update(Validation_Fraction=config['val_frac'], Tuning_Limit=config['tune_max_train'],
                        Selection_Set='INNER_VALIDATION_NOT_TEST')
    else:
        expected.update(Run_Type='FULL_TRAIN', Protocol='closed_set')
    if any(key not in row or type(value)(row[key]) != value for key, value in expected.items()):
        return None
    scores = {'mcc': float(row['MCC']), 'macro_f1': float(row['F1 Macro']),
              'accuracy': float(row['ACC'])}
    if not all(isfinite(score) for score in scores.values()):
        return None
    if phase == 'validation':
        counts = {'outer_train_rows': int(row['Outer_Train_Rows']),
                  'n_train': int(row['Train_Used_Tuning']), 'n_eval': int(row['Validation_Rows'])}
        fit_seconds = float(row['Fit_Seconds'])
        predict_seconds = None
    else:
        if int(row['N_Train_Original']) != int(row['N_Train_Used']):
            return None
        counts = {'n_train': int(row['N_Train_Used']), 'n_eval': int(row['N_Test'])}
        fit_seconds = float(row['Training time'])
        predict_seconds = float(row['Test time'])
    return {**config, **counts, **scores, 'fit_seconds': fit_seconds,
            'predict_seconds': predict_seconds, 'source': f'reused_{phase}'}


def validation_configs(dataset, seed, scalers, r_values, gammas):
    return [validation_config(dataset, seed, scaler, feature, gamma, r)
            for scaler, feature, gamma, r in product(scalers, FEATURES, gammas, r_values)]


def score(config, arrays):
    from nnfst_paper import NNFSTPaper

    model = NNFSTPaper(r=config['r'], gamma=config['gamma'], kernel=config['kernel'],
                       relative_tol=config['relative_tol'], max_eigensize=0)
    metrics, fit_seconds, predict_seconds = fit_and_score(model, arrays)
    return {'n_train': len(arrays[1]), 'n_eval': len(arrays[3]), **metrics,
            'fit_seconds': fit_seconds, 'predict_seconds': predict_seconds}


def validate_fold(out, previous, legacy, dataset, seed, configs):
    from nnfst_competitor16_pipeline import load_nested_inner

    prepared_for = None
    for config in configs:
        path, prior, archived = cache_paths(out, previous, legacy, 'validation', config)
        if load_result(path, prior, archived, 'validation', config) is not None:
            continue
        key = (config['scaler'], config['poly'])
        if key != prepared_for:
            arrays = load_nested_inner(dataset, LIMIT, *key, seed, VALIDATION_FRACTION, TUNING_LIMIT)
            prepared_for = key
        result = {**config, 'outer_train_rows': arrays[5], **score(config, arrays[:4]),
                  'source': 'new_validation'}
        write_json(path, result)
    return dataset_key(dataset), seed, len(configs)


def validation_results(out, previous, legacy, configs):
    return [result for config in configs
            if (result := load_result(*cache_paths(out, previous, legacy, 'validation', config),
                                      'validation', config)) is not None]


def select_best(rows, scalers):
    return min(rows, key=lambda row: (-row['mcc'], scalers.index(row['scaler']),
                                      row['poly'], row['r'], row['gamma']))


def test_config(selected):
    return {key: selected[key] for key in
            ('dataset', 'seed', 'scaler', 'poly', 'gamma', 'r', 'kernel', 'relative_tol')}


def run_tests(out, previous, legacy, selections, allow_paging, model_sha256):
    import psutil
    from run_nnfst_paper import load_prepared

    results = []
    pending = 0
    # Includes dense eigensolver workspace, even when fit releases dead inputs early.
    square_buffers = 8 if model_sha256 == LOW_MEMORY_MODEL_SHA256 else 12
    for dataset, selected in sorted(selections, key=lambda item: item[1]['outer_train_rows']):
        config = test_config(selected)
        path, prior, archived = cache_paths(out, previous, legacy, 'test', config)
        row = load_result(path, prior, archived, 'test', config)
        label = f"{config['dataset']} seed={config['seed']} scaler={config['scaler']}"
        if row is None:
            print(f'[PREP TEST] {label}', flush=True)
            arrays = load_prepared(dataset, LIMIT, config['scaler'], config['poly'], config['seed'])
            n_train = len(arrays[1])
            memory = (windows_available_commit_gib() if allow_paging
                      else psutil.virtual_memory().available / GIB)
            resource = 'Windows commit' if allow_paging else 'RAM'
            required = 0.4 + square_buffers * 8 * n_train ** 2 / GIB + (2.0 if allow_paging else 0.5)
            if required > memory:
                print(f'[PENDING RAM] {label}: about {required:.1f} GiB {resource} required, '
                      f'{memory:.1f} GiB available.', flush=True)
                pending += 1
                continue
            print(f'[START TEST] {label} n_train={n_train}', flush=True)
            row = {**config, **score(config, arrays), 'source': 'new_test'}
            write_json(path, row)
        print(f"[TEST] {label} MCC={row['mcc']:.4f} ACC={row['accuracy']:.2f}% ({row['source']})",
              flush=True)
        results.append({**row, 'model': MODEL, 'validation_mcc': selected['mcc']})
    return sorted(results, key=lambda row: (row['dataset'], row['seed'])), pending


def summarize(results, selections):
    summary = []
    for dataset in dict.fromkeys(dataset for dataset, _ in selections):
        name = dataset_key(dataset)
        expected_seeds = {row['seed'] for _, row in selections if row['dataset'] == name}
        rows = [row for row in results if row['dataset'] == name]
        if {row['seed'] for row in rows} != expected_seeds:
            continue
        item = {'dataset': name, 'model': MODEL, 'n_seeds': len(rows)}
        for metric in METRICS:
            values = [row[metric] for row in rows]
            item[f'{metric}_mean'] = mean(values)
            item[f'{metric}_sample_std'] = stdev(values) if len(values) > 1 else None
        summary.append(item)
    return summary


def same_protocol(saved, current):
    if saved == current:
        return True
    saved_code = saved.get('repo_code', {})
    current_code = current['repo_code']
    model_hashes = {saved_code.get('nnfst_paper.py'), current_code['nnfst_paper.py']}
    if model_hashes != {PREVIOUS_MODEL_SHA256, LOW_MEMORY_MODEL_SHA256}:
        return False
    updated_code = {**saved_code, 'nnfst_paper.py': current_code['nnfst_paper.py']}
    return {**saved, 'repo_code': updated_code} == current


def compatible_previous(path, stamp):
    previous = read_json(path / 'protocol.json')
    if previous is None:
        return None
    previous_scalers = previous.get('nnfst_protocol', {}).get('scalers', [])
    expected = {**stamp, 'nnfst_protocol': {**stamp['nnfst_protocol'], 'scalers': previous_scalers}}
    if same_protocol(previous, expected) and set(SCALERS).issubset(previous_scalers):
        return path
    print(f'Ignoring incompatible checkpoints in {path}.', file=sys.stderr, flush=True)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument('--repo', type=Path, default=Path(r'D:\Research-new\Spectral-NFST'))
    parser.add_argument('--out', type=Path, default=here / 'nnfst_s1_3scalers')
    parser.add_argument('--reuse-from', type=Path, default=here / 'nnfst_s1_4scalers',
                        help='Reuse compatible validation and exact-model test checkpoints from this folder.')
    parser.add_argument('--scalers', nargs='+', choices=SCALERS, default=SCALERS)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument('--r-values', nargs='+', type=int, choices=R_VALUES, default=R_VALUES)
    parser.add_argument('--gammas', nargs='+', type=float, choices=GAMMAS, default=GAMMAS)
    parser.add_argument('--workers', type=int, choices=(1, 2), help='Parallel validation workers only.')
    parser.add_argument('--phase', choices=('validation', 'test'), required=True)
    parser.add_argument('--allow-paging', action='store_true', help='Use Windows commit for serial test fits.')
    parser.add_argument('--no-legacy-cache', action='store_true', help='Fit instead of reusing repo checkpoints.')
    parser.add_argument('--plan', action='store_true', help='Count cached trials without fitting or writing.')
    args = parser.parse_args()
    workers = args.workers or (2 if args.phase == 'validation' else 1)
    if args.phase == 'test' and workers != 1:
        parser.error('Full test fits are serial; use --workers 1.')
    if args.allow_paging and (args.phase != 'test' or sys.platform != 'win32'):
        parser.error('--allow-paging is available for the Windows test phase.')
    if set(args.scalers) != set(SCALERS):
        parser.error(f'Use the same scaler grid as Spectral NFST: {", ".join(SCALERS)}.')

    repo, out = args.repo.resolve(), args.out.resolve()
    legacy = repo / 'results' / 'nnfst_competitor16_reimpl'
    reuse_from = args.reuse_from.resolve()
    if any(out == path or path in out.parents for path in (legacy, reuse_from)):
        parser.error('--out must be separate from the nNFST checkpoint sources.')
    if args.no_legacy_cache:
        legacy = None
    configure(repo)
    scalers = list(SCALERS)
    r_values, gammas = (list(dict.fromkeys(values)) for values in (args.r_values, args.gammas))
    folds = list(product(dict.fromkeys(args.datasets), dict.fromkeys(args.seeds)))
    grids = {fold: validation_configs(*fold, scalers, r_values, gammas) for fold in folds}
    stamp = protocol_stamp(repo)
    del stamp['spectral_protocol']
    model_sha256 = hashlib.sha256((repo / 'code' / 'nnfst_paper.py').read_bytes()).hexdigest()
    stamp['repo_code']['nnfst_paper.py'] = model_sha256
    stamp['nnfst_protocol'] = {
        'version': 1, 'scalers': scalers, 'features': list(FEATURES), 'gammas': gammas, 'r': r_values,
        'kernel': KERNEL, 'validation_fraction': VALIDATION_FRACTION, 'tuning_limit': TUNING_LIMIT,
        'relative_tol': RELATIVE_TOL, 'reuse_legacy': legacy is not None,
    }
    manifest = out / 'protocol.json'
    if not same_protocol(read_json(manifest, stamp), stamp):
        parser.error('Data, code or tuning grid changed. Reuse the same options or choose a fresh --out.')
    previous = compatible_previous(reuse_from, stamp)
    rows = {fold: validation_results(out, previous, legacy, configs) for fold, configs in grids.items()}
    expected = sum(map(len, grids.values()))
    saved = sum(map(len, rows.values()))
    print(f'{len(folds)} folds | workers: {workers} | output: {out}', flush=True)
    print(f'nNFST validation: {expected} trials ({saved} saved or reusable, {expected - saved} pending).', flush=True)
    if args.plan:
        if args.phase == 'test' and saved == expected:
            configs = [test_config(select_best(rows[fold], scalers)) for fold in folds]
            cached = sum(load_result(*cache_paths(out, previous, legacy, 'test', config),
                                     'test', config) is not None for config in configs)
            print(f'nNFST test: {cached} saved or reusable, {len(folds) - cached} pending.', flush=True)
        return 0
    if args.phase == 'test' and saved != expected:
        parser.error('Run --phase validation with the same grid before starting the test phase.')
    write_json(manifest, stamp)

    if args.phase == 'validation' and saved != expected:
        with ProcessPoolExecutor(max_workers=workers, initializer=configure, initargs=(repo,)) as pool:
            jobs = [pool.submit(validate_fold, out, previous, legacy, *fold, grids[fold])
                    for fold in folds if len(rows[fold]) != len(grids[fold])]
            for future in as_completed(jobs):
                dataset, seed, count = future.result()
                print(f'[VAL DONE] {dataset} seed={seed} ({count} trials)', flush=True)
        rows = {fold: validation_results(out, previous, legacy, configs) for fold, configs in grids.items()}

    selected = [(dataset, select_best(rows[dataset, seed], scalers)) for dataset, seed in folds]
    write_csv(out / 'validation_runs.csv', [row for fold in folds for row in rows[fold]])
    write_csv(out / 'selected_on_validation.csv', [row for _, row in selected])
    if args.phase == 'validation':
        print(f"Validation complete. See {out / 'selected_on_validation.csv'}.", flush=True)
        return 0

    results, pending = run_tests(out, previous, legacy, selected, args.allow_paging, model_sha256)
    write_csv(out / 'test_runs.csv', results)
    write_csv(out / 'summary.csv', summarize(results, selected))
    if pending:
        print(f'{pending} test fits pending due to memory. Resume with the same options.', file=sys.stderr)
        return 2
    print(f"Complete. See {out / 'summary.csv'}.", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
