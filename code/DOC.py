from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1] if HERE.parent.name == "code" else Path.cwd()
CODE = ROOT / "code"
if not (CODE / "run_table8_knfst_nnfst_s2.py").is_file():
    raise SystemExit("Copy this file to the code directory of Spectral-NFST.")
sys.path.insert(0, str(CODE))
sys.dont_write_bytecode = True
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
from filelock import FileLock, Timeout
from scipy.special import expit
from sklearn.metrics import f1_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from torch import nn

from cpai.datasets import _DATASET_FILES, load_dataset
from run_nnfst_paper import sample_training
from run_s1_fair import read_json, write_csv, write_json
from run_table7_s1_equal_tuning import prepare
from run_table8_knfst_nnfst_s2 import (
    BENIGN_LABELS, DATASETS, SEEDS, TARGET_FPR, metrics_at_calibrated_threshold,
)
from spectral_nfst_experiments import _prepare_multinovelty_data


MODEL = "DOC-CNN"
METRICS = ("AUROC", "OS_F1", "NDR", "KRR")
KERNEL, CHANNELS, HIDDEN = 20, 10, 500
REFERENCE = dict(scaler="StandardScaler", lr=0.0001, batch=20)
EPOCHS = 20
DOC_CUTOFF = 0.8
CLUSTER_RADIUS = 1.0

# The grid is an S2 extension. The reference setting is always candidate zero.
SCALERS = ("StandardScaler", "QuantileTransformer", "RobustScaler")
LEARNING_RATES = (0.00005, 0.0001, 0.0003, 0.0005, 0.001)
BATCH_SIZES = (20, 32, 64, 96, 128, 256)
PATIENCE = 5
EDGE = "Edge_IIoTset"
FAMILIES = (
    ("Backdoor", "Password", "Ransomware"),
    ("DDoS_HTTP", "DDoS_ICMP", "DDoS_TCP", "DDoS_UDP"),
    ("Fingerprinting", "Port_Scanning", "Vulnerability_scanner"),
    ("MITM",),
    ("SQL_injection", "Uploading", "XSS"),
)


def candidates():
    grid = [dict(scaler=s, lr=lr, batch=b)
            for s, lr, b in product(SCALERS, LEARNING_RATES, BATCH_SIZES)]
    grid.remove(REFERENCE)
    order = np.random.default_rng(42).permutation(len(grid))
    return [REFERENCE.copy()] + [grid[i] for i in order]


class AdaptableDOC(nn.Module):
    def __init__(self, length, n_classes, in_channels=1):
        super().__init__()
        if length < KERNEL + 1:
            raise ValueError(f"Valid convolution and pooling require at least {KERNEL + 1} features, got {length}.")
        self.conv = nn.Conv1d(in_channels, CHANNELS, KERNEL, stride=1, padding=0, bias=False)
        self.pool = nn.MaxPool1d(2, stride=1)
        self.fc = nn.Linear((length - KERNEL) * CHANNELS, HIDDEN)
        self.activation = nn.ReLU6()
        self.head = nn.Linear(HIDDEN, n_classes)
        # Match the TensorFlow convolution and dense initializers.
        nn.init.normal_(self.conv.weight, mean=0.0, std=1.0)
        for layer in (self.fc, self.head):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        # S2 has shape [batch, features].
        x = x.unsqueeze(1) if x.ndim == 2 else x.transpose(1, 2)
        x = self.pool(self.conv(x))
        x = x.transpose(1, 2).flatten(1)
        return self.head(self.activation(self.fc(x)))


def features(x):
    tensor = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)
    if not torch.isfinite(tensor).all():
        raise ValueError("Features must be finite after conversion to float32.")
    return tensor


@torch.no_grad()
def predict_logits(net, x):
    net.eval()
    logits = torch.cat([net(batch) for batch in features(x).split(512)])
    if not torch.isfinite(logits).all():
        raise FloatingPointError("DOC produced non-finite logits.")
    return logits.numpy().astype(np.float64)


def train_doc(x, y, cfg, seed, epochs, validation=None):
    """Use the full epoch budget for refitting. Early stopping applies only to tuning."""
    classes = np.unique(y)
    if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Expected consecutive known-class IDs starting at zero.")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net = AdaptableDOC(x.shape[1], len(classes))
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    # BCEWithLogitsLoss combines the independent sigmoids and binary log losses.
    objective = nn.BCEWithLogitsLoss(reduction="sum")
    inputs = features(x)
    targets = nn.functional.one_hot(torch.as_tensor(y, dtype=torch.long), len(classes)).float()
    if validation is not None:
        valid, labels = validation
        val_x = features(valid)
        val_y = nn.functional.one_hot(torch.as_tensor(labels, dtype=torch.long), len(classes)).float()
    best_loss, best_epoch, best_pred = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        net.train()
        for idx in torch.randperm(len(y), generator=generator).split(cfg["batch"]):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(net(inputs[idx]), targets[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Training loss is non-finite for {cfg}.")
            loss.backward()
            optimizer.step()
        if validation is None:
            continue
        net.eval()
        with torch.no_grad():
            logits = torch.cat([net(batch) for batch in val_x.split(512)])
            val_loss = objective(logits, val_y).item() / val_y.numel()
        if not np.isfinite(val_loss):
            raise FloatingPointError(f"Validation loss is non-finite for {cfg}.")
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_pred = logits.argmax(dim=1).numpy()
        elif epoch - best_epoch >= PATIENCE:
            break
    if validation is None:
        return net.eval()
    return best_epoch, best_loss, best_pred


def doc_scores(logits):
    """Compute predictions, confidence and the continuous S2 novelty score."""
    pred = logits.argmax(axis=1)
    top = logits[np.arange(len(logits)), pred]
    # sigmoid(-z) evaluates 1 - sigmoid(z) accurately for large positive z.
    return pred, expit(top), expit(-top)


def evaluate(cal_score, pred, confidence, score, truth):
    """Use the same predictions and scores at two distinct operating points."""
    auc, os_f1, threshold = metrics_at_calibrated_threshold(truth, score, pred, cal_score)
    unknown = truth == -1
    rejected = score > threshold
    native = confidence < DOC_CUTOFF
    return dict(
        AUROC=auc, OS_F1=os_f1, threshold=threshold,
        NDR=100 * float(rejected[unknown].mean()),
        KRR=100 * float(rejected[~unknown].mean()),
        rejected_known=int(rejected[~unknown].sum()),
        rejected_unknown=int(rejected[unknown].sum()),
        cal_reject_pct=100 * float((cal_score > threshold).mean()),
        cal_ties=int((cal_score == threshold).sum()),
        native_confidence_cutoff=DOC_CUTOFF,
        native_OS_F1=100 * float(f1_score(truth, np.where(native, -1, pred),
                                          average="macro", zero_division=0)),
        native_NDR=100 * float(native[unknown].mean()),
        native_KRR=100 * float(native[~unknown].mean()),
    )


def training_indices(y, seed, holdout=()):
    """Reconstruct training indices using the same split order as _prepare_multinovelty_data."""
    train, _ = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=seed)
    if holdout:
        train = train[~np.isin(y[train], holdout)]
        train, _ = train_test_split(train, test_size=.2, stratify=y[train], random_state=seed)
    return train


def validation_arrays(pool, seed, scaler, cap):
    x = pool.iloc[:, :-1].to_numpy(dtype=np.float64)
    y = pool["Label"].to_numpy()
    raw = train_test_split(x, y, test_size=.2, stratify=y, random_state=seed + 101_101)
    x_fit, x_val, y_fit, y_val = raw
    x_fit, y_fit, x_val, y_val = prepare(
        (x_fit, y_fit, x_val, y_val), scaler, -1, seed, validation=False
    )
    x_fit, y_fit = sample_training(x_fit, y_fit, cap, seed + 303_303)
    return x_fit, y_fit, x_val, y_val


def prepare_s2(frame, dataset, held, scaler, seed):
    # Set poly=-1 to skip the linear dependency removal step used by kernel models.
    arrays = _prepare_multinovelty_data(frame, dataset, held, -1, None, scaler, seed)
    x, y, cal, test, truth, encoder = arrays
    if set(encoder.classes_).intersection(held) or len(np.unique(y)) != len(encoder.classes_):
        raise ValueError(f"Inconsistent set of known classes for {dataset}, {held}, {seed}")
    if not np.any(truth == -1) or not np.any(truth != -1):
        raise ValueError(f"The test set must contain both known and unknown samples for {dataset}, {held}")
    return arrays


def sd(values):
    return stdev(values) if len(values) > 1 else 0.0


def select_config(pool, dataset, seeds, grid, args, folder):
    """Rank by highest mean MCC, breaking ties by lower standard deviation and then by grid order."""
    cap = 3200 if dataset in (EDGE, "5G_NIDD") else 800
    trials = []
    for seed in seeds:
        cached = folder / f"validation_{seed}.json"
        records = read_json(cached, [])
        arrays = {}
        for index in range(len(records), len(grid)):
            cfg = grid[index]
            scaler = cfg["scaler"]
            if scaler not in arrays:
                arrays[scaler] = validation_arrays(pool, seed, scaler, cap)
            x, y, valid, labels = arrays[scaler]
            epoch, loss, pred = train_doc(x, y, cfg, seed, args.epochs, (valid, labels))
            records.append(dict(seed=seed, index=index, **cfg, best_epoch=epoch, val_bce=loss,
                                mcc=float(matthews_corrcoef(labels, pred)),
                                n_train=len(y), n_eval=len(labels)))
            if len(records) % 10 == 0 or len(records) == len(grid):
                write_json(cached, records)
                print(f"  {dataset} seed={seed} | validation {len(records)}/{len(grid)}", flush=True)
        trials.append(records)
    ranked = []
    for index, cfg in enumerate(grid):
        scores = [fold[index]["mcc"] for fold in trials]
        epochs = [fold[index]["best_epoch"] for fold in trials]
        ranked.append(dict(index=index, **cfg, epochs=round(median(epochs)),
                           val_mcc_mean=mean(scores), val_mcc_sd=sd(scores)))
    best = min(ranked, key=lambda row: (-row["val_mcc_mean"], row["val_mcc_sd"], row["index"]))
    return best, [row for fold in trials for row in fold]


def online_clusters(probabilities):
    """Reproduce the radius and midpoint update in Adaptable-IDS/clustering.py."""
    centers = np.empty_like(probabilities)
    membership = np.empty(len(probabilities), dtype=int)
    count = 0
    for i, vector in enumerate(probabilities):
        if count:
            distances = np.linalg.norm(centers[:count] - vector, axis=1)
            nearest = int(distances.argmin())
            if distances[nearest] < CLUSTER_RADIUS:
                centers[nearest] = (centers[nearest] + vector) / 2.0
                membership[i] = nearest
                continue
        centers[count] = vector
        membership[i] = count
        count += 1
    return membership, centers[:count]


def post_train(net, x, y, cfg, seed, epochs):
    """Fit training centroids once. Use the authors' unsquared L2 loss from model.py."""
    probabilities = expit(predict_logits(net, x))
    cluster, centers = online_clusters(probabilities)
    # Each class uses the cluster with the most training examples of that class.
    counts = np.zeros((probabilities.shape[1], len(centers)), dtype=int)
    np.add.at(counts, (y, cluster), 1)
    targets = features(centers[counts.argmax(axis=1)[y]])
    inputs = features(x)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    net.train()
    for _ in range(epochs):
        for idx in torch.randperm(len(y), generator=generator).split(cfg["batch"]):
            optimizer.zero_grad(set_to_none=True)
            diff = net(inputs[idx]).sigmoid() - targets[idx]
            loss = torch.linalg.vector_norm(diff, dim=1).sum()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite post-training loss.")
            loss.backward()
            optimizer.step()
    net.eval()
    return len(centers)


def rejection_clusters(logits, confidence, score, threshold, encoder, path):
    """Cluster rejected rows separately under each rule, without using test labels."""
    probabilities = expit(logits)
    report = {}
    for rule, mask in (("native", confidence < DOC_CUTOFF), ("s2", score > threshold)):
        cluster, centers = online_clusters(probabilities[mask])
        report[rule] = {
            "class_order": encoder.classes_.tolist(),
            "centroids": centers.tolist(),
            "test_positions": np.flatnonzero(mask).tolist(),
            "cluster_ids": cluster.tolist(),
        }
    write_json(path, report)
    return len(report["native"]["centroids"]), len(report["s2"]["centroids"])


def run_fold(frame, dataset, held, seed, cfg, args, folder, task_id):
    """Keep base and post-training results separate. Fit thresholds on known calibration data."""
    x, y, cal, test, truth, encoder = prepare_s2(frame, dataset, held, cfg["scaler"], seed)
    start = perf_counter()
    net = train_doc(x, y, cfg, seed, cfg["epochs"])
    fit_seconds = perf_counter() - start
    rows = []
    for stage in (["base", "post"] if args.post_epochs else ["base"]):
        post_seconds, train_clusters = 0.0, None
        if stage == "post":
            start = perf_counter()
            train_clusters = post_train(net, x, y, cfg, seed, args.post_epochs)
            post_seconds = perf_counter() - start
        start = perf_counter()
        _, _, cal_score = doc_scores(predict_logits(net, cal))
        calibration_seconds = perf_counter() - start
        start = perf_counter()
        test_logits = predict_logits(net, test)
        pred, confidence, score = doc_scores(test_logits)
        predict_seconds = perf_counter() - start
        metrics = evaluate(cal_score, pred, confidence, score, truth)
        n_native, n_s2 = None, None
        if args.post_epochs:
            # These diagnostic clusters are never passed to training or tuning.
            n_native, n_s2 = rejection_clusters(
                test_logits, confidence, score, metrics["threshold"], encoder,
                folder / f"clusters_{task_id}_{stage}.json",
            )
        rows.append(dict(
            **cfg, model=MODEL if stage == "base" else MODEL + "-Post",
            stage=stage, post_epochs=args.post_epochs if stage == "post" else 0,
            kernel=KERNEL, channels=CHANNELS, hidden=HIDDEN, n_classes=len(encoder.classes_),
            poly=-1, n_train=len(y), n_features=x.shape[1], n_cal=len(cal), n_test=len(test),
            n_unknown=int((truth == -1).sum()), n_known=int((truth != -1).sum()),
            target_krr_pct=100 * TARGET_FPR, fit_seconds=fit_seconds, post_seconds=post_seconds,
            calibration_seconds=calibration_seconds, predict_seconds=predict_seconds,
            train_clusters=train_clusters, native_rejected_clusters=n_native, s2_rejected_clusters=n_s2,
            **metrics,
        ))
    return rows


def tasks(frame, dataset, protocol):
    if protocol != "family":
        for label in sorted(set(frame["Label"]) - BENIGN_LABELS):
            yield "class", (label,)
    if dataset == EDGE and protocol != "class":
        for family in FAMILIES:
            yield "family", family


def summarize(rows, native=False):
    """Average over holdouts within each seed, then report the mean and sample SD."""
    by_seed, summary = [], []
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"], row["protocol"], row["model"]].append(row)
    # AUROC always uses the same continuous score and is independent of the cutoff.
    fields = {k: ("native_" + k if native and k != "AUROC" else k) for k in METRICS}
    for (name, protocol, model), group in grouped.items():
        label = dict(dataset=name, protocol=protocol, model=model)
        seed_rows = []
        for seed in sorted({r["seed"] for r in group}):
            runs = [r for r in group if r["seed"] == seed]
            scores = {k: mean(r[field] for r in runs) for k, field in fields.items()}
            seed_rows.append(dict(**label, seed=seed, n_holdouts=len(runs), **scores))
        by_seed.extend(seed_rows)
        result = dict(**label, n_seeds=len(seed_rows), n_runs=len(group))
        for k in METRICS:
            values = [r[k] for r in seed_rows]
            result[k + "_mean"] = mean(values)
            result[k + "_sd"] = sd(values) if len(values) > 1 else None
        summary.append(result)
    return by_seed, summary


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_protocol(args, grid, plan):
    """Prevent accidental mixing of checkpoints from different experiments."""
    sources = ("run_table8_knfst_nnfst_s2.py", "spectral_nfst_experiments.py",
               "cpai/datasets.py", "cpai/preprocessing.py", "run_nnfst_paper.py",
               "run_table7_s1_equal_tuning.py", "run_s1_fair.py")
    stamp = dict(
        runner=file_hash(HERE), grid=grid, epochs=args.epochs, post_epochs=args.post_epochs,
        architecture=dict(kernel=KERNEL, channels=CHANNELS, hidden=HIDDEN, input_channels=1),
        native_confidence_cutoff=DOC_CUTOFF, target_fpr=TARGET_FPR,
        seeds=args.seeds, datasets=args.datasets, protocol=args.protocol, selection=args.selection,
        families=[list(f) for f in FAMILIES],
        versions=[str(torch.__version__), np.__version__, scipy.__version__, sklearn.__version__, pd.__version__],
        sources={name: file_hash(CODE / name) for name in sources},
        data={name: file_hash(ROOT / "data" / _DATASET_FILES[name, limit])
              for name, (limit, _, _) in plan.items()},
        columns={name: frame.columns[:-1].tolist() for name, (_, frame, _) in plan.items()},
    )
    manifest = args.out / "protocol.json"
    if args.out.exists() and any(args.out.iterdir()) and read_json(manifest) != stamp:
        raise SystemExit("The output directory contains a different experiment. Choose a new --out.")
    write_json(manifest, stamp)


def run(args, grid):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan = {}
    n_fits = 0
    for dataset in args.datasets:
        limit = 2000 if dataset in ("IoTID20", "ToN_IoT") else 1000
        frame, _ = load_dataset(dataset, limit=limit)
        folds = list(tasks(frame, dataset, args.protocol))
        if not folds or frame.columns[-1] != "Label":
            raise ValueError(f"Check the label column and available holdouts for {dataset}.")
        if frame.shape[1] - 1 <= KERNEL:
            raise ValueError(f"{dataset} requires at least {KERNEL + 1} feature columns.")
        plan[dataset] = (limit, frame, folds)
        n_fits += len({held for _, held in folds}) * len(args.seeds)
        print(f"{dataset}_{limit}: {frame.shape[1]-1} features, {len(folds)} holdouts x {len(args.seeds)} seeds")
    total = sum(len(folds) * len(args.seeds) for _, _, folds in plan.values())
    tuning_groups = {"fixed": 0, "known": n_fits, "s1": len(plan) * len(args.seeds)}
    print(f"{args.selection} | {len(grid)} configs | {tuning_groups[args.selection] * len(grid)} tuning fits"
          f" | {n_fits} final fits | {total} S2 rows per stage | {args.out}", flush=True)
    if args.selection == "s1":
        print("S1 tuning sees all labels, including classes later held out in S2.", flush=True)
    if args.plan:
        return
    check_protocol(args, grid, plan)
    best_rows, validation, results = [], [], []
    completed = 0
    for dataset, (limit, frame, folds) in plan.items():
        name = f"{dataset}_{limit}"
        y = frame["Label"].to_numpy()
        folder = args.out / "checkpoints" / name
        if args.selection == "s1":
            # Exclude the outer test rows of every seed from the shared S1 pool.
            indices = np.arange(len(y))
            for seed in args.seeds:
                indices = np.intersect1d(indices, training_indices(y, seed))
            shared_pool = frame.iloc[indices]
        selected = {}
        for protocol, held in folds:
            label = "+".join(held)
            for seed in args.seeds:
                # MITM belongs to both protocols. The identical split needs only one fit.
                task_id = hashlib.sha256(json.dumps([held, seed]).encode()).hexdigest()[:20]
                key = task_id if args.selection == "known" else args.selection
                if key not in selected:
                    if args.selection == "fixed":
                        best = dict(index=0, **REFERENCE, epochs=args.epochs,
                                    val_mcc_mean=None, val_mcc_sd=None)
                        trials = []
                    else:
                        if args.selection == "known":
                            pool = frame.iloc[training_indices(y, seed, held)]
                            if pool["Label"].isin(held).any():
                                raise RuntimeError("Held-out labels entered the tuning pool.")
                            tuning_seeds = [seed]
                        else:
                            pool, tuning_seeds = shared_pool, args.seeds
                        best, trials = select_config(pool, dataset, tuning_seeds, grid, args, folder / key)
                    selected[key] = best
                    scope = dict(dataset=name, model=MODEL, selection=args.selection,
                                 held_out=label if args.selection == "known" else "",
                                 outer_seed=seed if args.selection == "known" else "")
                    best_rows.append(dict(**scope, **best))
                    validation.extend(dict(**scope, **row) for row in trials)
                    write_csv(args.out / "best_params.csv", best_rows)
                    print(f"[CONFIG] {name} {key} {best}", flush=True)
                checkpoint = folder / f"test_{task_id}.json"
                stages = read_json(checkpoint)
                if stages is None:
                    stages = run_fold(frame, dataset, held, seed, selected[key], args, folder, task_id)
                    write_json(checkpoint, stages)
                completed += 1
                for row in stages:
                    results.append(dict(dataset=name, protocol=protocol, held_out=label,
                                        seed=seed, selection=args.selection, task_id=task_id, **row))
                    print(f"[{completed}/{total}] {name} {protocol} {label} seed={seed} {row['stage']} "
                          f"AUROC={row['AUROC']:.2f} OS-F1={row['OS_F1']:.2f} "
                          f"native_OS-F1={row['native_OS_F1']:.2f}", flush=True)
        write_csv(args.out / "validation_runs.csv", validation)
        write_csv(args.out / "test_runs.csv", results)
        for prefix in ("", "native_"):
            by_seed, summary = summarize(results, native=bool(prefix))
            write_csv(args.out / f"{prefix}by_seed.csv", by_seed)
            write_csv(args.out / f"{prefix}summary.csv", summary)
    print(f"Saved {len(results)} evaluations to {args.out}.")


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    grid = candidates()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--protocol", choices=("all", "class", "family"), default="all")
    parser.add_argument("--selection", choices=("fixed", "known", "s1"),
                        help="Default to fixed settings or to known-only tuning when --trials is supplied.")
    parser.add_argument("--trials", type=int, help=f"Number of candidates to tune, up to {len(grid)}.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Epoch budget per fit (default 20).")
    parser.add_argument("--post-epochs", type=int, default=0,
                        help="Add Phase II clustering and post-training. Use 20 for the authors' budget.")
    parser.add_argument("--plan", action="store_true", help="Show the workload without training or writing output.")
    parser.add_argument("--out", type=Path, help="Choose a separate directory for each experiment.")
    args = parser.parse_args()
    if args.selection is None:
        args.selection = "known" if args.trials is not None else "fixed"
    if args.datasets is None:
        args.datasets = [EDGE] if args.protocol == "family" else list(DATASETS)
    if args.protocol == "family" and args.datasets != [EDGE]:
        parser.error("The family protocol applies only to Edge_IIoTset.")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Dataset names and seeds must be unique.")
    if args.selection == "fixed" and args.trials is not None:
        parser.error("Remove --trials for fixed settings, or choose --selection known or s1.")
    if args.trials is None:
        args.trials = 1 if args.selection == "fixed" else len(grid)
    if not 1 <= args.trials <= len(grid) or args.epochs < 1 or args.post_epochs < 0:
        parser.error(f"Expected 1 to {len(grid)} trials, positive epochs and nonnegative post-epochs.")
    grid = grid[:args.trials]
    if args.out is None:
        tag = args.datasets[0] if len(args.datasets) == 1 else "all" if list(args.datasets) == list(DATASETS) else "subset"
        args.out = ROOT / "results" / (f"table10_doc_cnn_{tag}_{args.protocol}_{args.selection}"
                                       f"_{args.trials}_e{args.epochs}_p{args.post_epochs}")
    if args.plan:
        return run(args, grid)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(args.out) + ".lock", timeout=0):
            run(args, grid)
    except Timeout:
        raise SystemExit(f"Another DOC process is using {args.out}.") from None


if __name__ == "__main__":
    main()
