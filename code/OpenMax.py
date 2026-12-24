"""OpenMax for S2. Save as code/OpenMax.py in the Spectral-NFST project.

    python -u code/OpenMax.py --selection fixed --plan
    python -u code/OpenMax.py --selection fixed

Fixed runs default to the expand policy and write to a separate directory.
Try the correct training predictions first. If the fit fails, allow a wider
tail and then all training examples of that known class. No calibration or
test examples are used for recovery. See source and adjusted in weibull_fits.csv.
Use --tail-policy strict with a separate --out to disallow this fallback.
"""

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
from scipy.special import softmax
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


MODEL = "OpenMax"
METRICS = ("AUROC", "OS_F1", "NDR", "KRR")
KERNEL, CHANNELS, HIDDEN = 20, 10, 500
REFERENCE = dict(scaler="StandardScaler", lr=0.0001, batch=20)
EPOCHS = 20
OPENMAX_CUTOFF = 0.9
ALPHA_RANK = 4
TAIL_SIZE = 20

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


class OpenMaxCNN(nn.Module):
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
        raise FloatingPointError("OpenMax CNN produced non-finite logits.")
    return logits.numpy().astype(np.float64)


def train_cnn(x, y, cfg, seed, epochs, validation=None):
    """Use the full epoch budget for refitting. Early stopping applies only to tuning."""
    classes = np.unique(y)
    if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Expected consecutive known-class IDs starting at zero.")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    net = OpenMaxCNN(x.shape[1], len(classes))
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    # The classifier is trained on raw logits with softmax cross-entropy.
    objective = nn.CrossEntropyLoss()
    inputs = features(x)
    targets = torch.as_tensor(y, dtype=torch.long)
    if validation is not None:
        valid, labels = validation
        val_x = features(valid)
        val_y = torch.as_tensor(labels, dtype=torch.long)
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
            val_loss = objective(logits, val_y).item()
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
            epoch, loss, pred = train_cnn(x, y, cfg, seed, args.epochs, (valid, labels))
            records.append(dict(seed=seed, index=index, **cfg, best_epoch=epoch, val_ce=loss,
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


def eucos(vectors, center):
    """Euclidean distance divided by 200 plus cosine distance, on full logits."""
    vectors = np.asarray(vectors, dtype=np.float64)
    center = np.asarray(center, dtype=np.float64)
    euclidean = np.linalg.norm(vectors - center, axis=1)
    denom = np.linalg.norm(vectors, axis=1) * np.linalg.norm(center)
    dots = vectors @ center
    similarity = np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)
    # A pair of zero vectors represents a perfect match.
    similarity[(denom == 0) & (euclidean == 0)] = 1.0
    return euclidean / 200.0 + (1.0 - np.clip(similarity, -1.0, 1.0))


def fit_tail(libmr, distances, count):
    """Return a checked libMR fit, or None if the tail is not identifiable."""
    tail = distances[-count:]
    if len(tail) < 2 or not np.isfinite(tail).all() or tail[-1] <= tail[0]:
        return None
    mr = libmr.MR()
    mr.fit_high(tail.tolist(), int(len(tail)))
    if not mr.is_valid:
        return None
    params = np.asarray(mr.get_params(), dtype=np.float64)
    if not np.isfinite(params).all() or np.any(params[:2] <= 0):
        return None
    return mr


def fit_openmax(logits, y, labels, libmr, policy):
    """Fit one Weibull model per class from the known training split only."""
    predicted = logits.argmax(axis=1)
    layer, audit = [], []
    for c, name in enumerate(labels):
        members = y == c
        correct = members & (predicted == c)
        n_correct = int(correct.sum())
        sources = [("correct", correct)]
        if policy == "expand" and n_correct < int(members.sum()):
            sources.append(("all_class", members))
        mr = None
        for source, mask in sources:
            if mask.sum() < 2:
                continue
            vectors = logits[mask]
            center = vectors.mean(axis=0)
            distances = np.sort(eucos(vectors, center))
            size = min(TAIL_SIZE, len(distances))
            mr = fit_tail(libmr, distances, size)
            # Optional recovery for duplicated samples. Never synthesize distances.
            while mr is None and policy == "expand" and size < len(distances):
                size = min(2 * size, len(distances))
                mr = fit_tail(libmr, distances, size)
            if mr is not None:
                break
        if mr is None:
            hint = (" Use --tail-policy expand in a separate output directory to allow"
                    " wider tails and all training examples of this class if necessary."
                    if policy == "strict" else " No valid Weibull fit exists for this training split.")
            raise ValueError(f"OpenMax failed for {name!r}: {n_correct} correct of "
                             f"{int(members.sum())} training samples." + hint)
        changed = source != "correct" or size != TAIL_SIZE
        if changed:
            print(f"  [TAIL] {name} source={source}, n_correct={n_correct}, size={size}", flush=True)
        layer.append((center, mr))
        audit.append(dict(label=str(name), n_train=int(members.sum()), n_correct=n_correct,
                          source=source, size=int(size), adjusted=bool(changed),
                          params=[float(v) for v in mr.get_params()]))
    return layer, audit


def openmax_probabilities(logits, layer):
    """Return K known probabilities and the extra unknown probability."""
    if logits.ndim != 2 or logits.shape[1] != len(layer) or not len(logits):
        raise ValueError("OpenMax expects a nonempty logit matrix with one column per class.")
    k = min(ALPHA_RANK, logits.shape[1])
    # Ranking logits is equivalent to ranking softmax probabilities before rounding.
    top = np.argsort(-logits, axis=1, kind="stable")[:, :k]
    factors = np.zeros_like(logits, dtype=np.float64)
    factors[np.arange(len(logits))[:, None], top] = np.arange(k, 0, -1) / k
    removed = np.zeros_like(factors)
    for c, (center, mr) in enumerate(layer):
        active = factors[:, c] > 0
        if not np.any(active):
            continue
        d = np.ascontiguousarray(eucos(logits[active], center), dtype=np.float64)
        # libMR's vector API evaluates the same w_score for each input distance.
        if hasattr(mr, "w_score_vector"):
            w = np.asarray(mr.w_score_vector(d), dtype=np.float64)
        else:
            w = np.array([mr.w_score(float(z)) for z in d])
        if not np.isfinite(w).all() or np.any(w < 0) or np.any(w > 1):
            raise FloatingPointError(f"Invalid libMR score for encoded class {c}.")
        removed[active, c] = logits[active, c] * factors[active, c] * w
    revised = np.column_stack((logits - removed, removed.sum(axis=1)))
    probabilities = softmax(revised, axis=1)
    if not np.isfinite(probabilities).all():
        raise FloatingPointError("Non-finite OpenMax probabilities.")
    return probabilities


def evaluate(cal_score, probs, logits, truth):
    """Compare S2 and the native 0.9 rule on the same K+1 probability matrix."""
    pred = probs[:, :-1].argmax(axis=1)
    score = probs[:, -1]
    auc, os_f1, threshold = metrics_at_calibrated_threshold(truth, score, pred, cal_score)
    unknown = truth == -1
    rejected = score > threshold
    # Adaptable-IDS/model.py keeps the original softmax class after acceptance.
    native = (probs.argmax(axis=1) == logits.shape[1]) | (probs.max(axis=1) < OPENMAX_CUTOFF)
    native_pred = np.where(native, -1, logits.argmax(axis=1))
    return dict(
        AUROC=auc, OS_F1=os_f1, threshold=threshold,
        NDR=100 * float(rejected[unknown].mean()),
        KRR=100 * float(rejected[~unknown].mean()),
        rejected_known=int(rejected[~unknown].sum()),
        rejected_unknown=int(rejected[unknown].sum()),
        cal_reject_pct=100 * float((cal_score > threshold).mean()),
        cal_ties=int((cal_score == threshold).sum()),
        native_confidence_cutoff=OPENMAX_CUTOFF,
        native_OS_F1=100 * float(f1_score(truth, native_pred, average="macro", zero_division=0)),
        native_NDR=100 * float(native[unknown].mean()),
        native_KRR=100 * float(native[~unknown].mean()),
    )


def run_fold(frame, dataset, held, seed, cfg, args, libmr):
    x, y, cal, test, truth, encoder = prepare_s2(frame, dataset, held, cfg["scaler"], seed)
    start = perf_counter()
    net = train_cnn(x, y, cfg, seed, cfg["epochs"])
    cnn_seconds = perf_counter() - start
    start = perf_counter()
    train_logits = predict_logits(net, x)
    try:
        layer, audit = fit_openmax(train_logits, y, encoder.classes_, libmr, args.tail_policy)
    except ValueError as error:
        raise ValueError(f"{dataset}, held out {held}, seed {seed}. {error}") from error
    weibull_seconds = perf_counter() - start
    start = perf_counter()
    cal_score = openmax_probabilities(predict_logits(net, cal), layer)[:, -1]
    calibration_seconds = perf_counter() - start
    start = perf_counter()
    logits = predict_logits(net, test)
    probs = openmax_probabilities(logits, layer)
    predict_seconds = perf_counter() - start
    metrics = evaluate(cal_score, probs, logits, truth)
    return dict(
        **cfg, model=MODEL, stage="base", score="p_unknown", native_rule="unknown_or_low_confidence",
        alpha_rank=min(ALPHA_RANK, len(layer)), tail_size=TAIL_SIZE, distance="eucos",
        tail_policy=args.tail_policy, adjusted_classes=sum(item["adjusted"] for item in audit),
        kernel=KERNEL, channels=CHANNELS, hidden=HIDDEN, n_classes=len(encoder.classes_),
        poly=-1, n_train=len(y), n_features=x.shape[1], n_cal=len(cal), n_test=len(test),
        n_unknown=int((truth == -1).sum()), n_known=int((truth != -1).sum()),
        target_krr_pct=100 * TARGET_FPR, fit_seconds=cnn_seconds + weibull_seconds,
        cnn_seconds=cnn_seconds, weibull_seconds=weibull_seconds,
        calibration_seconds=calibration_seconds, predict_seconds=predict_seconds,
        **metrics, tail_audit=audit,
    )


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


def check_protocol(args, grid, plan, libmr):
    """Prevent accidental mixing of checkpoints from different experiments."""
    sources = ("run_table8_knfst_nnfst_s2.py", "spectral_nfst_experiments.py",
               "cpai/datasets.py", "cpai/preprocessing.py", "run_nnfst_paper.py",
               "run_table7_s1_equal_tuning.py", "run_s1_fair.py")
    stamp = dict(
        runner=file_hash(HERE), grid=grid, epochs=args.epochs, tail_policy=args.tail_policy,
        model=MODEL, libmr_sha256=file_hash(Path(libmr.__file__)),
        distance="euclidean / 200 + cosine", alpha_rank=ALPHA_RANK, tail_size=TAIL_SIZE,
        score="p_unknown", loss="softmax_cross_entropy",
        architecture=dict(kernel=KERNEL, channels=CHANNELS, hidden=HIDDEN, input_channels=1),
        native_confidence_cutoff=OPENMAX_CUTOFF, target_fpr=TARGET_FPR,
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
    if not args.plan:
        write_json(manifest, stamp)
    return stamp


def default_output(args, policy):
    if len(args.datasets) == 1:
        tag = args.datasets[0]
    else:
        tag = "all" if list(args.datasets) == list(DATASETS) else "subset"
    return ROOT / "results" / (f"table10_openmax_{tag}_{args.protocol}_{args.selection}"
                               f"_{args.trials}_e{args.epochs}_{policy}")


def task_key(held, seed):
    return hashlib.sha256(json.dumps([held, seed]).encode()).hexdigest()[:20]


def compatible_strict_run(args, stamp):
    """Accept the original runner only if the experiment and numerical code still match."""
    if args.selection != "fixed" or args.tail_policy != "expand":
        return None
    source = default_output(args, "strict")
    previous = read_json(source / "protocol.json")
    if not previous or source.resolve() == args.out.resolve():
        return None
    # The prior script has a different file hash because it predates this resume logic.
    old_runner = "d96a37de215d7500274823e298f864a558c7d6cab5842ebf4def574b18c4bdbb"
    old_core = "c78d112f0856ed3f9d5b4644edcda27b962c1b148957b874f68b2dfac62c0293"
    runner = previous.get("runner")
    if runner == old_runner:
        script = HERE.read_text(encoding="utf-8-sig")
        core = script[script.index("MODEL = "):script.index("def check_protocol(")].rstrip()
        if hashlib.sha256(core.encode()).hexdigest() != old_core:
            print("Strict cache ignored because the model or evaluation code changed.")
            return None
    elif runner != stamp["runner"]:
        print("Strict cache ignored because the runner version is unrecognized.")
        return None
    # Compare everything else, including input files, library, versions and preprocessing.
    expected = {**stamp, "tail_policy": "strict", "runner": runner}
    if previous != expected:
        print("Strict cache ignored because the experiment settings or data changed.")
        return None
    return source


def standard_fit(row, labels, cfg, epochs):
    """A successful first attempt is identical under strict and expand."""
    required = dict(model=MODEL, stage="base", tail_policy="strict", adjusted_classes=0,
                    score="p_unknown", distance="eucos", alpha_rank=min(ALPHA_RANK, len(labels)),
                    tail_size=TAIL_SIZE, n_classes=len(labels), epochs=epochs, **cfg)
    if not isinstance(row, dict) or any(row.get(k) != v for k, v in required.items()):
        return False
    audit = row.get("tail_audit", [])
    if len(audit) != len(labels) or {a["label"] for a in audit} != labels:
        return False
    return (all(a["source"] == "correct" and a["adjusted"] is False
                and a["size"] == TAIL_SIZE and TAIL_SIZE <= a["n_correct"] <= a["n_train"]
                and len(a["params"]) == 5 and min(a["params"][:2]) > 0
                and np.isfinite(a["params"]).all() for a in audit)
            and sum(a["n_train"] for a in audit) == row["n_train"]
            and row["n_known"] + row["n_unknown"] == row["n_test"]
            and all(np.isfinite(row[k]) and 0 <= row[k] <= 100
                    for k in (*METRICS, "native_OS_F1", "native_KRR", "native_NDR")))


def prepare_checkpoints(args, grid, plan, stamp):
    """Import eligible strict results into a separate directory. Plans are read-only."""
    source = compatible_strict_run(args, stamp)
    seen, cached, imported, remaining = set(), 0, 0, []
    ledger_path = args.out / "reuse_from_strict.json"
    ledger = read_json(ledger_path, {})
    for dataset, (limit, frame, folds) in plan.items():
        labels = set(frame["Label"])
        for _, held in folds:
            for seed in args.seeds:
                key = task_key(held, seed)
                rel = Path("checkpoints") / f"{dataset}_{limit}" / f"test_{key}.json"
                if rel in seen:
                    continue
                seen.add(rel)
                destination = args.out / rel
                if destination.is_file():
                    entry = ledger.get(rel.as_posix())
                    if entry and file_hash(destination) != entry["sha256"]:
                        raise SystemExit(f"Imported checkpoint failed its integrity check: {destination}")
                    cached += 1
                    continue
                original = source / rel if source else None
                if original and original.is_file():
                    raw = original.read_bytes()
                    try:
                        row = json.loads(raw.decode("utf-8-sig"))
                        compatible = standard_fit(row, labels.difference(held), grid[0], args.epochs)
                    except (ValueError, TypeError, KeyError):
                        compatible = False
                    if compatible:
                        imported += 1
                        if not args.plan:
                            # Preserve the exact checkpoint bytes and the original strict policy.
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            temp = destination.with_suffix(".importing")
                            temp.write_bytes(raw)
                            ledger[rel.as_posix()] = dict(source=str(original),
                                                         sha256=hashlib.sha256(raw).hexdigest())
                            write_json(ledger_path, ledger)
                            temp.replace(destination)
                        continue
                    print(f"Skipping incompatible source checkpoint: {original}", flush=True)
                remaining.append((dataset, "+".join(held), seed))
    print(f"Cached: {cached} | reusable strict fits: {imported} | remaining fits: {len(remaining)}",
          flush=True)
    if remaining:
        print("Next dataset / holdout / seed:", *remaining[0], flush=True)


def run(args, grid):
    try:
        import libmr
    except (ImportError, OSError) as exc:
        raise SystemExit(
            "OpenMax needs libmr. Keep libmr.cp310-win_amd64.pyd beside OpenMax.py "
            "for Python 3.10 x64, or install libmr for the current Python interpreter. "
            f"Import error: {exc}"
        ) from exc
    print(f"libMR: {libmr.__file__} | tail policy: {args.tail_policy}", flush=True)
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
          f" | {n_fits} final fits | {total} S2 rows | {args.out}", flush=True)
    if args.selection == "s1":
        print("S1 tuning sees all labels, including classes later held out in S2.", flush=True)
    if args.tail_policy == "expand":
        print("If the standard Weibull fit fails, try wider tails, then all training samples "
              "of that class. See source and adjusted in weibull_fits.csv.", flush=True)
    stamp = check_protocol(args, grid, plan, libmr)
    prepare_checkpoints(args, grid, plan, stamp)
    if args.plan:
        return
    best_rows, validation, results, tail_rows = [], [], [], []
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
                task_id = task_key(held, seed)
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
                row = read_json(checkpoint)
                status = "CACHED" if row is not None else "FITTED"
                if row is None:
                    print(f"[TRAIN] {name} {protocol} {label} seed={seed}", flush=True)
                    row = run_fold(frame, dataset, held, seed, selected[key], args, libmr)
                    write_json(checkpoint, row)
                completed += 1
                identity = dict(dataset=name, protocol=protocol, held_out=label,
                                seed=seed, selection=args.selection, task_id=task_id)
                for item in row["tail_audit"]:
                    scale, shape, sign, translate, minimum = item["params"]
                    tail_rows.append(dict(**identity, label=item["label"], source=item["source"],
                                          n_train=item["n_train"], n_correct=item["n_correct"],
                                          size=item["size"], adjusted=item["adjusted"],
                                          scale=scale, shape=shape, sign=sign,
                                          translate=translate, minimum=minimum))
                results.append({**identity, **{k: v for k, v in row.items() if k != "tail_audit"}})
                print(f"[{completed}/{total}] [{status}] {name} {protocol} {label} seed={seed} "
                      f"AUROC={row['AUROC']:.2f} OS-F1={row['OS_F1']:.2f} "
                      f"native_OS-F1={row['native_OS_F1']:.2f} adjusted={row['adjusted_classes']}",
                      flush=True)
        write_csv(args.out / "weibull_fits.csv", tail_rows)
        write_csv(args.out / "validation_runs.csv", validation)
        write_csv(args.out / "test_runs.csv", results)
        for prefix in ("", "native_"):
            by_seed, summary = summarize(results, native=bool(prefix))
            write_csv(args.out / f"{prefix}by_seed.csv", by_seed)
            write_csv(args.out / f"{prefix}summary.csv", summary)
    adjusted = sum(r["adjusted_classes"] > 0 for r in results)
    print(f"Saved {len(results)} evaluations to {args.out}. {adjusted} rows used adjusted tails.")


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
    parser.add_argument("--tail-policy", choices=("strict", "expand"),
                        help="Default: expand for fixed runs, strict for tuning. Expand permits a "
                             "larger tail or all training samples of a class only after a failed fit.")
    parser.add_argument("--plan", action="store_true", help="Show the workload without training or writing output.")
    parser.add_argument("--out", type=Path, help="Choose a separate directory for each experiment.")
    args = parser.parse_args()
    if args.selection is None:
        args.selection = "known" if args.trials is not None else "fixed"
    if args.tail_policy is None:
        args.tail_policy = "expand" if args.selection == "fixed" else "strict"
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
    if not 1 <= args.trials <= len(grid) or args.epochs < 1:
        parser.error(f"Expected 1 to {len(grid)} trials and a positive epoch budget.")
    grid = grid[:args.trials]
    if args.out is None:
        args.out = default_output(args, args.tail_policy)
    if args.plan:
        return run(args, grid)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(args.out) + ".lock", timeout=0):
            run(args, grid)
    except Timeout:
        raise SystemExit(f"Another OpenMax process is using {args.out}.") from None


if __name__ == "__main__":
    main()
