"""Table 8 S2 using the configurations actually tested in the final S1 table."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import run_table8_s2_3models as s
from run_table8_knfst_nnfst_s2 import fit_knfst, predict_knfst

RESULTS = s.ROOT / "results"
OUT = RESULTS / "table8_s2_from_final_s1"
MODELS = ("KNFST", "nNFST", "Spectral NFST")

# Sources of the nNFST test rows used in the final Table 7.
NN_BASE = "rerank1600_bot_iot/inputs/nnfst_s1_3scalers"
NN_FOLDER = {
    "BoT_IoT": "rerank1600_bot_iot",
    "IoTID20": "rerank1600_iotid20",
    "5G_NIDD": "rerank1600",
    "N_BaIoT": "rerank1600",
}


def load_settings():
    settings = {}

    for dataset in s.DATASETS:
        sources = {
            "KNFST": "table7_s1_report_defaults_10models",
            "nNFST": NN_FOLDER.get(dataset, NN_BASE),
            "Spectral NFST": "table7_image_configs_recheck",
        }

        for name, folder in sources.items():
            path = RESULTS / folder / "test_runs.csv"
            with path.open(encoding="utf-8-sig", newline="") as file:
                for row in csv.DictReader(file):
                    if row["dataset"].removesuffix("_1000") != dataset:
                        continue
                    if row["model"] != name:
                        continue

                    key = (dataset, int(row["seed"]), name)
                    if key in settings:
                        raise ValueError(f"Duplicate S1 configuration: {key}")

                    params = json.loads(row["params"]) if "params" in row else {}

                    if name == "KNFST":
                        kernel = params["kernel"]
                        if kernel != "rbf":
                            raise ValueError(f"Unexpected S1 KNFST kernel: {key}")
                        gamma = None  # RBF default: set to 1/n_features after preprocessing.
                        parameter = None
                    elif name == "Spectral NFST":
                        kernel = s.KERNEL
                        gamma = float(params["gamma"])
                        parameter = int(params["n_components"])
                    else:
                        kernel = row.get("kernel", s.KERNEL)
                        gamma = float(row["gamma"])
                        parameter = int(row["r"] if "r" in row else row["parameter"])

                    settings[key] = (
                        row["scaler"], int(row["poly"]), kernel, gamma, parameter, folder
                    )

    expected = {
        (dataset, seed, name)
        for dataset in s.DATASETS for seed in s.SEEDS for name in MODELS
    }
    if set(settings) != expected:
        raise ValueError(f"Missing or unexpected S1 configurations: {expected ^ set(settings)}")
    return settings


def score(name, arrays, kernel, gamma, parameter):
    X, y, cal, test, truth, encoder = arrays

    if not s.np.array_equal(s.np.unique(y), s.np.arange(len(encoder.classes_))):
        raise ValueError("A known class is missing from S2 training")

    if name == "KNFST":
        model = fit_knfst(X, y, kernel, gamma)
        _, cal_scores = predict_knfst(model, cal)
        pred, scores = predict_knfst(model, test)
    elif name == "nNFST":
        model = s.NNFSTPaper(
            r=parameter, gamma=gamma, kernel=kernel, max_eigensize=0
        )
        model.fit(X, y)
        _, cal_scores = model.predict_with_novelty(cal)
        pred, scores = model.predict_with_novelty(test)
    else:
        model = s.SpectralNFST(
            n_components=parameter, gamma=gamma, kernel=kernel
        )
        model.fit(X, y)
        cal_scores = model.anomaly_score(cal)
        pred, scores = model.predict_with_novelty(test, threshold=s.np.inf)

    if not (s.np.isfinite(cal_scores).all() and s.np.isfinite(scores).all()):
        raise ValueError("Non-finite anomaly scores")

    auc, f1, threshold = s.metrics_at_calibrated_threshold(
        truth, scores, pred, cal_scores
    )
    rejected = scores > threshold
    unknown = truth == -1

    return {
        "AUROC": auc,
        "OS_F1": f1,
        "threshold": threshold,
        "NDR": 100 * float(rejected[unknown].mean()),
        "KRR": 100 * float(rejected[~unknown].mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--allow-paging", action="store_true")
    args = parser.parse_args()

    configs = load_settings()

    if args.plan:
        print("dataset | seed | model | scaler | poly | kernel | gamma | Q/r | S1 source")
        for key, value in sorted(configs.items()):
            scaler, poly, kernel, gamma, param, source = value
            shown_gamma = "1/n_features" if gamma is None else gamma
            print(*key, scaler, poly, kernel, shown_gamma, param, source, sep=" | ")
        print(f"{len(configs)} S1 settings verified.")
        return 0

    stamp = s.protocol_stamp(s.ROOT)
    stamp["s2_configs"] = {
        "|".join(map(str, key)): list(value) for key, value in configs.items()
    }
    files = [Path(__file__), Path(s.__file__)] + [
        s.ROOT / "code" / name
        for name in (
            "run_table8_knfst_nnfst_s2.py", "spectral_nfst_experiments.py",
            "nnfst_paper.py", "run_s1_fair.py",
        )
    ]
    stamp["s2_code"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files
    }
    s.check_protocol(OUT, stamp, parser, dry_run=False)

    rows = []
    expected = {}
    paging = args.allow_paging and s.os.name == "nt"

    for dataset in s.DATASETS:
        df, _ = s.load_dataset(dataset, limit=1000)
        labels = sorted(set(df["Label"].astype(str)) - s.BENIGN_LABELS)
        expected[dataset] = len(labels) * len(s.SEEDS)

        for label in labels:
            for seed in s.SEEDS:
                prepared = {}

                for name in MODELS:
                    tag = f"{dataset} | {label} | seed={seed} | {name}"
                    task_id = hashlib.sha256(tag.encode()).hexdigest()
                    path = OUT / "checkpoints" / f"{task_id}.json"

                    if path.is_file():
                        rows.append(s.read_json(path))
                        continue

                    scaler, poly, kernel, gamma, param, source = configs[dataset, seed, name]
                    prep_key = (scaler, poly, kernel)
                    if prep_key not in prepared:
                        prepared[prep_key] = s._prepare_multinovelty_data(
                            df, dataset, [label], poly, kernel, scaler, seed
                        )

                    arrays = prepared[prep_key]
                    n_train, n_features = arrays[0].shape
                    if name == "KNFST":
                        gamma = 1.0 / n_features

                    available = (
                        s.windows_available_commit_gib() if paging
                        else s.psutil.virtual_memory().available / s.GIB
                    )
                    reserve = 2.0 if paging else 0.5
                    need = s.BUFFERS[name] * 8 * n_train**2 / s.GIB + reserve

                    if available < need:
                        print(
                            f"[PENDING RAM] {tag} | need {need:.1f} GiB, "
                            f"available {available:.1f} GiB", flush=True
                        )
                        continue

                    print(f"[START] {tag} | n_train={n_train}", flush=True)
                    try:
                        metrics = score(name, arrays, kernel, gamma, param)
                    except (MemoryError, s.np.linalg.LinAlgError) as exc:
                        print(f"[PENDING FIT] {tag} | {exc}", flush=True)
                        continue

                    row = dict(
                        dataset=dataset, held_out=label, seed=seed, model=name,
                        scaler=scaler, poly=poly, kernel=kernel, gamma=gamma,
                        Q=param if name == "Spectral NFST" else None,
                        r=param if name == "nNFST" else None,
                        n_train=n_train, s1_source=source, **metrics,
                    )
                    s.write_json(path, row)
                    rows.append(row)
                    print(
                        f"[DONE] {tag} | AUROC={row['AUROC']:.2f}% "
                        f"OS-F1={row['OS_F1']:.2f}%", flush=True
                    )

    pairs = s.save_tables(OUT, rows, expected)
    total = sum(expected.values()) * len(MODELS)
    print(f"Fits: {len(rows)}/{total} | Dataset/model pairs: {pairs}/24 | {OUT}")
    return 0 if len(rows) == total else 2


if __name__ == "__main__":
    raise SystemExit(main())