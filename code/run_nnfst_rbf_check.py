"""Compare nNFST-RBF with the saved Table 8 models on identical S2 folds."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import run_table8_from_final_s1 as table8


s = table8.s
OUT = table8.RESULTS / "nnfst_rbf_kernel_only"
PAPER_DATASETS = ("BoT_IoT", "N_BaIoT", "ToN_IoT", "CIC_IoT2023")
METRICS = ("AUROC", "OS_F1", "NDR", "KRR")


def read_table8():
    path = table8.OUT / "test_runs.csv"
    refs = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["model"] not in ("KNFST", "nNFST"):
                continue
            key = (
                row["dataset"], row["held_out"],
                int(row["seed"]), row["model"],
            )
            if key in refs:
                raise ValueError(f"Duplicate Table 8 result: {key}")
            refs[key] = row
    return refs


def run_fold(df, dataset, label, seed, original, paging):
    # Use exactly the preprocessing settings recorded for this Table 8 fold.
    scaler = original["scaler"]
    poly = int(original["poly"])
    gamma = float(original["gamma"])
    r = int(original["r"])
    original_kernel = original["kernel"]

    if original_kernel != "l05_exponential_kernel":
        raise ValueError(f"Unexpected original nNFST kernel: {original_kernel}")

    # poly=0 uses the kernel in the training-sample independence filter.
    # Keep that filter unchanged. Only the estimator below receives RBF.
    arrays = s._prepare_multinovelty_data(
        df, dataset, [label], poly, original_kernel, scaler, seed
    )
    n_train = len(arrays[1])
    if n_train != int(original["n_train"]):
        raise ValueError(
            f"Training count differs from Table 8: {dataset}, {label}, "
            f"seed={seed}, now={n_train}, previous={original['n_train']}"
        )

    available = (
        s.windows_available_commit_gib()
        if paging else s.psutil.virtual_memory().available / s.GIB
    )
    reserve = 2.0 if paging else 0.5
    need = s.BUFFERS["nNFST"] * 8 * n_train**2 / s.GIB + reserve
    tag = f"{dataset} | {label} | seed={seed}"

    if need > available:
        print(f"[PENDING RAM] {tag} | need {need:.1f} GiB, "
              f"available {available:.1f} GiB", flush=True)
        return None

    print(f"[START] {tag} | nNFST | kernel=rbf | gamma={gamma:g} | r={r}",
          flush=True)

    # Same fit, calibration and metrics as Table 8. Change only model kernel.
    scores = table8.score("nNFST", arrays, "rbf", gamma, r)

    return {
        "dataset": dataset, "held_out": label, "seed": seed,
        "model": "nNFST-RBF", "scaler": scaler, "poly": poly,
        "preprocessing_kernel": original_kernel, "kernel": "rbf",
        "gamma": gamma, "r": r, "n_train": n_train, **scores,
    }


def dataset_mean(rows, metric):
    # Same aggregation as Table 8: mean over held-out classes, then seeds.
    return mean(
        mean(float(row[metric]) for row in rows if int(row["seed"]) == seed)
        for seed in s.SEEDS
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=s.DATASETS,
                        default=PAPER_DATASETS)
    parser.add_argument("--allow-paging", action="store_true")
    args = parser.parse_args()

    refs = read_table8()
    paging = args.allow_paging and s.os.name == "nt"
    incomplete = False

    for dataset in dict.fromkeys(args.datasets):
        df, _ = s.load_dataset(dataset, limit=1000)
        labels = sorted(set(df["Label"].astype(str)) - s.BENIGN_LABELS)
        folder = OUT / dataset
        rows = []
        old_nnfst = []
        knfst = []

        for label in labels:
            for seed in s.SEEDS:
                original = refs[dataset, label, seed, "nNFST"]
                baseline = refs[dataset, label, seed, "KNFST"]
                path = folder / "checkpoints" / f"{label}_{seed}.json"

                if path.is_file():
                    row = s.read_json(path)
                    if (
                        row["kernel"] != "rbf"
                        or row["dataset"] != dataset or row["held_out"] != label
                        or row["seed"] != seed or row["scaler"] != original["scaler"]
                        or row["poly"] != int(original["poly"])
                        or row["gamma"] != float(original["gamma"])
                        or row["r"] != int(original["r"])
                        or row["n_train"] != int(original["n_train"])
                    ):
                        raise ValueError(f"Checkpoint configuration mismatch: {path}")
                else:
                    try:
                        row = run_fold(df, dataset, label, seed, original, paging)
                    except (MemoryError, s.np.linalg.LinAlgError) as exc:
                        print(f"[PENDING FIT] {dataset} | {label} | "
                              f"seed={seed} | {exc}", flush=True)
                        continue
                    if row is None:
                        continue
                    s.write_json(path, row)
                    print(f"[DONE] AUROC={row['AUROC']:.2f}% | "
                          f"OS-F1={row['OS_F1']:.2f}%", flush=True)

                rows.append(row)
                old_nnfst.append(original)
                knfst.append(baseline)

        expected = len(labels) * len(s.SEEDS)
        s.write_csv(folder / "test_runs.csv", rows)
        print(f"\n{dataset}: {len(rows)}/{expected} fits", flush=True)
        if len(rows) != expected:
            incomplete = True
            continue

        comparison = []
        print("Metric    KNFST    nNFST-L0.5   nNFST-RBF   RBF-minus-KNFST")
        for metric in METRICS:
            k = dataset_mean(knfst, metric)
            old = dataset_mean(old_nnfst, metric)
            new = dataset_mean(rows, metric)
            comparison.append({
                "dataset": dataset, "metric": metric, "KNFST": k,
                "nNFST_L05": old, "nNFST_RBF": new,
                "RBF_minus_KNFST": new - k, "RBF_minus_L05": new - old,
            })
            print(f"{metric:7} {k:8.2f} {old:12.2f} {new:11.2f} {new-k:+17.2f}")

        s.write_csv(folder / "comparison.csv", comparison)
        print(f"Saved: {folder / 'comparison.csv'}\n", flush=True)

    return 2 if incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())