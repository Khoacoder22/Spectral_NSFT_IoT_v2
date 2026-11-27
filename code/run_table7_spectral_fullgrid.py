"""Table 7 S1: 11 competitors with fixed configurations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import run_table7_s1_equal_tuning as s1
from cpai.baselines import _PARAMS, build_baseline
from cpai.models import HHHv2
from nnfst_paper import NNFSTPaper
from run_s1_fair import check_protocol, protocol_stamp, read_json, write_csv, write_json

SEEDS = (42, 43, 44)
MODELS = (
    "KNN", "LDA", "NuSVC", "SGD", "GauNB", "NC", "RNC",
    "KNFST", "CPAI-OvR", "LGBM"
)

SCALER = "QuantileTransformer"
POLY = -1

CPAI = dict(kernel="laplacian", ridge=1e-5, gamma=None)
NNFST = dict(
    kernel="l05_exponential_kernel",
    gamma=0.01,
    r=5,
    relative_tol=1e-9,
    max_eigensize=0,
)


def make_model(name):
    if name == "CPAI-OvR":
        return HHHv2(**CPAI), CPAI
    if name == "nNFST":
        return NNFSTPaper(**NNFST), NNFST

    # The other nine models use the report defaults in cpai/baselines.py.
    return build_baseline(name), _PARAMS[name]


def evaluate(name, arrays):
    X, y, X_eval, y_eval = arrays
    model, settings = make_model(name)

    start = perf_counter()
    model.fit(X, y)
    fit_seconds = perf_counter() - start
    pred = model.predict(X_eval)

    return dict(
        params=json.dumps(settings, sort_keys=True),
        n_train=len(y),
        n_eval=len(y_eval),
        fit_seconds=fit_seconds,
        mcc=float(s1.matthews_corrcoef(y_eval, pred)),
        macro_f1=100 * float(
            s1.f1_score(y_eval, pred, average="macro", zero_division=0)
        ),
        accuracy=100 * float(s1.accuracy_score(y_eval, pred)),
    )


def run_phase(out, phase, paging):
    validation = phase == "validation"

    for dataset in s1.DATASETS:
        for seed in SEEDS:
            folder = out / phase / dataset / str(seed)
            todo = [name for name in MODELS if not (folder / f"{name}.json").is_file()]
            if not todo:
                continue

            raw = s1.raw_split(dataset, seed, validation=validation)
            arrays = s1.prepare(raw, SCALER, POLY, seed, validation=validation)

            for name in todo:
                tag = f"{phase} | {dataset} | seed={seed} | {name}"
                buffers = s1.BUFFERS.get(name, 0)

                if buffers:
                    available = (
                        s1.windows_available_commit_gib()
                        if paging else s1.psutil.virtual_memory().available / s1.GIB
                    )
                    reserve = 2.0 if paging else 0.5
                    need = buffers * 8 * len(arrays[1]) ** 2 / s1.GIB + reserve
                    if available < need:
                        print(
                            f"[PENDING RAM] {tag} | need {need:.1f} GiB, "
                            f"available {available:.1f} GiB",
                            flush=True,
                        )
                        continue

                print(f"[START] {tag}", flush=True)
                try:
                    row = evaluate(name, arrays)
                except (MemoryError, ValueError, s1.np.linalg.LinAlgError) as exc:
                    print(f"[INCOMPLETE] {tag} | {type(exc).__name__}: {exc}", flush=True)
                    continue

                row.update(dataset=dataset, seed=seed, model=name, scaler=SCALER, poly=POLY)
                if not validation:
                    row["n_test"] = row["n_eval"]

                write_json(folder / f"{name}.json", row)
                print(
                    f"[DONE] {tag} | MCC={row['mcc']:.4f} "
                    f"ACC={row['accuracy']:.2f}% | fit={row['fit_seconds']:.1f}s",
                    flush=True,
                )

    files = sorted((out / phase).glob("*/*/*.json"))
    if validation:
        write_csv(out / "validation_runs.csv", [read_json(path) for path in files])
    else:
        pairs = s1.save_tests(out)
        print(f"Complete test dataset/model pairs: {pairs}/{len(s1.DATASETS) * len(MODELS)}")

    expected = len(s1.DATASETS) * len(SEEDS) * len(MODELS)
    print(f"{phase}: {len(files)}/{expected} | {out}", flush=True)
    return len(files) == expected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("validation", "test", "both"), default="both")
    parser.add_argument("--allow-paging", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=s1.ROOT / "results" / "table7_s1_report_defaults",
    )
    args = parser.parse_args()
    out = args.out.resolve()

    stamp = protocol_stamp(s1.ROOT)
    stamp.pop("spectral_protocol", None)
    paths = [Path(__file__), Path(s1.__file__)] + [
        s1.ROOT / "code" / name
        for name in ("cpai/baselines.py", "nnfst_paper.py", "run_s1_fair.py")
    ]
    stamp["fixed_runner"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }
    check_protocol(out, stamp, parser, dry_run=False)

    phases = ("validation", "test") if args.phase == "both" else (args.phase,)
    paging = args.allow_paging and os.name == "nt"
    completed = [run_phase(out, phase, paging) for phase in phases]
    return 0 if all(completed) else 2


if __name__ == "__main__":
    raise SystemExit(main())