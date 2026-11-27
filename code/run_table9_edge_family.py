"""Table 9: evaluate KNFST and nNFST on held-out Edge-IIoTset attack families."""

import csv
import json

import run_table8_from_final_s1 as table8


s = table8.s
DATASET = "Edge_IIoTset"
MODELS = ("KNFST", "nNFST")
OUT = table8.RESULTS / "table9_edge_family_from_final_s1"
FAMILY_CSV = table8.RESULTS / "table9_edge_family" / "Edge_DDoS_family.csv"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def load_families():
    """Use the same held-out labels and seeds as the saved Spectral experiment."""
    expected_seeds = set(s.SEEDS)
    by_family = {}
    for row in read_csv(FAMILY_CSV):
        family = tuple(sorted(json.loads(row["Unknown labels"])))
        by_family.setdefault(family, []).append(int(row["Seed"]))

    if len(by_family) != 5 or ("MITM",) not in by_family:
        raise ValueError("Expected five Edge-IIoTset families including MITM.")

    for family, seeds in by_family.items():
        if len(seeds) != len(expected_seeds) or set(seeds) != expected_seeds:
            raise ValueError(f"Unexpected seeds for {family}: {seeds}")

    return sorted(by_family)


def load_mitm_results():
    """Holding out the MITM family is identical to holding out the MITM class."""
    saved = {}
    for row in read_csv(table8.OUT / "test_runs.csv"):
        if (row["dataset"] == DATASET and row["held_out"] == "MITM"
                and row["model"] in MODELS):
            key = (row["model"], int(row["seed"]))
            if key in saved:
                raise ValueError(f"Duplicate Table 8 result: {key}")
            saved[key] = row

    expected = {(model, seed) for model in MODELS for seed in s.SEEDS}
    if set(saved) != expected:
        raise ValueError("Missing or unexpected MITM results in Table 8.")
    return saved


def evaluate(df, family, seed, model, settings, mitm):
    scaler, poly, kernel, gamma, param, source = settings
    label = "+".join(family)
    tag = f"{label} | seed={seed} | {model}"

    if family == ("MITM",):
        old = mitm[model, seed]
        if (old["scaler"] != scaler or int(old["poly"]) != poly
                or old["kernel"] != kernel or old["s1_source"] != source):
            raise ValueError(f"Table 8 configuration mismatch: {tag}")
        if model == "nNFST" and (
            float(old["gamma"]) != gamma or int(old["r"]) != param
        ):
            raise ValueError(f"Table 8 nNFST parameters differ: {tag}")

        metrics = {key: float(old[key]) for key in (*s.METRICS, "threshold")}
        gamma = float(old["gamma"])
        n_train = int(old["n_train"])
        origin = "reused_table8"
    else:
        arrays = s._prepare_multinovelty_data(
            df, DATASET, family, poly, kernel, scaler, seed
        )
        n_train, n_features = arrays[0].shape
        if model == "KNFST":
            gamma = 1.0 / n_features

        # Same Windows paging estimate used by the Table 8 runner.
        need = s.BUFFERS[model] * 8 * n_train**2 / s.GIB + 2.0
        available = s.windows_available_commit_gib()
        if available < need:
            print(f"[PENDING RAM] {tag} | need {need:.1f} GiB, "
                  f"available {available:.1f} GiB", flush=True)
            return None

        print(f"[START] {tag} | n_train={n_train}", flush=True)
        metrics = table8.score(model, arrays, kernel, gamma, param)
        origin = "new_family_test"

    return dict(
        dataset=DATASET, held_out=label, seed=seed, model=model,
        scaler=scaler, poly=poly, kernel=kernel, gamma=gamma, r=param,
        n_train=n_train, s1_source=source, origin=origin, **metrics,
    )


def main():
    families = load_families()
    mitm = load_mitm_results()
    configs = table8.load_settings()
    df, _ = s.load_dataset(DATASET, limit=1000)

    cache = OUT / "checkpoints"
    rows = []
    per_model = len(families) * len(s.SEEDS)
    total = per_model * len(MODELS)
    print(f"Table 9 | {total} results | one fit at a time | {OUT}", flush=True)

    for family in families:
        label = "+".join(family)
        for seed in s.SEEDS:
            for model in MODELS:
                path = cache / f"{label}_{seed}_{model}.json"
                if path.is_file():
                    rows.append(s.read_json(path))
                    print(f"[SAVED] {label} | seed={seed} | {model}", flush=True)
                    continue

                try:
                    row = evaluate(
                        df, family, seed, model, configs[DATASET, seed, model], mitm
                    )
                except (MemoryError, s.np.linalg.LinAlgError) as exc:
                    print(f"[PENDING FIT] {label} | seed={seed} | {model} | {exc}",
                          flush=True)
                    continue

                if row is None:
                    continue

                s.write_json(path, row)
                rows.append(row)
                print(f"[DONE {len(rows)}/{total}] {label} | seed={seed} | {model}"
                      f" | {row['origin']} | NDR={row['NDR']:.2f}%"
                      f" KRR={row['KRR']:.2f}%", flush=True)

    pairs = s.save_tables(OUT, rows, {DATASET: per_model})
    print(f"Fits: {len(rows)}/{total} | Models: {pairs}/{len(MODELS)}", flush=True)
    if len(rows) != total or pairs != len(MODELS):
        print("Resume with the same command to finish pending fits.", flush=True)
        return 2

    summary = {row["model"]: row for row in read_csv(OUT / "summary.csv")}
    for model in MODELS:
        row = summary[model]
        print(f"{model}: NDR={float(row['NDR_mean']):.2f}%  "
              f"KRR={float(row['KRR_mean']):.2f}%")
    print(f"Results: {OUT / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())