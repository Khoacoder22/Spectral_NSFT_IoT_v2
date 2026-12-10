"""Resume only the missing KNFST test seeds under the saved Table 7 protocol."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


class SavedModels:
    def __init__(self, path):
        self.path = path

    def find_spec(self, fullname, path, target=None):
        if fullname == "cpai.models":
            return importlib.util.spec_from_file_location(fullname, self.path)
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    code = root / "code"
    out = root / "results" / "table7_s1_2k_12models"
    saved = read(out / "protocol.json")
    runner = code / "run_table7_2k_lowmem.py"
    if sha(runner.read_bytes()) != saved["runner_2k"]:
        parser.error("The low-memory runner differs from the saved protocol.")
    model_file = "cpai/models.py"
    for name, expected in saved["repo_code"].items():
        if name != model_file and sha((code / name).read_bytes()) != expected:
            parser.error(f"Source changed: {name}")
    for name, expected in saved["datasets"].items():
        if sha((root / "data" / name).read_bytes()) != expected:
            parser.error(f"Dataset changed: {name}")

    revision = "a7493e2003707823e9598b79f8838a9d2c9ee7bb"
    blob = subprocess.check_output(["git", "show", revision + ":code/cpai/models.py"], cwd=root)
    lf = blob.replace(b"\r\n", b"\n")
    source = next((b for b in (blob, lf, lf.replace(b"\n", b"\r\n"))
                   if sha(b) == saved["repo_code"][model_file]), None)
    if source is None:
        parser.error("Archived cpai/models.py does not match the seed-42 protocol.")

    tag = "ToN_IoT_2000"
    with tempfile.TemporaryDirectory() as tmp:
        model_path = Path(tmp) / "models.py"
        model_path.write_bytes(source)
        sys.meta_path.insert(0, SavedModels(model_path))
        sys.path.insert(0, str(code))
        import run_table7_2k_lowmem as run
        import cpai.models as models
        if Path(models.__file__).resolve() != model_path or run.OUT != out:
            parser.error("Unexpected model import or results directory.")
        stamp = run.protocol_stamp(root)
        if stamp["spectral_protocol"] != saved["spectral_protocol"] or str(root) != saved["repo"]:
            parser.error("Repository or split protocol changed.")

        missing = []
        chosen = {}
        for seed in run.SEEDS:
            test_path = out / "test" / tag / str(seed) / "KNFST.json"
            if test_path.is_file():
                row = read(test_path)
                if (row["dataset"], row["seed"], row["model"]) != (tag, seed, "KNFST"):
                    parser.error(f"Unexpected checkpoint: {test_path}")
                continue
            val_path = out / "validation" / tag / str(seed) / "KNFST" / "0.json"
            row = read(val_path)
            if ((row["dataset"], row["seed"], row["model"]) != (tag, seed, "KNFST")
                    or row["mcc"] is None or row["scaler"] != "QuantileTransformer"
                    or row["poly"] != -1 or json.loads(row["params"]) != {"kernel": "rbf"}):
                parser.error(f"Unexpected validation checkpoint: {val_path}")
            chosen[tag, seed, "KNFST"] = row
            missing.append(seed)
        print(f"KNFST | {tag} | missing seeds: {missing} | 1 thread", flush=True)
        if args.plan:
            return 0
        run.MODELS = ("KNFST",)
        if missing:
            df, limit = run.s1.load_dataset("ToN_IoT", limit=2000)
            if limit != 2000:
                parser.error("Expected ToN_IoT_2000.")
            with run.threadpool_limits(limits=1):
                for seed in missing:
                    run.fold(df, "ToN_IoT", seed, "test", chosen, paging=True)

        pairs = run.s1.save_tests(out)
        done = [s for s in run.SEEDS if (out / "test" / tag / str(s) / "KNFST.json").is_file()]
        print(f"KNFST test seeds: {done} | complete pairs: {pairs}/24 | {out / 'summary.csv'}")
        return 0 if set(done) == set(run.SEEDS) else 2


if __name__ == "__main__":
    raise SystemExit(main())
