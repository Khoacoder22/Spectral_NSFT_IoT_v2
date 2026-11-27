"""Rerank the three best existing BoT-IoT configurations at 1600 samples."""

from pathlib import Path
import sys

experiment = Path(__file__).resolve().parent
repo = experiment.parents[1]
sys.path.insert(0, str(repo / "code"))

import rerank1600 as runner

runner.SOURCE_ROOT = experiment / "inputs"
runner.OUT = experiment
runner.DATASETS = ("BoT_IoT",)
runner.SOURCE_GAMMAS = [0.001, 0.01, 0.1]
runner.SOURCES = {
    "Spectral NFST": ("s1_fair_3scalers", "validation.csv", "feature", "parameter"),
    "nNFST": ("nnfst_s1_3scalers", "validation_runs.csv", "poly", "r"),
}

if __name__ == "__main__":
    runner.main()
