from pathlib import Path
import shutil
import subprocess
import sys

# CONFIGURATION

PROJECT = Path(r"D:\Research-new\Spectral-NFST")

SOURCE = (
    Path.home()
    / "Documents/Codex/2026-12-22/new-chat/work/table9_bundle"
)

SEEDS = [42, 43, 44]

# COPY CODE AND PREVIOUS RESULTS

def prepare_project():

    if not (PROJECT / "code/cpai/models.py").is_file():
        raise FileNotFoundError(f"Project not found: {PROJECT}")

    for folder in ("code/table9_s1", "results/table9_s1"):

        src = SOURCE / folder

        for file in src.rglob("*"):

            if not file.is_file() or "__pycache__" in file.parts:
                continue

            dest = PROJECT / file.relative_to(SOURCE)

            # Giữ nguyên kết quả đã chạy trước đó
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file, dest)

                print(f"Copied: {dest}")

# RUN TABLE 9

def main():

    print("=" * 60)
    print("TABLE 9 - SPECTRAL NFST")
    print("Sub-grouping Strategy Ablation")
    print("=" * 60)

    prepare_project()

    runner = PROJECT / "code/table9_s1/run.py"
    output = PROJECT / "results/table9_s1"

    if not runner.is_file():
        raise FileNotFoundError(f"Missing: {runner}")

    if not (output / "runs/data.json").is_file():
        raise FileNotFoundError("Missing data.json")

    cmd = [
        sys.executable,
        "-B",
        "-u",
        str(runner),
        "--seeds",
        *map(str, SEEDS)
    ]

    # Kiểm tra dữ liệu và SVD
    print("\nChecking input data...", flush=True)

    subprocess.run(
        cmd + ["--check"],
        cwd=PROJECT,
        check=True
    )

    # Chạy phần ToN-IoT còn thiếu
    print("\nRunning ToN-IoT...", flush=True)

    subprocess.run(
        cmd,
        cwd=PROJECT,
        check=True
    )

    print("\n" + "=" * 60)
    print("COMPLETED")
    print(f"Results saved at: {output}")
    print("=" * 60)


if __name__ == "__main__":
    main()