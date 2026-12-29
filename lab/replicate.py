"""Retain the original experiment and run a separate replication. Requires Linux."""

import argparse, subprocess, sys, os, json, hashlib, shutil
from pathlib import Path

base = Path(__file__).resolve().parent


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("new_directory", type=Path)
    cli.add_argument(
        "--acquire",
        action="store_true",
        help="Download missing source archives and audio, many GB",
    )
    a = cli.parse_args()
    folder = a.new_directory.resolve()
    folder.mkdir(exist_ok=False, parents=True)
    for ext in ["*.py", "*.json", "*.c", "*.md", "*.txt"]:
        for p in base.glob(ext):
            shutil.copy(p, folder / p.name)
    shutil.copytree(base / "prior", folder / "prior")
    (folder / "results").mkdir()
    (folder / "weights").mkdir()
    for p in (base / "weights").glob("LR-*.npz"):
        shutil.copy(p, folder / "weights" / p.name)
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    for k, v in [("V4", "dataset"), ("DATA_DIR", "input"), ("P5", "pause_data")]:
        env.setdefault(k, str(folder / v))
        assert Path(env[k]).is_absolute()

    def call(*cmd):
        print("Running", *cmd, flush=True)
        subprocess.run(cmd, check=True, env=env, cwd=folder)

    def off(*cmd):
        call(sys.executable, "-u", "offline.py", *cmd)

    call("gcc", "-std=c99", "-O3", "-shared", "-fPIC", "path.c", "-o", "path.so")
    off("test_repair.py")
    if a.acquire:
        call(sys.executable, "sources.py")
        for job in ("other", "ami", "arctic"):
            call(sys.executable, "download.py", job, "2")
        for name in ("dev-clean", "test-other", "train-clean-100"):
            call(sys.executable, "libri_download.py", name)
        call(sys.executable, "get_audio.py", "all")
        call(sys.executable, "mirror.py")
    off("data4.py", "RASKL")
    off("books.py")
    off("lock.py")
    off("cache5.py", "LRAKSNM", "0", "1")
    off("noiseval.py")
    off("noiseval.py", "combine")
    off("lock.py", "full")
    off("dense.py", "bank")
    off("pauses.py")
    for seed in ["1701", "2903", "4709"]:
        off("dense.py", seed)
    off("experiment.py", "val", "1", "0")
    off("experiment.py", "select", "1")
    # Compressed bytes, job ordering and model hashes can differ. Bind the new
    # addendum to this replica's first decision, never edit the archived study.
    lock = folder / "results/selection.json"
    replica = json.loads(lock.read_text())
    original = json.loads((base / "results/selection.json").read_text())
    assert (
        replica["choice"] == original["choice"]
        and replica["parameters"] == original["parameters"]
    ), "Initial validation choices changed. Inspect the replication before continuing."
    script = folder / "addendum.py"
    h1 = hashlib.sha256((base / "results/selection.json").read_bytes()).hexdigest()
    h2 = hashlib.sha256(lock.read_bytes()).hexdigest()
    assert h1 in script.read_text()
    script.write_text(script.read_text().replace(h1, h2))
    off("addendum.py", "val")
    ext = json.loads((folder / "results/supplement.json").read_text())
    orig_ext = json.loads((base / "results/supplement.json").read_text())
    assert (
        ext["choice"] == orig_ext["choice"]
        and ext["parameters"] == orig_ext["parameters"]
    ), "Extra validation choices changed."
    off("verify_choices.py")
    for stage in ("fresh", "test"):
        off("experiment.py", stage, "1", "0")
        off("experiment.py", "collect", stage, "1")
        off("addendum.py", stage)
    for tool in ["report.py", "diagnose.py", "sensitivity.py"]:
        off(tool)


if __name__ == "__main__":
    main()
