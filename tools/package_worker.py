"""Build a standalone worker archive containing only the selected profile."""

import argparse
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PROD = ROOT / "prod"
sys.path.insert(0, str(PROD))
import speech_boundary as worker


def package(profile, output):
    # Fail before writing if the profile, graphs or shared detector have drifted.
    worker._vad()
    worker._bundle(profile)
    files = [
        "speech_boundary.py",
        "suppression.py",
        "requirements.txt",
        "README.md",
        "SILERO_LICENSE.txt",
        "models/shared/vad.onnx",
        "models/shared/README.md",
        *(
            f"models/{profile}/{name}"
            for name in ("profile.json", "edges.onnx", "pause.onnx", "gaps.onnx", "README.md")
        ),
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w") as archive:
        for path in files:
            archive.writestr(ZipInfo(path), (PROD / path).read_bytes(), compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=tuple(worker.PROFILES))
    selected = parser.parse_args().profile
    target = ROOT / "build" / f"speech-boundary-{selected}.zip"
    package(selected, target)
    print(target)
