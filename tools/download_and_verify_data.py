"""Verify (and optionally download) the source FedMML CSV against its frozen SHA-256 digest."""

import argparse
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fedmml_triage.config import SOURCE, SPLIT_PLAN
from fedmml_triage.io import read_json, sha256

HF_RAW_URL = (
    "https://huggingface.co/datasets/olaflaitinen/fedmml-ed-triage/resolve/main/"
    "fedmml_ed_triage_dataset.csv"
)


def main():
    parser = argparse.ArgumentParser(description="Verify or download the FedMML source CSV.")
    parser.add_argument("--download", action="store_true", help="Download CSV from Hugging Face if missing.")
    args = parser.parse_args()

    plan = read_json(SPLIT_PLAN)
    expected = plan["source_sha256"]

    if not SOURCE.is_file():
        if not args.download:
            raise FileNotFoundError(
                f"Missing {SOURCE}. Re-run with --download or place the CC BY 4.0 FedMML CSV manually."
            )
        SOURCE.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading FedMML dataset from {HF_RAW_URL} ...")
        urllib.request.urlretrieve(HF_RAW_URL, SOURCE)

    actual = sha256(SOURCE)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {SOURCE}: got {actual}, expected {expected}")
    print(f"PASS: {SOURCE.relative_to(ROOT).as_posix()} matches SHA-256 ({actual})")


if __name__ == "__main__":
    main()
