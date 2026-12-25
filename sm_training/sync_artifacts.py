#!/usr/bin/env python3
"""Download a SageMaker model.tar.gz from S3 and extract into ./artifacts/."""
from __future__ import annotations

import argparse
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import boto3

ROOT = Path(__file__).resolve().parent.parent


def download_model_archive(s3_uri: str, dest_dir: Path) -> None:
    parsed = urlparse(s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError("Expected an s3://bucket/key URI")

    bucket = parsed.netloc
    key = parsed.path.lstrip("/")
    dest_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        boto3.client("s3").download_file(bucket, key, str(tmp_path))
        with tarfile.open(tmp_path, "r:gz") as archive:
            archive.extractall(dest_dir)
        print(f"Extracted SageMaker model into {dest_dir}")
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("s3_uri", help="S3 URI to model.tar.gz")
    parser.add_argument("--dest", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    download_model_archive(args.s3_uri, args.dest)


if __name__ == "__main__":
    main()