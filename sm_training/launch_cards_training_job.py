#!/usr/bin/env python3
"""Train 52-card model on SageMaker (or locally with --local)."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
SM_DIR = ROOT / "sm_training"
CARDS_PKG = SM_DIR / "cards_sagemaker"
CONFIG_FILE = SM_DIR / "aws_config.env"
ARTIFACTS_CARDS = ROOT / "artifacts" / "cards"


def load_aws_config_file() -> None:
    if not CONFIG_FILE.is_file():
        return
    for line in CONFIG_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def _env(name: str) -> Optional[str]:
    value = os.environ.get(name)
    return value.strip() if value else None


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SageMaker training for 52 playing cards.")
    p.add_argument("--local", action="store_true", help="Train on this Mac → artifacts/cards/")
    p.add_argument(
        "--aws",
        action="store_true",
        help="SageMaker job (uploads train.csv to S3 for training).",
    )
    p.add_argument("--bucket", default=_env("SAGEMAKER_BUCKET"))
    p.add_argument("--role", default=_env("SAGEMAKER_ROLE_ARN"))
    p.add_argument("--region", default=_env("AWS_DEFAULT_REGION") or "us-east-1")
    p.add_argument("--instance-type", default=os.environ.get("SAGEMAKER_INSTANCE_TYPE", "ml.m5.large"))
    p.add_argument("--framework-version", default=os.environ.get("SAGEMAKER_XGBOOST_VERSION", "1.7-1"))
    p.add_argument("--sync", action="store_true", help="Download model into artifacts/cards/")
    return p.parse_args(argv)


def run_local() -> None:
    subprocess.check_call([sys.executable, str(SM_DIR / "cards_prepare_data.py")], cwd=ROOT)
    env = os.environ.copy()
    env["SM_CHANNEL_TRAINING"] = str(SM_DIR / "cards_data")
    env["SM_MODEL_DIR"] = str(ARTIFACTS_CARDS)
    subprocess.check_call(
        [sys.executable, str(CARDS_PKG / "train_entry.py")],
        cwd=str(CARDS_PKG),
        env=env,
    )
    print(f"Card model -> {ARTIFACTS_CARDS / 'model.joblib'}")


def launch_aws(args: argparse.Namespace) -> None:
    try:
        import boto3
        from sagemaker.inputs import TrainingInput
        from sagemaker.session import Session
        from sagemaker.xgboost import XGBoost
    except ImportError:
        print("pip install -r requirements-sagemaker.txt", file=sys.stderr)
        return

    if not args.bucket or not args.role:
        print("Set SAGEMAKER_BUCKET and SAGEMAKER_ROLE_ARN in sm_training/aws_config.env")
        return

    subprocess.check_call([sys.executable, str(SM_DIR / "cards_prepare_data.py")], cwd=ROOT)
    session = Session(boto_session=boto3.Session(region_name=args.region))
    data_uri = session.upload_data(
        path=str(SM_DIR / "cards_data"),
        bucket=args.bucket,
        key_prefix="xgboost-fastapi/cards-training",
    )
    estimator = XGBoost(
        entry_point="train_entry.py",
        source_dir=str(CARDS_PKG),
        dependencies=[str(SM_DIR / "requirements-train.txt")],
        framework_version=args.framework_version,
        py_version="py3",
        role=args.role,
        instance_count=1,
        instance_type=args.instance_type,
        sagemaker_session=session,
        output_path=f"s3://{args.bucket}/xgboost-fastapi/cards-output",
    )
    from app.aws_redact import redact_s3_uri

    print(f"Cards training data -> {redact_s3_uri(data_uri)}")
    estimator.fit({"training": TrainingInput(data_uri, content_type="text/csv")})
    print(f"Done. Model artifact: {redact_s3_uri(estimator.model_data)}")
    if args.sync:
        subprocess.check_call(
            [
                sys.executable,
                str(SM_DIR / "sync_artifacts.py"),
                estimator.model_data,
                "--dest",
                str(ARTIFACTS_CARDS),
            ],
            cwd=ROOT,
        )


def _use_sagemaker_cloud(args: argparse.Namespace) -> bool:
    if args.local:
        return False
    if not args.bucket or not args.role:
        return False
    if args.aws:
        return True
    from app.s3_models import load_aws_env, upload_training_data_to_s3_enabled

    load_aws_env()
    return upload_training_data_to_s3_enabled()


def main() -> None:
    load_aws_config_file()
    args = parse_args()
    if _use_sagemaker_cloud(args):
        launch_aws(args)
        return
    if args.bucket and args.role and not args.local:
        print(
            "Local training: train.csv -> sm_training/cards_data/, "
            "model.joblib -> artifacts/cards/ "
            "(set UPLOAD_TRAINING_DATA_TO_S3=true or use --aws for SageMaker).\n"
        )
    elif not args.bucket or not args.role:
        print("AWS not configured — training cards locally.\n")
    run_local()


if __name__ == "__main__":
    main()