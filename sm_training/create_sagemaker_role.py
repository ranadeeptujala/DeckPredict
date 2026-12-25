#!/usr/bin/env python3
"""Create SageMaker execution role via AWS API (no JSON paste in console).

Spyder: run this file after setting SAGEMAKER_BUCKET in aws_config.env or environment.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SM_DIR = Path(__file__).resolve().parent
ROOT = SM_DIR.parent
CONFIG_FILE = SM_DIR / "aws_config.env"
TRUST_FILE = SM_DIR / "iam" / "trust-sagemaker.json"
POLICY_TEMPLATE = SM_DIR / "iam" / "policy-training-execution.json"
ROLE_NAME = os.environ.get("SAGEMAKER_ROLE_NAME", "XGBoostFastApiSageMakerExecutionRole")


def load_config_file() -> None:
    if not CONFIG_FILE.is_file():
        return
    for line in CONFIG_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def main() -> None:
    load_config_file()
    bucket = os.environ.get("SAGEMAKER_BUCKET", "").strip()
    if not bucket:
        print(
            "Set SAGEMAKER_BUCKET in sm_training/aws_config.env or your environment.\n"
            "Example aws_config.env:\n"
            "  SAGEMAKER_BUCKET=my-bucket-name\n",
            file=sys.stderr,
        )
        raise SystemExit(1)

    try:
        import boto3
        from botocore.exceptions import ClientError
    except ImportError:
        print("pip install boto3", file=sys.stderr)
        raise SystemExit(1) from None

    iam = boto3.client("iam")
    trust = TRUST_FILE.read_text()
    policy_body = POLICY_TEMPLATE.read_text().replace("__SAGEMAKER_BUCKET__", bucket)

    try:
        iam.get_role(RoleName=ROLE_NAME)
        print(f"Role exists: {ROLE_NAME} (updating policy)")
    except ClientError as err:
        if err.response["Error"]["Code"] != "NoSuchEntity":
            raise
        iam.create_role(
            RoleName=ROLE_NAME,
            Description="SageMaker training for xgboost-fastapi",
            AssumeRolePolicyDocument=trust,
        )
        print(f"Created role: {ROLE_NAME}")

    iam.put_role_policy(
        RoleName=ROLE_NAME,
        PolicyName="XGBoostFastApiTraining",
        PolicyDocument=policy_body,
    )

    account = boto3.client("sts").get_caller_identity()["Account"]
    role_arn = f"arn:aws:iam::{account}:role/{ROLE_NAME}"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from app.aws_redact import log_aws_resources, redact_role_arn, redact_s3_bucket

    print("\nSageMaker execution role created.")
    print("Add these lines to sm_training/aws_config.env (gitignored):\n")
    if log_aws_resources():
        print(f"  SAGEMAKER_BUCKET={bucket}")
        print(f"  SAGEMAKER_ROLE_ARN={role_arn}")
    else:
        print("  SAGEMAKER_BUCKET=<your-bucket-name>")
        print(f"  SAGEMAKER_ROLE_ARN={redact_role_arn(role_arn)}")
        print("\n(Set LOG_AWS_RESOURCES=true to print real bucket/ARN in this terminal only.)")


if __name__ == "__main__":
    main()