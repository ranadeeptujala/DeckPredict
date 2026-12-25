"""Redact bucket names and ARNs in logs unless LOG_AWS_RESOURCES=true."""
from __future__ import annotations

import os
import re
from urllib.parse import urlparse


def log_aws_resources() -> bool:
    raw = os.environ.get("LOG_AWS_RESOURCES", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def redact_s3_bucket(bucket: str, key: str = "") -> str:
    if log_aws_resources():
        if key:
            return f"s3://{bucket}/{key.lstrip('/')}"
        return f"s3://{bucket}"
    if key:
        return f"s3://<bucket>/{key.lstrip('/')}"
    return "s3://<bucket>"


def redact_s3_uri(uri: str) -> str:
    if log_aws_resources():
        return uri
    parsed = urlparse(uri)
    if parsed.scheme != "s3":
        return "<redacted-uri>"
    key = parsed.path.lstrip("/")
    return redact_s3_bucket(parsed.netloc, key)


def redact_role_arn(arn: str) -> str:
    if log_aws_resources():
        return arn
    return re.sub(r"arn:aws:iam::\d+:", "arn:aws:iam::<account>:", arn)