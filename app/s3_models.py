"""Download / upload card model.joblib + meta.json on S3."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "sm_training" / "aws_config.env"
MODEL_FILES = ("model.joblib", "meta.json")


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def load_aws_env() -> None:
    if not CONFIG.is_file():
        return
    for line in CONFIG.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def store_models_locally() -> bool:
    """Default true: keep model.joblib + meta.json under artifacts/."""
    load_aws_env()
    if _env_flag("STORE_MODELS_LOCALLY", default=True):
        return True
    return not _env_flag("STORE_MODELS_IN_S3", default=False)


def load_from_s3_enabled() -> bool:
    load_aws_env()
    if store_models_locally() and not _env_flag("LOAD_MODELS_FROM_S3", default=False):
        return False
    return _env_flag("LOAD_MODELS_FROM_S3", default=False)


def upload_models_to_s3_enabled() -> bool:
    load_aws_env()
    if store_models_locally() and not _env_flag("UPLOAD_MODELS_TO_S3", default=False):
        return False
    return _env_flag("UPLOAD_MODELS_TO_S3", default=False)


def upload_training_data_to_s3_enabled() -> bool:
    """train.csv lives under sm_training/cards_data/ unless this is true."""
    load_aws_env()
    return _env_flag("UPLOAD_TRAINING_DATA_TO_S3", default=False)


def _bucket() -> Optional[str]:
    load_aws_env()
    return os.environ.get("MODEL_S3_BUCKET") or os.environ.get("SAGEMAKER_BUCKET")


def _prefix() -> str:
    return os.environ.get("MODEL_S3_PREFIX", "xgboost-fastapi/models").strip("/")


def _s3_client():
    import boto3

    region = os.environ.get("AWS_DEFAULT_REGION") or os.environ.get("AWS_REGION")
    return boto3.client("s3", region_name=region)


def s3_key(model_pack: str, filename: str) -> str:
    return f"{_prefix()}/{model_pack}/{filename}"


def download_pack(model_pack: str, local_dir: Path, force: bool = False) -> bool:
    bucket = _bucket()
    if not bucket:
        return False
    local_dir.mkdir(parents=True, exist_ok=True)
    s3 = _s3_client()
    for name in MODEL_FILES:
        dest = local_dir / name
        if dest.is_file() and not force:
            continue
        key = s3_key(model_pack, name)
        try:
            s3.download_file(bucket, key, str(dest))
            from app.aws_redact import redact_s3_bucket

            print(f"S3: {redact_s3_bucket(bucket, key)} -> {dest}")
        except Exception as err:
            if "404" in str(err) or "NoSuchKey" in str(err):
                continue
            raise
    return True


def sync_packs_for_api() -> None:
    if not load_from_s3_enabled():
        return
    download_pack("cards", ROOT / "artifacts" / "cards")
    download_pack("next_card", ROOT / "artifacts" / "next_card")


def upload_pack(model_pack: str, local_dir: Path) -> None:
    if not upload_models_to_s3_enabled():
        print(
            "UPLOAD_MODELS_TO_S3 is false — keeping model.joblib and meta.json local only."
        )
        return
    bucket = _bucket()
    if not bucket:
        raise SystemExit("Set MODEL_S3_BUCKET or SAGEMAKER_BUCKET in sm_training/aws_config.env")
    s3 = _s3_client()
    for name in MODEL_FILES:
        path = local_dir / name
        if not path.is_file():
            print(f"Skip missing {path}")
            continue
        key = s3_key(model_pack, name)
        s3.upload_file(str(path), bucket, key)
        from app.aws_redact import redact_s3_bucket

        print(f"Uploaded {path} -> {redact_s3_bucket(bucket, key)}")


def upload_all_local_models() -> None:
    load_aws_env()
    if not upload_models_to_s3_enabled():
        print(
            "UPLOAD_MODELS_TO_S3 is false — models stay in artifacts/ (not sent to S3)."
        )
        return
    upload_pack("cards", ROOT / "artifacts" / "cards")
    upload_pack("next_card", ROOT / "artifacts" / "next_card")