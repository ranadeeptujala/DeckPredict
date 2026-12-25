#!/usr/bin/env python3
"""Upload local model.joblib + meta.json files to S3."""
from app.s3_models import load_aws_env, upload_all_local_models

if __name__ == "__main__":
    load_aws_env()
    upload_all_local_models()