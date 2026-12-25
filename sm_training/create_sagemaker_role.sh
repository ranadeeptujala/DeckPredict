#!/usr/bin/env bash
# Create IAM role for SageMaker training jobs (e.g. launch_cards_training_job.py)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
ROLE_NAME="${SAGEMAKER_ROLE_NAME:-XGBoostFastApiSageMakerExecutionRole}"
BUCKET="${SAGEMAKER_BUCKET:-}"

if [[ -z "$BUCKET" ]]; then
  echo "Usage: SAGEMAKER_BUCKET=your-bucket-name ./sm_training/create_sagemaker_role.sh"
  echo "Optional: SAGEMAKER_ROLE_NAME=MyRoleName"
  exit 1
fi

if ! command -v aws >/dev/null 2>&1; then
  echo "AWS CLI not found. Install: brew install awscli && aws configure"
  exit 1
fi

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
POLICY_FILE="$(mktemp)"
sed "s/__SAGEMAKER_BUCKET__/${BUCKET}/g" "$ROOT/iam/policy-training-execution.json" > "$POLICY_FILE"

if aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  echo "Role already exists: $ROLE_NAME (updating inline policy)"
else
  aws iam create-role \
    --role-name "$ROLE_NAME" \
    --description "SageMaker training for xgboost-fastapi" \
    --assume-role-policy-document "file://${ROOT}/iam/trust-sagemaker.json"
  echo "Created role: $ROLE_NAME"
fi

aws iam put-role-policy \
  --role-name "$ROLE_NAME" \
  --policy-name "XGBoostFastApiTraining" \
  --policy-document "file://${POLICY_FILE}"

rm -f "$POLICY_FILE"

ROLE_ARN="arn:aws:iam::${ACCOUNT_ID}:role/${ROLE_NAME}"
echo ""
echo "SageMaker execution role ready: ${ROLE_NAME}"
echo ""
echo "Add to sm_training/aws_config.env (gitignored; do not commit):"
echo "  SAGEMAKER_BUCKET=<same bucket you used for this script>"
echo "  SAGEMAKER_ROLE_ARN=arn:aws:iam::<account>:role/${ROLE_NAME}"
if [[ "${LOG_AWS_RESOURCES:-}" == "true" ]]; then
  echo ""
  echo "LOG_AWS_RESOURCES=true — full values:"
  echo "  SAGEMAKER_BUCKET=${BUCKET}"
  echo "  SAGEMAKER_ROLE_ARN=${ROLE_ARN}"
fi
echo ""
echo "Your IAM user must be allowed to pass this role (iam:PassRole) when starting training jobs."