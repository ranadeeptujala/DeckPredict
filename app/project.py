"""Project metadata (display name vs storage slug)."""

PROJECT_NAME = "DeckPredict"
PROJECT_TAGLINE = "A fun poker-themed card prediction toy"
PROJECT_DESCRIPTION = (
    "Lighthearted ML demo for poker fans: guess which card you're describing "
    "and what might come next from a shrinking deck. Built with XGBoost + FastAPI "
    "(optional AWS SageMaker / S3). Not a real poker solver — for learning and hacks only."
)
API_VERSION = "1.0.0"
# S3 key prefix; kept for existing buckets and paths.
STORAGE_SLUG = "xgboost-fastapi"