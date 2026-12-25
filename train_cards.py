#!/usr/bin/env python3
"""Train XGBoost to classify all 52 playing cards."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from app.cards_data import FEATURE_NAMES, build_training_arrays

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts" / "cards"


def main() -> None:
    X, y, class_names = build_training_arrays()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        eval_metric="mlogloss",
        objective="multi:softprob",
        num_class=52,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    meta = {
        "task": "multiclass_classification",
        "dataset": "playing_cards_52",
        "feature_names": FEATURE_NAMES,
        "class_names": class_names,
        "n_features": len(FEATURE_NAMES),
        "n_classes": 52,
        "metrics": {"accuracy": float(accuracy_score(y_test, preds))},
    }

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS / "model.joblib")
    (ARTIFACTS / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved -> {ARTIFACTS / 'model.joblib'}")
    print(f"accuracy={meta['metrics']['accuracy']:.4f} ({len(class_names)} cards)")


if __name__ == "__main__":
    main()