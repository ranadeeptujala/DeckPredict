#!/usr/bin/env python3
"""SageMaker entry: train 52-card XGBoost classifier."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from cards_data import FEATURE_NAMES


def _paths() -> Tuple[Path, Path]:
    train_channel = os.environ.get("SM_CHANNEL_TRAINING")
    model_dir = os.environ.get("SM_MODEL_DIR")
    data_dir = Path(train_channel) if train_channel else Path(__file__).resolve().parent.parent / "cards_data"
    out_dir = Path(model_dir) if model_dir else Path(__file__).resolve().parent.parent.parent / "artifacts" / "cards"
    return data_dir, out_dir


def _load_meta(data_dir: Path) -> Dict[str, Any]:
    meta_path = data_dir / "dataset_meta.json"
    if meta_path.is_file():
        return json.loads(meta_path.read_text())
    return {"class_names": [str(i) for i in range(52)]}


def train_and_save(data_dir: Path, out_dir: Path) -> None:
    df = pd.read_csv(data_dir / "train.csv")
    if "label" not in df.columns:
        raise ValueError("train.csv must include label column")
    y = df["label"].astype(int).to_numpy()
    X = df.drop(columns=["label"]).astype(np.float32).to_numpy()
    meta_src = _load_meta(data_dir)
    class_names = list(meta_src.get("class_names", []))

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
        "trained_on": "sagemaker" if os.environ.get("SM_MODEL_DIR") else "local",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.joblib")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved model -> {out_dir / 'model.joblib'}")
    print(f"accuracy={meta['metrics']['accuracy']:.4f}")


def main() -> None:
    data_dir, out_dir = _paths()
    train_and_save(data_dir, out_dir)


if __name__ == "__main__":
    main()