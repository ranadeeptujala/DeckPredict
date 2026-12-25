#!/usr/bin/env python3
"""Train model to predict next card given draw history (shuffled-deck sequences)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from app.cards_data import all_card_labels
from app.next_card import NEXT_CARD_FEATURE_NAMES, history_features

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts" / "next_card"


def build_sequence_dataset(
    n_shuffles: int = 3000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    class_names = all_card_labels()
    label_to_id = {c: i for i, c in enumerate(class_names)}
    X_rows: list[list[float]] = []
    y_rows: list[int] = []

    deck = class_names[:]
    for _ in range(n_shuffles):
        order = deck[:]
        rng.shuffle(order)
        for i in range(len(order) - 1):
            hist = order[: i + 1]
            nxt = order[i + 1]
            X_rows.append(history_features(hist))
            y_rows.append(label_to_id[nxt])

    return (
        np.array(X_rows, dtype=np.float32),
        np.array(y_rows, dtype=np.int32),
        class_names,
    )


def main() -> None:
    X, y, class_names = build_sequence_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    model = XGBClassifier(
        n_estimators=250,
        max_depth=8,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        objective="multi:softprob",
        num_class=52,
        eval_metric="mlogloss",
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    meta = {
        "task": "next_card_prediction",
        "dataset": "shuffled_deck_sequences",
        "feature_names": NEXT_CARD_FEATURE_NAMES,
        "class_names": class_names,
        "n_features": len(NEXT_CARD_FEATURE_NAMES),
        "n_classes": 52,
        "metrics": {"accuracy": float(accuracy_score(y_test, preds))},
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS / "model.joblib")
    (ARTIFACTS / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved -> {ARTIFACTS / 'model.joblib'}")
    print(f"accuracy={meta['metrics']['accuracy']:.4f}")


if __name__ == "__main__":
    main()