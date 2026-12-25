#!/usr/bin/env python3
"""Export 52-card training data to CSV for SageMaker."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.cards_data import FEATURE_NAMES, build_training_arrays

DATA_DIR = Path(__file__).resolve().parent / "cards_data"


def main() -> Path:
    X, y, class_names = build_training_arrays()
    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    df["label"] = y
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_path = DATA_DIR / "train.csv"
    df.to_csv(train_path, index=False)
    meta = {
        "dataset": "playing_cards_52",
        "feature_names": FEATURE_NAMES,
        "class_names": class_names,
        "n_features": len(FEATURE_NAMES),
        "n_classes": 52,
        "n_samples": len(df),
    }
    (DATA_DIR / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {train_path} ({len(df)} rows, 52 card classes)")
    return DATA_DIR


if __name__ == "__main__":
    main()