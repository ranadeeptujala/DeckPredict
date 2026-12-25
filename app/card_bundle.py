from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np

from app.cards_data import card_feature_vector

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts" / "cards"


class CardModelBundle:
    def __init__(self) -> None:
        self.model = None
        self.meta: Optional[Dict[str, Any]] = None

    def load(self) -> None:
        from app.s3_models import download_pack, load_from_s3_enabled

        if load_from_s3_enabled():
            download_pack("cards", ARTIFACTS)
        model_path = ARTIFACTS / "model.joblib"
        meta_path = ARTIFACTS / "meta.json"
        if not model_path.is_file():
            raise FileNotFoundError(
                f"No card model at {model_path}. Run: python train_cards.py"
            )
        self.model = joblib.load(model_path)
        self.meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}

    def predict(self, rank: str, suit: str) -> Tuple[int, str, Dict[str, float]]:
        if self.model is None or self.meta is None:
            raise RuntimeError("Card model not loaded")
        features = card_feature_vector(rank, suit)
        x = np.array([features], dtype=np.float32)
        pred = int(self.model.predict(x)[0])
        proba = self.model.predict_proba(x)[0]
        names = self.meta.get("class_names", [])
        prob_map = {str(names[i]): float(proba[i]) for i in range(min(len(names), len(proba)))}
        label = str(names[pred]) if pred < len(names) else str(pred)
        return pred, label, prob_map


card_bundle = CardModelBundle()