from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np

from app.next_card import NEXT_CARD_FEATURE_NAMES, history_features, mask_and_normalize

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts" / "next_card"


class NextCardBundle:
    def __init__(self) -> None:
        self.model = None
        self.meta: Optional[Dict[str, Any]] = None

    def load(self) -> None:
        from app.s3_models import download_pack, load_from_s3_enabled

        if load_from_s3_enabled():
            download_pack("next_card", ARTIFACTS)
        path = ARTIFACTS / "model.joblib"
        if not path.is_file():
            raise FileNotFoundError(f"No next-card model at {path}. Run: python train_next_card.py")
        self.model = joblib.load(path)
        meta_path = ARTIFACTS / "meta.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}

    def predict(self, history: Sequence[str], top_k: int = 5) -> Tuple[str, Dict[str, float], int]:
        if self.model is None:
            raise RuntimeError("Next-card model not loaded")
        feats = history_features(history)
        x = np.array([feats], dtype=np.float32)
        pred_idx = int(self.model.predict(x)[0])
        proba = self.model.predict_proba(x)[0]
        names = self.meta.get("class_names") if self.meta else []
        prob_map = {str(names[i]): float(proba[i]) for i in range(len(proba))}
        label, top, n_rem = mask_and_normalize(prob_map, history, top_k=top_k)
        if names and pred_idx < len(names):
            _ = names[pred_idx]
        return label, top, n_rem


next_card_bundle = NextCardBundle()