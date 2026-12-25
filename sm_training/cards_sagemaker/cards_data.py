"""Deck features for SageMaker (kept in sync with app/cards_data.py)."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

SUITS = ("hearts", "diamonds", "clubs", "spades")
SUIT_TO_ID = {s: i for i, s in enumerate(SUITS)}
RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
RANK_TO_ID = {r: i for i, r in enumerate(RANKS)}

FEATURE_NAMES = [
    "rank_value",
    "suit_id",
    "is_red",
    "is_face",
    "is_high_rank",
    "rank_normalized",
]


def rank_to_value(rank: str) -> int:
    r = rank.upper() if len(rank) == 1 else rank
    if r == "A":
        return 1
    if r in ("J", "Q", "K"):
        return {"J": 11, "Q": 12, "K": 13}[r]
    return int(r)


def card_label(rank: str, suit: str) -> str:
    return f"{rank}{suit[0].upper()}"


def card_feature_vector(rank: str, suit: str) -> List[float]:
    rank = rank if rank in RANKS else rank.upper()
    suit = suit.lower()
    rv = rank_to_value(rank)
    sid = SUIT_TO_ID[suit]
    return [
        float(rv),
        float(sid),
        float(suit in ("hearts", "diamonds")),
        float(rank in ("J", "Q", "K")),
        float(rv >= 10),
        float(rv / 13.0),
    ]


def build_training_arrays(
    samples_per_card: int = 80,
    noise: float = 0.02,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    rng = np.random.default_rng(seed)
    X_list: List[List[float]] = []
    y_list: List[int] = []
    class_names: List[str] = []
    card_id = 0
    for suit in SUITS:
        for rank in RANKS:
            class_names.append(card_label(rank, suit))
            base = card_feature_vector(rank, suit)
            for _ in range(samples_per_card):
                noisy = [v + float(rng.normal(0, noise)) for v in base]
                X_list.append(noisy)
                y_list.append(card_id)
            card_id += 1
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32), class_names