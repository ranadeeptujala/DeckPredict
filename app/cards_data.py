"""Standard 52-card deck: features and labels for training."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

SUITS = ("hearts", "diamonds", "clubs", "spades")
SUIT_TO_ID = {s: i for i, s in enumerate(SUITS)}
RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
RANK_TO_ID = {r: i for i, r in enumerate(RANKS)}


def rank_to_value(rank: str) -> int:
    r = rank.upper() if len(rank) == 1 else rank
    if r == "A":
        return 1
    if r in ("J", "Q", "K"):
        return {"J": 11, "Q": 12, "K": 13}[r]
    return int(r)


def card_label(rank: str, suit: str) -> str:
    return f"{rank}{suit[0].upper()}"


SUIT_LETTER_TO_NAME = {"H": "hearts", "D": "diamonds", "C": "clubs", "S": "spades"}


def all_card_labels() -> List[str]:
    return [card_label(r, s) for s in SUITS for r in RANKS]


def parse_card_label(label: str) -> Tuple[str, str]:
    """Parse '7H', '10S', 'AH' into (rank, suit_name)."""
    label = label.strip().upper()
    if len(label) < 2:
        raise ValueError(f"Invalid card label: {label!r}")
    suit_letter = label[-1]
    rank_part = label[:-1]
    if suit_letter not in SUIT_LETTER_TO_NAME:
        raise ValueError(f"Unknown suit in {label!r}")
    rank_norm = "10" if rank_part == "10" else rank_part
    if rank_norm not in RANKS:
        raise ValueError(f"Unknown rank in {label!r}")
    return rank_norm, SUIT_LETTER_TO_NAME[suit_letter]


def all_cards() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for suit in SUITS:
        for rank in RANKS:
            label = card_label(rank, suit)
            rows.append(
                {
                    "card_id": len(rows),
                    "card_label": label,
                    "rank": rank,
                    "suit": suit,
                    "rank_value": rank_to_value(rank),
                    "suit_id": SUIT_TO_ID[suit],
                    "is_red": int(suit in ("hearts", "diamonds")),
                    "is_face": int(rank in ("J", "Q", "K")),
                }
            )
    return rows


def card_feature_vector(rank: str, suit: str) -> List[float]:
    """Features used at train and inference time (6 floats)."""
    rank = rank if rank in RANKS else rank.upper()
    suit = suit.lower()
    if rank not in RANK_TO_ID or suit not in SUIT_TO_ID:
        raise ValueError(f"Unknown rank/suit: {rank!r} / {suit!r}")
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


FEATURE_NAMES = [
    "rank_value",
    "suit_id",
    "is_red",
    "is_face",
    "is_high_rank",
    "rank_normalized",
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

    for row in all_cards():
        label = str(row["card_label"])
        class_names.append(label)
        cid = int(row["card_id"])
        base = card_feature_vector(str(row["rank"]), str(row["suit"]))
        for _ in range(samples_per_card):
            noisy = [v + float(rng.normal(0, noise)) for v in base]
            X_list.append(noisy)
            y_list.append(cid)

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32), class_names