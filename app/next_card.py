"""Features and inference helpers for next-card prediction."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from app.cards_data import (
    RANKS,
    SUITS,
    all_card_labels,
    card_feature_vector,
    parse_card_label,
)

NEXT_CARD_FEATURE_NAMES = [
    "n_drawn_normalized",
    "last_rank_value",
    "last_suit_id",
    "last_is_red",
    "last_is_face",
    "last_is_high_rank",
    "last_rank_normalized",
    "hist_hearts_frac",
    "hist_diamonds_frac",
    "hist_clubs_frac",
    "hist_spades_frac",
] + [f"hist_rank_{r}_frac" for r in RANKS]


def history_features(history: Sequence[str]) -> List[float]:
    if not history:
        return [0.0] * len(NEXT_CARD_FEATURE_NAMES)
    labels = [lbl.strip().upper() for lbl in history]
    for lbl in labels:
        parse_card_label(lbl)

    n = len(labels)
    last_rank, last_suit = parse_card_label(labels[-1])
    last_vec = card_feature_vector(last_rank, last_suit)
    suit_counts = {s: 0 for s in SUITS}
    rank_counts = {r: 0 for r in RANKS}
    for lbl in labels:
        r, s = parse_card_label(lbl)
        suit_counts[s] += 1
        rank_counts[r] += 1

    denom = float(max(n, 1))
    feats: List[float] = [n / 52.0]
    feats.extend(last_vec)
    feats.extend(suit_counts[s] / denom for s in SUITS)
    feats.extend(rank_counts[r] / denom for r in RANKS)
    return feats


def remaining_labels(history: Sequence[str]) -> List[str]:
    drawn = {lbl.strip().upper() for lbl in history}
    for lbl in drawn:
        parse_card_label(lbl)
    if len(drawn) != len(history):
        raise ValueError("Duplicate cards in history")
    return [c for c in all_card_labels() if c not in drawn]


def mask_and_normalize(
    prob_map: Dict[str, float],
    history: Sequence[str],
    top_k: int = 5,
) -> Tuple[str, Dict[str, float], int]:
    remaining = remaining_labels(history)
    if not remaining:
        raise ValueError("Deck empty — no next card")
    masked = {c: float(prob_map.get(c, 0.0)) for c in remaining}
    total = sum(masked.values())
    if total <= 0:
        uniform = 1.0 / len(remaining)
        masked = {c: uniform for c in remaining}
    else:
        masked = {c: v / total for c, v in masked.items()}
    best = max(masked.items(), key=lambda x: x[1])
    top = dict(sorted(masked.items(), key=lambda x: -x[1])[:top_k])
    return best[0], top, len(remaining)


def uniform_next(history: Sequence[str], top_k: int = 5) -> Tuple[str, Dict[str, float], int]:
    remaining = remaining_labels(history)
    if not remaining:
        raise ValueError("Deck empty — no next card")
    p = 1.0 / len(remaining)
    probs = {c: p for c in remaining}
    top = dict(sorted(probs.items(), key=lambda x: -x[1])[:top_k])
    return remaining[0], top, len(remaining)