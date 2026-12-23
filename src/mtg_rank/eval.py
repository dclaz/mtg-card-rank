"""Shared evaluation, temporal weighting, baselines, and LCB Fisher utilities."""

from __future__ import annotations

import numpy as np


def _log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    z = x - m
    return z - np.log(np.sum(np.exp(z), axis=axis, keepdims=True))


def evaluate_pod_predictions(
    win_probs: np.ndarray,
    p_draw: float | np.ndarray,
    outcome_code: np.ndarray,
) -> dict:
    """Evaluate pod outcome probabilities.

    win_probs: [N,4] conditional P(seat j wins | pod not drawn), rows sum to 1.
    p_draw: scalar or [N] probability the pod is a draw.
    outcome_code: [N] int, 0 = draw, 1..4 = winning seat.
    """
    win_probs = np.asarray(win_probs, dtype=np.float64)
    outcome_code = np.asarray(outcome_code, dtype=np.int64)
    n = outcome_code.shape[0]
    if n == 0:
        return {"n": 0}
    p_draw_arr = np.broadcast_to(np.asarray(p_draw, dtype=np.float64), (n,)).copy()
    is_draw = outcome_code == 0
    win_seat = np.clip(outcome_code - 1, 0, 3)
    log_p = np.empty(n, dtype=np.float64)
    log_p[is_draw] = np.log(np.clip(p_draw_arr[is_draw], 1e-12, 1.0))
    win_rows = ~is_draw
    log_p[win_rows] = (
        np.log(np.clip(1.0 - p_draw_arr[win_rows], 1e-12, 1.0))
        + np.log(np.clip(win_probs[np.arange(n)[win_rows], win_seat[win_rows]], 1e-12, 1.0))
    )
    nll = -log_p
    win_n = int(win_rows.sum())
    top1 = 0.0
    mean_winner_p = 0.0
    if win_n:
        top1 = float(np.mean(np.argmax(win_probs[win_rows], axis=1) == win_seat[win_rows]))
        mean_winner_p = float(np.mean(win_probs[np.arange(n)[win_rows], win_seat[win_rows]]))
    return {
        "n": int(n),
        "n_wins": win_n,
        "n_draws": int(is_draw.sum()),
        "actual_draw_rate": float(is_draw.mean()),
        "pred_draw_rate": float(p_draw_arr.mean()),
        "log_loss": float(nll.mean()),
        "brier_seat": float(np.mean(np.sum((win_probs - np.eye(4)[win_seat]) ** 2, axis=1))),
        "winner_top1_accuracy": top1,
        "mean_win_prob_of_winner": mean_winner_p,
    }


def seat_only_baseline(train_outcome_code: np.ndarray) -> tuple[np.ndarray, float]:
    """MLE seat-only baseline: empirical draw rate and seat win distribution (conditional on win)."""
    oc = np.asarray(train_outcome_code, dtype=np.int64)
    p_draw = float(np.mean(oc == 0)) if oc.size else 0.0
    win_seats = oc[oc > 0] - 1
    counts = np.bincount(win_seats, minlength=4).astype(np.float64)
    if counts.sum() == 0:
        probs = np.ones(4) / 4.0
    else:
        probs = counts / counts.sum()
    return probs, p_draw


def uniform_baseline(train_outcome_code: np.ndarray) -> tuple[np.ndarray, float]:
    oc = np.asarray(train_outcome_code, dtype=np.int64)
    p_draw = float(np.mean(oc == 0)) if oc.size else 0.0
    return np.ones(4) / 4.0, p_draw


def exponential_time_weights(
    start_ts: np.ndarray, reference_ts: float, half_life_days: float | None
) -> np.ndarray:
    """w(t) = 0.5 ** (age_days / half_life), normalized to mean 1."""
    ts = np.asarray(start_ts, dtype=np.float64)
    if half_life_days is None or half_life_days <= 0 or ts.size == 0:
        return np.ones_like(ts)
    age_days = np.maximum(0.0, (reference_ts - ts) / 86400.0)
    w = np.exp(-np.log(2.0) * age_days / float(half_life_days))
    mean = w.mean()
    return w / mean if mean > 0 else np.ones_like(w)


def diagonal_card_fisher(
    win_probs: np.ndarray,
    win_deck_ids: np.ndarray,
    padded_deck_cards: np.ndarray,
    n_cards: int,
    weights: np.ndarray | None = None,
    chunk_size: int = 1000,
) -> np.ndarray:
    """Diagonal expected Fisher information per card for the pod softmax.

    For a win pod m with seat probabilities p_j and binary card presence x_jk,
    the softmax Hessian diagonal is sum_j p_j (x_jk - mean_k)^2 =
    s1*(1-s1), where s1 = sum_{j: card absent/present} p_j for presence.
    Draw pods contribute nothing (draw probability independent of eta).
    """
    win_probs = np.asarray(win_probs, dtype=np.float32)
    win_deck_ids = np.asarray(win_deck_ids, dtype=np.int64)
    n = win_probs.shape[0]
    info = np.zeros(int(n_cards), dtype=np.float64)
    if n == 0:
        return info
    w = np.ones(n, dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
    padded = padded_deck_cards
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        b = end - start
        cards = np.asarray(padded[win_deck_ids[start:end]])  # [B,4,L]
        valid = cards < n_cards
        s1 = np.zeros((b, n_cards), dtype=np.float32)
        rows_base = np.arange(b, dtype=np.int64)
        for j in range(4):
            mask = valid[:, j, :]
            flat_cards = cards[:, j, :][mask].astype(np.int64)
            if flat_cards.size == 0:
                continue
            row_counts = mask.sum(axis=1)
            flat_rows = np.repeat(rows_base, row_counts)
            flat_p = np.repeat(win_probs[start:end, j], row_counts).astype(np.float32)
            np.add.at(s1, (flat_rows, flat_cards), flat_p)
        contrib = (s1 * (1.0 - s1)) * w[start:end, None]
        info += contrib.sum(axis=0, dtype=np.float64)
    return info
