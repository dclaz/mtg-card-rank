"""Shared Plackett-Luce / Davidson-draw pod likelihood utilities (PyTorch)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def outcome_log_probs(eta: torch.Tensor, tie_logit: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (log P(win seat j), log P(draw)) for log-strengths eta [B, 4].

    Draw model (METHODOLOGIES.md section 1):
        tau = theta * sum_j exp(eta_j), theta = exp(tie_logit)
        P(win j) = exp(eta_j) / (tau + sum_j exp(eta_j)) = (1 - p_draw) * softmax(eta)_j
        P(draw)  = theta / (1 + theta) = sigmoid(tie_logit)
    Hence log P(win j) = log_softmax(eta)_j + log(1 - p_draw), log P(draw) = log p_draw.
    """
    log_p_win = F.log_softmax(eta, dim=1) + F.logsigmoid(-tie_logit)
    log_p_draw = F.logsigmoid(tie_logit)
    return log_p_win, log_p_draw


def outcome_nll(
    eta: torch.Tensor,
    outcome_code: torch.Tensor,
    tie_logit: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean negative log-likelihood. outcome_code: 0=draw, 1..4=winning seat."""
    b = eta.shape[0]
    log_p_win, log_p_draw = outcome_log_probs(eta, tie_logit)
    win_idx = (outcome_code - 1).clamp(min=0).long().view(-1, 1)
    log_p_winning = log_p_win.gather(1, win_idx).squeeze(1)
    is_draw = outcome_code == 0
    nll = torch.where(is_draw, -log_p_draw.expand(b), -log_p_winning)
    if weights is not None:
        return (nll * weights).mean()
    return nll.mean()


def predict_probs_from_eta(
    eta: torch.Tensor, tie_logit: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (conditional win probs [B,4] summing to 1, scalar p_draw)."""
    p_draw = torch.sigmoid(tie_logit)
    win_cond = F.softmax(eta, dim=1)
    return win_cond, p_draw
