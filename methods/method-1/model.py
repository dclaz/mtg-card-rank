"""Method 1: Regularized Plackett-Luce / Davidson-draw pod model.

eta_{m,i} = gamma_seat(i) + u_{pilot_i} + alpha_{commander_i} + x_i^T beta
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PodPlackettLuceModel(nn.Module):
    def __init__(
        self,
        n_cards: int,
        n_pilots: int,
        n_commanders: int,
        tie_logit_init: float,
        *,
        use_cards: bool = True,
        use_pilots: bool = True,
        use_commanders: bool = True,
    ) -> None:
        super().__init__()
        self.n_cards = int(n_cards)
        self.use_cards = use_cards
        self.use_pilots = use_pilots
        self.use_commanders = use_commanders
        # gamma_1 fixed at 0 for identifiability; free offsets for seats 2..4.
        self.seat_effect = nn.Parameter(torch.zeros(3))
        self.tie_logit = nn.Parameter(torch.tensor(float(tie_logit_init)))
        if use_cards:
            self.beta = nn.Parameter(torch.zeros(self.n_cards))
        if use_pilots:
            self.pilot_effect = nn.Parameter(torch.zeros(int(n_pilots)))
        if use_commanders:
            self.commander_effect = nn.Parameter(torch.zeros(int(n_commanders)))

    def forward(
        self,
        deck_idx: torch.Tensor,
        pilot_idx: torch.Tensor,
        commander_idx: torch.Tensor,
        deck_card_matrix: torch.Tensor,
    ) -> torch.Tensor:
        """Return eta [B,4]. deck_idx/pilot_idx/commander_idx are Long [B,4]."""
        b = deck_idx.shape[0]
        eta = torch.zeros((b, 4), dtype=self.seat_effect.dtype, device=deck_idx.device)
        if self.use_cards:
            beta_full = torch.cat([self.beta, self.beta.new_zeros(1)])
            cards = deck_card_matrix[deck_idx]  # [B,4,L], sentinel -> last zero entry
            eta = eta + beta_full[cards].sum(dim=2)
        if self.use_pilots:
            eta = eta + self.pilot_effect[pilot_idx]
        if self.use_commanders:
            eta = eta + self.commander_effect[commander_idx]
        # Seat 1 offset fixed at 0.
        seat = torch.cat(
            [torch.zeros((b, 1), dtype=eta.dtype, device=eta.device), self.seat_effect.expand(b, 3)],
            dim=1,
        )
        return eta + seat

    def regularization(
        self,
        *,
        l1: float,
        l2: float,
        pilot_l2: float,
        commander_l2: float,
        seat_l2: float,
    ) -> torch.Tensor:
        reg = self.seat_effect.new_tensor(0.0)
        if self.use_cards:
            reg = reg + l1 * self.beta.abs().sum() + l2 * (self.beta ** 2).sum()
        if self.use_pilots:
            reg = reg + pilot_l2 * (self.pilot_effect ** 2).sum()
        if self.use_commanders:
            reg = reg + commander_l2 * (self.commander_effect ** 2).sum()
        if seat_l2:
            reg = reg + seat_l2 * (self.seat_effect ** 2).sum()
        return reg
