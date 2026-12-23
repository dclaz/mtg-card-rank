#!/usr/bin/env python3
"""Method 1: Regularized Plackett-Luce / Rao-Kupper-Davidson pod model.

Implements METHODOLOGIES.md section 1:
  eta_{m,i} = gamma_seat(i) + u_pilot + alpha_commander + x_i^T beta
  P(win i) = exp(eta_i) / (tau + sum_j exp(eta_j)), tau = theta * sum_j exp(eta_j)
  P(draw) = theta / (1 + theta)

Regularization: Elastic Net on card beta (l1 ||beta||_1 + l2 ||beta||_2^2),
L2 (hierarchical Gaussian priors) on pilot random effects and commander effects.
Evaluation: out-of-time pod log-loss (train < 2026-09-01, val >= 2026-09-01).
Ranking: Empirical-Bayes style lower confidence bound beta - z * se with a
diagonal expected-Fisher Laplace standard error; also exports point-estimate ranks.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]
METHOD_DIR = Path(__file__).resolve().parent
for _p in (ROOT, METHOD_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.mtg_rank.eval import (  # noqa: E402
    diagonal_card_fisher,
    evaluate_pod_predictions,
    exponential_time_weights,
    seat_only_baseline,
    uniform_baseline,
)
from src.mtg_rank.pl import outcome_nll, predict_probs_from_eta  # noqa: E402
from src.mtg_rank.stage0 import load_prepared_common  # noqa: E402
from model import PodPlackettLuceModel  # noqa: E402

log = logging.getLogger("method1")


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _make_weights(
    start_ts: np.ndarray,
    indices: np.ndarray,
    reference_ts: float,
    half_life_days: float | None,
) -> np.ndarray | None:
    if half_life_days is None:
        return None
    w = exponential_time_weights(start_ts[indices], reference_ts, half_life_days)
    return w.astype(np.float32)


def _predict_eta_batched(
    model: PodPlackettLuceModel,
    idx: torch.Tensor,
    seat_deck: torch.Tensor,
    seat_pilot: torch.Tensor,
    seat_cmd: torch.Tensor,
    deck_matrix: torch.Tensor,
    batch_size: int = 8192,
) -> torch.Tensor:
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, int(idx.numel()), batch_size):
            ii = idx[start:start + batch_size]
            eta = model(seat_deck[ii], seat_pilot[ii], seat_cmd[ii], deck_matrix)
            out.append(eta)
    return torch.cat(out, dim=0) if out else torch.zeros((0, 4))


def _predict_probs(
    model: PodPlackettLuceModel,
    idx: torch.Tensor,
    seat_deck: torch.Tensor,
    seat_pilot: torch.Tensor,
    seat_cmd: torch.Tensor,
    deck_matrix: torch.Tensor,
) -> tuple[np.ndarray, float, np.ndarray]:
    eta = _predict_eta_batched(model, idx, seat_deck, seat_pilot, seat_cmd, deck_matrix)
    with torch.no_grad():
        win_cond, p_draw = predict_probs_from_eta(eta, model.tie_logit)
    return win_cond.cpu().numpy(), float(p_draw.item()), eta.cpu().numpy()


def _fit(
    *,
    model: PodPlackettLuceModel,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor | None,
    outcome_t: torch.Tensor,
    seat_deck: torch.Tensor,
    seat_pilot: torch.Tensor,
    seat_cmd: torch.Tensor,
    deck_matrix: torch.Tensor,
    weights_full: torch.Tensor | None,
    args: argparse.Namespace,
    seed: int,
) -> tuple[PodPlackettLuceModel, list[dict[str, Any]], int, float]:
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    history: list[dict[str, Any]] = []
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0
    outcome_np = outcome_t.cpu().numpy()

    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(int(train_idx.numel()), generator=gen)
        loss_sum = 0.0
        nll_sum = 0.0
        n_batches = 0
        for start in range(0, int(train_idx.numel()), args.batch_size):
            batch_pos = perm[start:start + args.batch_size]
            idx = train_idx[batch_pos]
            eta = model(seat_deck[idx], seat_pilot[idx], seat_cmd[idx], deck_matrix)
            w = weights_full[idx] if weights_full is not None else None
            nll = outcome_nll(eta, outcome_t[idx], model.tie_logit, weights=w)
            reg = model.regularization(
                l1=args.l1, l2=args.l2, pilot_l2=args.pilot_l2,
                commander_l2=args.commander_l2, seat_l2=args.seat_l2,
            )
            loss = nll + reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach())
            nll_sum += float(nll.detach())
            n_batches += 1

        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": loss_sum / max(1, n_batches),
            "train_nll": nll_sum / max(1, n_batches),
        }
        improved = True
        if val_idx is not None and int(val_idx.numel()) > 0:
            win_cond, p_draw, _ = _predict_probs(
                model, val_idx, seat_deck, seat_pilot, seat_cmd, deck_matrix
            )
            val_metrics = evaluate_pod_predictions(
                win_cond, p_draw, outcome_np[val_idx.cpu().numpy()]
            )
            row["val_log_loss"] = val_metrics["log_loss"]
            row["val_top1_accuracy"] = val_metrics["winner_top1_accuracy"]
            row["val_draw_rate"] = val_metrics["pred_draw_rate"]
            improved = row["val_log_loss"] < best_val - 1e-6
            if improved:
                best_val = row["val_log_loss"]
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                bad_epochs = 0
            else:
                bad_epochs += 1
        else:
            # Refit mode: no validation; just track latest state.
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        history.append(row)
        if epoch == 1 or epoch % 10 == 0 or (val_idx is not None and improved and epoch <= 20):
            msg = f"epoch {epoch:3d} train_nll={row['train_nll']:.4f}"
            if "val_log_loss" in row:
                msg += f" val_ll={row['val_log_loss']:.5f} top1={row['val_top1_accuracy']:.4f}"
            log.info(msg)
        if val_idx is not None and bad_epochs >= args.patience:
            log.info("Early stopping at epoch %d (best epoch %d, val_ll %.5f)", epoch, best_epoch, best_val)
            break

    model.load_state_dict(best_state)
    return model, history, best_epoch, best_val


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", default="data/prepared/common")
    parser.add_argument("--out-dir", default="methods/method-1/outputs")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--l1", type=float, default=1e-3)
    parser.add_argument("--l2", type=float, default=1e-3)
    parser.add_argument("--pilot-l2", type=float, default=1e-3)
    parser.add_argument("--commander-l2", type=float, default=1e-3)
    parser.add_argument("--seat-l2", type=float, default=1e-5)
    parser.add_argument("--half-life-days", type=float, default=None)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lcb-z", type=float, default=1.645)
    parser.add_argument("--no-cards", action="store_true")
    parser.add_argument("--no-pilots", action="store_true")
    parser.add_argument("--no-commanders", action="store_true")
    parser.add_argument("--refit-all", action="store_true",
                        help="After temporal evaluation, refit final model on all pods for rankings")
    parser.add_argument("--refit-epochs", type=int, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    t0 = time.time()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_prepared_common(args.prepared_dir)
    meta = data["meta"]
    pods = data["pods"]
    cards = data["cards"].sort("card_idx")
    commanders = data["commanders"].sort("commander_idx")
    pilots = data["pilots"].sort("pilot_idx")
    padded_np = np.asarray(data["deck_card_padded"], dtype=np.int32)
    n_cards = int(meta["n_cards"])
    n_pilots = int(meta["n_pilots"])
    n_commanders = int(meta["n_commanders"])

    split = pods["split"].to_numpy()
    train_mask = split == "train"
    val_mask = split == "val"
    outcome_np = pods["outcome_code"].cast(pl.Int64).to_numpy().astype(np.int64)
    start_ts_np = pods["start_ts"].cast(pl.Int64).to_numpy().astype(np.int64)

    seat_deck_np = np.stack(
        [pods[f"seat{s}_deck_idx"].to_numpy().astype(np.int64) for s in (1, 2, 3, 4)], axis=1
    )
    seat_pilot_np = np.stack(
        [pods[f"seat{s}_pilot_idx"].to_numpy().astype(np.int64) for s in (1, 2, 3, 4)], axis=1
    )
    seat_cmd_np = np.stack(
        [pods[f"seat{s}_commander_idx"].to_numpy().astype(np.int64) for s in (1, 2, 3, 4)], axis=1
    )

    deck_matrix = torch.from_numpy(padded_np).long()
    seat_deck = torch.from_numpy(seat_deck_np)
    seat_pilot = torch.from_numpy(seat_pilot_np)
    seat_cmd = torch.from_numpy(seat_cmd_np)
    outcome_t = torch.from_numpy(outcome_np)
    train_idx_np = np.where(train_mask)[0]
    val_idx_np = np.where(val_mask)[0]
    train_idx = torch.from_numpy(train_idx_np)
    val_idx = torch.from_numpy(val_idx_np)

    if len(train_idx_np) == 0 or len(val_idx_np) == 0:
        raise RuntimeError("Prepared split is missing train or val pods")

    # Temporal time-weight reference: start of the validation period (or last pod + 1 day).
    if args.half_life_days is not None:
        ref_ts = float(np.max(start_ts_np[train_mask])) + 86400.0
    else:
        ref_ts = 0.0
    weights_train_np = _make_weights(start_ts_np, train_idx_np, ref_ts, args.half_life_days)
    weights_train_t = torch.from_numpy(weights_train_np) if weights_train_np is not None else None
    weights_full_train_t = None
    if weights_train_t is not None:
        weights_full_train_t = torch.ones(outcome_t.shape[0], dtype=torch.float32)
        weights_full_train_t[train_idx] = weights_train_t

    # ---- Baselines on the temporal validation split ----
    train_oc = outcome_np[train_idx_np]
    val_oc = outcome_np[val_idx_np]
    uni_probs, uni_pdraw = uniform_baseline(train_oc)
    uni_metrics = evaluate_pod_predictions(
        np.tile(uni_probs, (len(val_idx_np), 1)), uni_pdraw, val_oc
    )
    seat_probs, seat_pdraw = seat_only_baseline(train_oc)
    seat_metrics = evaluate_pod_predictions(
        np.tile(seat_probs, (len(val_idx_np), 1)), seat_pdraw, val_oc
    )
    log.info("Baselines: uniform val_ll=%.5f seat_only val_ll=%.5f",
             uni_metrics["log_loss"], seat_metrics["log_loss"])
    log.info("Seat-only probs: %s", np.round(seat_probs, 4).tolist())

    # ---- Fit temporal-split model (used for out-of-time evaluation) ----
    tie_logit_init = _logit(float(np.mean(train_oc == 0)))
    model = PodPlackettLuceModel(
        n_cards=n_cards,
        n_pilots=n_pilots,
        n_commanders=n_commanders,
        tie_logit_init=tie_logit_init,
        use_cards=not args.no_cards,
        use_pilots=not args.no_pilots,
        use_commanders=not args.no_commanders,
    )
    log.info("Training Method 1 on %d train pods, validating on %d val pods", len(train_idx_np), len(val_idx_np))
    model, history, best_epoch, best_val = _fit(
        model=model,
        train_idx=train_idx,
        val_idx=val_idx,
        outcome_t=outcome_t,
        seat_deck=seat_deck,
        seat_pilot=seat_pilot,
        seat_cmd=seat_cmd,
        deck_matrix=deck_matrix,
        weights_full=weights_full_train_t,
        args=args,
        seed=args.seed,
    )
    val_win, val_pdraw, _ = _predict_probs(
        model, val_idx, seat_deck, seat_pilot, seat_cmd, deck_matrix
    )
    val_metrics = evaluate_pod_predictions(val_win, val_pdraw, val_oc)
    split_state = copy.deepcopy(model.state_dict())
    split_tie_logit = float(model.tie_logit.detach())
    split_seat_effects = [0.0] + model.seat_effect.detach().cpu().numpy().astype(float).tolist()
    val_metrics_weighted = None
    if args.half_life_days is not None:
        val_w = exponential_time_weights(start_ts_np[val_idx_np], ref_ts, args.half_life_days)
        is_draw = val_oc == 0
        win_seat = np.clip(val_oc - 1, 0, 3)
        nll_vec = np.where(
            is_draw,
            -np.log(np.clip(val_pdraw, 1e-12, 1.0)),
            -np.log(np.clip(1.0 - val_pdraw, 1e-12, 1.0))
            - np.log(np.clip(val_win[np.arange(len(val_oc))[~is_draw], win_seat[~is_draw]], 1e-12, 1.0)),
        )
        val_metrics_weighted = float(np.mean(nll_vec * val_w))
    log.info("Split model best val log-loss: %.5f at epoch %d (train=%d, val=%d)",
             val_metrics["log_loss"], best_epoch, len(train_idx_np), len(val_idx_np))

    # ---- Optional refit on all pods for final card rankings ----
    if args.refit_all:
        log.info("Refitting final model on all %d pods for rankings", outcome_t.numel())
        all_idx_np = np.arange(outcome_np.shape[0])
        all_idx = torch.from_numpy(all_idx_np)
        all_weights_np = _make_weights(start_ts_np, all_idx_np, ref_ts, args.half_life_days)
        all_weights_t = torch.from_numpy(all_weights_np) if all_weights_np is not None else None
        tie_all = _logit(float(np.mean(outcome_np == 0)))
        final_model = PodPlackettLuceModel(
            n_cards=n_cards,
            n_pilots=n_pilots,
            n_commanders=n_commanders,
            tie_logit_init=tie_all,
            use_cards=not args.no_cards,
            use_pilots=not args.no_pilots,
            use_commanders=not args.no_commanders,
        )
        refit_epochs = int(args.refit_epochs) if args.refit_epochs is not None else max(1, best_epoch)
        refit_args = argparse.Namespace(**vars(args))
        refit_args.epochs = refit_epochs
        final_model, refit_history, _, _ = _fit(
            model=final_model,
            train_idx=all_idx,
            val_idx=None,
            outcome_t=outcome_t,
            seat_deck=seat_deck,
            seat_pilot=seat_pilot,
            seat_cmd=seat_cmd,
            deck_matrix=deck_matrix,
            weights_full=all_weights_t,
            args=refit_args,
            seed=args.seed + 1,
        )
        fit_idx_np = all_idx_np
        fit_weights_np = all_weights_np
        history = history + [{"phase": "refit_all", **h} for h in refit_history]
        final_trained_on = "all"
    else:
        final_model = model
        fit_idx_np = train_idx_np
        fit_weights_np = weights_train_np
        final_trained_on = "train"

    # ---- Final model diagnostics and rankings ----
    final_tie_logit = float(final_model.tie_logit.detach())
    final_theta = math.exp(final_tie_logit)
    final_seat_effects = [0.0] + final_model.seat_effect.detach().cpu().numpy().astype(float).tolist()
    fit_idx_t = torch.from_numpy(fit_idx_np)
    fit_win_arr, fit_pdraw, _ = _predict_probs(
        final_model, fit_idx_t, seat_deck, seat_pilot, seat_cmd, deck_matrix
    )
    fit_metrics = evaluate_pod_predictions(fit_win_arr, fit_pdraw, outcome_np[fit_idx_np])

    # Save metrics/history skeleton before potentially long Fisher computation.
    config = {k: v for k, v in vars(args).items()}
    config["refit_epochs_used"] = int(args.refit_epochs) if args.refit_epochs is not None else (
        max(1, best_epoch) if args.refit_all else None
    )
    metrics: dict[str, Any] = {
        "method": "method-1-regularized-plackett-luce-elastic-net",
        "stage0": {
            "val_start_date": meta["val_start_date"],
            "n_pods": meta["n_pods"],
            "split_counts": meta["split_counts"],
            "outcome_counts": meta["outcome_counts"],
            "n_cards": meta["n_cards"],
            "n_decks": meta["n_decks"],
            "n_pilots": meta["n_pilots"],
            "n_commanders": meta["n_commanders"],
        },
        "config": config,
        "baselines_val": {
            "uniform": uni_metrics,
            "seat_only": seat_metrics,
        },
        "split_model": {
            "trained_on": "train",
            "n_train_pods": int(len(train_idx_np)),
            "n_val_pods": int(len(val_idx_np)),
            "best_epoch": int(best_epoch),
            "epochs_run": int(len([h for h in history if "val_log_loss" in h])),
            "best_val_log_loss": float(best_val),
            "val_metrics": val_metrics,
            "val_metrics_weighted": val_metrics_weighted,
            "tie_logit": split_tie_logit,
            "theta": float(math.exp(split_tie_logit)),
            "pred_draw_rate_val": float(val_pdraw),
            "seat_effects": {f"seat{i+1}": split_seat_effects[i] for i in range(4)},
        },
        "final_model": {
            "trained_on": final_trained_on,
            "n_pods_used": int(len(fit_idx_np)),
            "tie_logit": final_tie_logit,
            "theta": final_theta,
            "seat_effects": {f"seat{i+1}": final_seat_effects[i] for i in range(4)},
            "fit_metrics": fit_metrics,
        },
        "ranking": {},
        "runtime_seconds": None,
    }

    # Commanders export (point effects).
    if not args.no_commanders:
        alpha = final_model.commander_effect.detach().cpu().numpy().astype(float)
        cmd_rows = []
        for r in commanders.iter_rows(named=True):
            ci = int(r["commander_idx"])
            cmd_rows.append({
                "commander_idx": ci,
                "commander_pair_id": r["commander_pair_id"],
                "commander_names": r["commander_names"],
                "color_identity_mask": int(r["color_identity_mask"] or 0),
                "n_decks": int(r["n_decks"]),
                "n_seats": int(r["n_seats"]),
                "alpha": float(alpha[ci]),
            })
        cmd_rows.sort(key=lambda x: -x["alpha"])
        for rank, row in enumerate(cmd_rows, start=1):
            row["rank_alpha"] = rank
        _write_csv(
            out_dir / "commander_effects.csv",
            cmd_rows,
            ["rank_alpha", "commander_idx", "commander_pair_id", "commander_names",
             "color_identity_mask", "n_decks", "n_seats", "alpha"],
        )
        metrics["commander_effects_top_20"] = cmd_rows[:20]

    # Pilot export (point effects; all pilots).
    if not args.no_pilots:
        u = final_model.pilot_effect.detach().cpu().numpy().astype(float)
        pilot_rows = []
        for r in pilots.iter_rows(named=True):
            pi = int(r["pilot_idx"])
            pilot_rows.append({
                "pilot_idx": pi,
                "pilot_id": r["pilot_id"],
                "n_seats": int(r["n_seats"]),
                "n_wins": int(r["n_wins"]),
                "n_draws": int(r["n_draws"]),
                "n_tournaments": int(r["n_tournaments"]),
                "u_pilot": float(u[pi]),
            })
        pilot_rows.sort(key=lambda x: -x["u_pilot"])
        _write_csv(
            out_dir / "pilot_effects.csv",
            pilot_rows,
            ["pilot_idx", "pilot_id", "n_seats", "n_wins", "n_draws", "n_tournaments", "u_pilot"],
        )
        metrics["pilot_effects_count"] = len(pilot_rows)

    # Card rankings with diagonal-Fisher LCB.
    if not args.no_cards:
        beta = final_model.beta.detach().cpu().numpy().astype(float)
        # Fisher over win pods in the same fit set used for the final model.
        fit_outcome = outcome_np[fit_idx_np]
        win_local = np.where(fit_outcome > 0)[0]
        win_global = fit_idx_np[win_local]
        if win_local.size:
            win_probs_all, _, _ = _predict_probs(
                final_model, torch.from_numpy(win_global), seat_deck, seat_pilot, seat_cmd, deck_matrix
            )
            win_weights = fit_weights_np[win_local] if fit_weights_np is not None else None
            n_fit = float(len(fit_idx_np))
            info_sum = diagonal_card_fisher(
                win_probs=win_probs_all,
                win_deck_ids=seat_deck_np[win_global],
                padded_deck_cards=padded_np,
                n_cards=n_cards,
                weights=win_weights,
                chunk_size=1000,
            )
            # Objective is mean NLL over n_fit pods + l2 ||beta||_2^2.
            # Multiply by n_fit to put in sum-likelihood units: precision =
            # info_sum + 2*n_fit*l2, so se = 1/sqrt(precision).
            precision = info_sum + 2.0 * n_fit * float(args.l2) + 1e-9
            se = 1.0 / np.sqrt(np.maximum(precision, 1e-12))
            lcb = beta - float(args.lcb_z) * se
        else:
            se = np.full(n_cards, np.inf)
            lcb = np.full(n_cards, -np.inf)

        cards_sorted = cards.sort("card_idx")
        rows = []
        for r in cards_sorted.iter_rows(named=True):
            ci = int(r["card_idx"])
            rows.append({
                "card_idx": ci,
                "oracle_id": r["oracle_id"],
                "card_name": r["card_name"],
                "color_identity_mask": int(r["card_color_mask"] or 0),
                "n_decks": int(r["n_decks"]),
                "prevalence": float(r["prevalence"]),
                "beta": float(beta[ci]),
                "se": float(se[ci]),
                "lcb": float(lcb[ci]),
            })
        rows.sort(key=lambda x: (-x["lcb"], -x["beta"], x["oracle_id"]))
        for rank, row in enumerate(rows, start=1):
            row["rank_lcb"] = rank
        beta_order = sorted(range(len(rows)), key=lambda i: (-rows[i]["beta"], rows[i]["oracle_id"]))
        for rank, idx in enumerate(beta_order, start=1):
            rows[idx]["rank_beta"] = rank
        fieldnames = [
            "rank_lcb", "rank_beta", "card_idx", "oracle_id", "card_name",
            "color_identity_mask", "n_decks", "prevalence", "beta", "se", "lcb",
        ]
        _write_csv(out_dir / "rankings_all_cards.csv", rows, fieldnames)
        _write_csv(out_dir / "top_100_lcb.csv", rows[:100], fieldnames)
        beta_rows = sorted(rows, key=lambda x: x["rank_beta"])
        _write_csv(out_dir / "top_100_beta.csv", beta_rows[:100], fieldnames)
        metrics["ranking"] = {
            "n_cards": len(rows),
            "lcb_z": float(args.lcb_z),
            "fisher_n_fit_pods": int(len(fit_idx_np)),
            "fisher_approx": "diagonal expected Fisher of win-pod softmax (sum-likelihood units) + 2*n_fit*l2; se=1/sqrt(precision); lcb=beta-z*se",
            "top_20_lcb": rows[:20],
            "top_20_beta": beta_rows[:20],
        }

    # Save training history and metrics.
    history_fields = ["epoch", "train_loss", "train_nll", "val_log_loss", "val_top1_accuracy", "val_draw_rate"]
    # Include phase column if present.
    _write_csv(
        out_dir / "training_history.csv",
        history,
        ["phase"] + history_fields,
    )
    metrics["runtime_seconds"] = float(time.time() - t0)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    torch.save(
        {
            "split_model_state": split_state,
            "final_model_state": final_model.state_dict(),
            "config": config,
            "meta": meta,
        },
        out_dir / "model.pt",
    )
    log.info("Done in %.1fs. Outputs written to %s", time.time() - t0, out_dir)
    print(json.dumps({
        "val_log_loss": metrics["split_model"]["val_metrics"]["log_loss"],
        "uniform_val_log_loss": uni_metrics["log_loss"],
        "seat_only_val_log_loss": seat_metrics["log_loss"],
        "best_epoch": best_epoch,
        "theta": final_theta,
        "top_5_lcb": [
            {"card": r["card_name"], "beta": r["beta"], "lcb": r["lcb"]}
            for r in metrics.get("ranking", {}).get("top_20_lcb", [])[:5]
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
