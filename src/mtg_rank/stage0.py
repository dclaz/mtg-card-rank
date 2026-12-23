"""Stage 0: build the shared model-ready pod/deck/card dataset.

Reads the normalized Parquet tables in ``data/processed`` and writes a
method-agnostic, deterministic set of artifacts to ``data/prepared/common``:

- ``pods_model.parquet``      wide pod table (4 seat indices + outcome + split)
- ``seats_model.parquet``     long seat table (pilot/deck/commander indices)
- ``decks.parquet``           deck metadata indexed by deck_idx
- ``cards.parquet``           card vocabulary indexed by card_idx
- ``pilots.parquet``          pilot vocabulary indexed by pilot_idx
- ``commanders.parquet``      commander-pair vocabulary indexed by commander_idx
- ``deck_card_padded.npy``    int32 [n_decks, max_len] mainboard card indices,
                              padded with sentinel = n_cards
- ``deck_card_csr.npz``       CSR arrays for the same binary deck-card matrix
- ``meta.json``               counts, split definition, vocab dimensions

Included pods: ``is_valid_4p_pod & all_4_decks_valid & outcome_type in
{win, draw}``. Post-Scrollrack pods have native structured ``deckObj`` lists;
pre-Scrollrack pods are included only when all four seats' Moxfield/Archidekt
decklists were retrieved and validated (``deck_source = external_url``). Pods
where any seat lacks a retrievable/valid decklist are excluded from card-level
modeling but remain in ``data/processed`` for outcome/pilot analyses.

Split: temporal by tournament ``start_date``; default validation starts
2026-09-01 (all pods before that date are ``train``).
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..ingest_topdeck import PROCESSED_DIR

DEFAULT_OUT_DIR = Path("data/prepared/common")
DEFAULT_VAL_START_DATE = date(2026, 9, 1)
SCHEMA_VERSION = 1


def _write_parquet_atomic(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.write_parquet(tmp, compression="zstd")
    os.replace(tmp, path)


def load_prepared_common(out_dir: str | Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    """Load the shared Stage 0 artifacts for a modeling method."""
    out = Path(out_dir)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    padded = np.load(out / "deck_card_padded.npy", mmap_mode="r")
    return {
        "meta": meta,
        "pods": pl.read_parquet(out / "pods_model.parquet"),
        "seats": pl.read_parquet(out / "seats_model.parquet"),
        "decks": pl.read_parquet(out / "decks.parquet"),
        "cards": pl.read_parquet(out / "cards.parquet"),
        "pilots": pl.read_parquet(out / "pilots.parquet"),
        "commanders": pl.read_parquet(out / "commanders.parquet"),
        "deck_card_padded": padded,
    }


def build_common_dataset(
    processed_dir: str | Path = PROCESSED_DIR,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    val_start_date: str | date = DEFAULT_VAL_START_DATE,
) -> dict[str, Any]:
    pdir = Path(processed_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if isinstance(val_start_date, str):
        val_start_date = date.fromisoformat(val_start_date)

    pods = pl.read_parquet(pdir / "pods.parquet")
    pod_seats = pl.read_parquet(pdir / "pod_seats.parquet")
    tournaments = pl.read_parquet(pdir / "tournaments.parquet")
    entries = pl.read_parquet(pdir / "entries.parquet")
    deck_cards = pl.read_parquet(pdir / "deck_cards.parquet")

    # ---- Model pod filter: valid 4p pods, all 4 decks valid, decisive/draw outcome ----
    model_pods = pods.filter(
        pl.col("is_valid_4p_pod")
        & pl.col("all_4_decks_valid")
        & pl.col("outcome_type").is_in(["win", "draw"])
    )
    model_pods = model_pods.join(
        tournaments.select(["tid", "start_date"]), on="tid", how="left"
    )
    model_pods = model_pods.with_columns(
        pl.when(pl.col("start_date") < val_start_date)
        .then(pl.lit("train"))
        .otherwise(pl.lit("val"))
        .alias("split")
    )
    model_pods = model_pods.with_columns(
        pl.when(pl.col("outcome_type") == "win")
        .then(pl.col("winning_seat").cast(pl.Int8))
        .otherwise(pl.lit(0).cast(pl.Int8))
        .alias("outcome_code")  # 1..4 = winning seat, 0 = draw
    )
    # Defensive sanity checks on outcomes.
    bad_wins = model_pods.filter(
        (pl.col("outcome_type") == "win")
        & (~pl.col("winning_seat").is_in([1, 2, 3, 4]))
    ).height
    if bad_wins:
        raise ValueError(f"{bad_wins} winning pods have invalid winning_seat")
    bad_draws = model_pods.filter(
        (pl.col("outcome_type") == "draw") & pl.col("winning_seat").is_not_null()
    ).height
    if bad_draws:
        raise ValueError(f"{bad_draws} draw pods have non-null winning_seat")

    seats = pod_seats.join(
        model_pods.select(["pod_id", "tid", "start_ts", "split"]), on="pod_id", how="inner"
    )
    # Every included pod must have exactly 4 seats with non-null deck/commander.
    seat_counts = seats.group_by("pod_id").agg(pl.len().alias("n"))
    if seat_counts["n"].min() != 4 or seat_counts["n"].max() != 4:
        raise ValueError("Expected exactly 4 seats per included pod")
    if seats["deck_hash"].null_count() or seats["commander_pair_id"].null_count():
        raise ValueError("Included pod seats must all have deck_hash and commander_pair_id")

    # ---- Deck vocabulary (sorted by deck_hash -> deck_idx) ----
    decks_base = (
        seats.select(["deck_hash"])
        .unique()
        .sort("deck_hash")
        .with_row_index("deck_idx")
        .with_columns(pl.col("deck_idx").cast(pl.Int32))
    )
    deck_seat_meta = seats.group_by("deck_hash").agg(
        pl.col("commander_pair_id").first(),
        pl.col("color_identity_mask").first(),
        pl.len().alias("n_model_seats"),
    )
    deck_entry_meta = (
        entries.filter(pl.col("deck_hash").is_not_null())
        .sort(["deck_hash", "tid", "pilot_id"])
        .group_by("deck_hash")
        .agg(
            pl.col("commander_names").first(),
            pl.col("commander_pair_id").first(),
            pl.col("color_identity_mask").first(),
            pl.len().alias("n_entries_all"),
        )
    )
    decks_tmp = (
        decks_base.join(deck_seat_meta, on="deck_hash", how="left")
        .join(
            deck_entry_meta.select(
                ["deck_hash", "commander_names", "n_entries_all"]
            ),
            on="deck_hash",
            how="left",
        )
    )

    # ---- Commander-pair vocabulary ----
    commanders_df = (
        decks_tmp.group_by("commander_pair_id")
        .agg(
            pl.col("commander_names").first(),
            pl.col("color_identity_mask").first(),
            pl.len().alias("n_decks"),
            pl.col("n_model_seats").sum().alias("n_seats"),
        )
        .sort("commander_pair_id")
        .with_row_index("commander_idx")
        .with_columns(pl.col("commander_idx").cast(pl.Int32))
    )
    decks_df = (
        decks_tmp.join(
            commanders_df.select(["commander_pair_id", "commander_idx"]),
            on="commander_pair_id",
            how="left",
        )
        .select(
            [
                "deck_idx",
                "deck_hash",
                "commander_idx",
                "commander_pair_id",
                "commander_names",
                "color_identity_mask",
                "n_model_seats",
                "n_entries_all",
            ]
        )
        .sort("deck_idx")
    )

    # ---- Pilot vocabulary ----
    pilots_df = (
        seats.group_by("pilot_id")
        .agg(
            pl.len().alias("n_seats"),
            pl.col("did_win").sum().alias("n_wins"),
            pl.col("is_draw").sum().alias("n_draws"),
            pl.col("tid").n_unique().alias("n_tournaments"),
        )
        .sort("pilot_id")
        .with_row_index("pilot_idx")
        .with_columns(pl.col("pilot_idx").cast(pl.Int32))
    )

    # ---- Card vocabulary + binary deck-card matrix (mainboard only) ----
    deck_map = decks_df.select(["deck_hash", "deck_idx"])
    main_cards = (
        deck_cards.filter(pl.col("section") == "mainboard")
        .join(deck_map, on="deck_hash", how="inner")
        .select(["deck_idx", "oracle_id", "card_name", "card_color_mask", "qty"])
    )
    # One row per (deck, oracle_id) is guaranteed by ingestion; assert defensively.
    if main_cards.select(["deck_idx", "oracle_id"]).n_unique() != main_cards.height:
        main_cards = main_cards.group_by(["deck_idx", "oracle_id"]).agg(
            pl.col("card_name").first(),
            pl.col("card_color_mask").first(),
            pl.col("qty").sum(),
        )
    cards_df = (
        main_cards.group_by("oracle_id")
        .agg(
            pl.col("card_name").first(),
            pl.col("card_color_mask").first(),
            pl.len().alias("n_decks"),
            pl.col("qty").sum().alias("total_qty"),
        )
        .sort("oracle_id")
        .with_row_index("card_idx")
        .with_columns(
            pl.col("card_idx").cast(pl.Int32),
            (pl.col("n_decks") / pl.lit(len(decks_base))).alias("prevalence"),
        )
    )
    main_cards_idx = (
        main_cards.join(cards_df.select(["oracle_id", "card_idx"]), on="oracle_id", how="left")
        .select(["deck_idx", "card_idx"])
        .sort(["deck_idx", "card_idx"])
    )

    n_decks = decks_df.height
    n_cards = cards_df.height
    deck_idx_arr = main_cards_idx["deck_idx"].to_numpy().astype(np.int64)
    card_idx_arr = main_cards_idx["card_idx"].to_numpy().astype(np.int32)
    counts = np.bincount(deck_idx_arr, minlength=n_decks).astype(np.int64)
    indptr = np.zeros(n_decks + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    max_len = int(counts.max()) if n_decks else 0
    sentinel = int(n_cards)
    padded = np.full((n_decks, max_len), sentinel, dtype=np.int32)
    pos = 0
    for di in range(n_decks):
        c = int(counts[di])
        if c:
            padded[di, :c] = card_idx_arr[pos:pos + c]
        pos += c

    # ---- Build indexed seats and wide pod table ----
    seats_idx = (
        seats.join(decks_df.select(["deck_hash", "deck_idx"]), on="deck_hash", how="left")
        .join(pilots_df.select(["pilot_id", "pilot_idx"]), on="pilot_id", how="left")
        .join(
            commanders_df.select(["commander_pair_id", "commander_idx"]),
            on="commander_pair_id",
            how="left",
        )
        .select(
            [
                "pod_id",
                "tid",
                "start_ts",
                "split",
                "seat",
                "pilot_idx",
                "pilot_id",
                "deck_idx",
                "deck_hash",
                "commander_idx",
                "commander_pair_id",
                "color_identity_mask",
                "did_win",
                "is_draw",
            ]
        )
        .sort(["pod_id", "seat"])
    )

    pod_base_cols = [
        "pod_id", "tid", "start_ts", "start_date", "split", "round_label",
        "swiss_round_num", "is_top_cut", "outcome_type", "winning_seat", "outcome_code",
    ]
    wide = model_pods.select(pod_base_cols).sort(["start_ts", "tid", "pod_id"])
    for seat_no in (1, 2, 3, 4):
        ss = seats_idx.filter(pl.col("seat") == seat_no).select(
            [
                "pod_id",
                pl.col("pilot_idx").alias(f"seat{seat_no}_pilot_idx"),
                pl.col("deck_idx").alias(f"seat{seat_no}_deck_idx"),
                pl.col("commander_idx").alias(f"seat{seat_no}_commander_idx"),
                pl.col("color_identity_mask").alias(f"seat{seat_no}_color_identity_mask"),
            ]
        )
        wide = wide.join(ss, on="pod_id", how="left")
    if wide.filter(pl.any_horizontal([pl.col(c).is_null() for c in wide.columns if c.startswith("seat")])).height:
        raise ValueError("Missing seat index in wide pod table")
    for c in wide.columns:
        if c.endswith("_idx"):
            wide = wide.with_columns(pl.col(c).cast(pl.Int32))
        if c.endswith("_color_identity_mask"):
            wide = wide.with_columns(pl.col(c).cast(pl.UInt8))
    wide = wide.with_columns(
        pl.col("split").cast(pl.Utf8),
        pl.col("outcome_code").cast(pl.Int8),
    ).select(
        [c for c in wide.columns if c != "start_date"] + ["start_date"]
    )

    # ---- Write artifacts ----
    _write_parquet_atomic(wide, out / "pods_model.parquet")
    _write_parquet_atomic(seats_idx, out / "seats_model.parquet")
    _write_parquet_atomic(decks_df, out / "decks.parquet")
    _write_parquet_atomic(cards_df, out / "cards.parquet")
    _write_parquet_atomic(pilots_df, out / "pilots.parquet")
    _write_parquet_atomic(commanders_df, out / "commanders.parquet")
    np.save(out / "deck_card_padded.npy", padded)
    np.savez_compressed(
        out / "deck_card_csr.npz",
        indptr=indptr,
        indices=card_idx_arr,
        shape=np.array([n_decks, n_cards], dtype=np.int64),
    )

    split_counts = {
        str(r["split"]): int(r["len"])
        for r in wide.group_by("split").agg(pl.len()).iter_rows(named=True)
    }
    outcome_counts = {
        str(r["outcome_type"]): int(r["len"])
        for r in wide.group_by("outcome_type").agg(pl.len()).iter_rows(named=True)
    }
    meta = {
        "schema_version": SCHEMA_VERSION,
        "val_start_date": val_start_date.isoformat(),
        "n_pods": int(wide.height),
        "split_counts": split_counts,
        "outcome_counts": outcome_counts,
        "n_decks": int(n_decks),
        "n_cards": int(n_cards),
        "n_pilots": int(pilots_df.height),
        "n_commanders": int(commanders_df.height),
        "deck_card_nnz": int(card_idx_arr.size),
        "max_mainboard_unique_cards": int(max_len),
        "padded_sentinel": sentinel,
        "pods_columns": wide.columns,
        "notes": (
            "pods_model includes only is_valid_4p_pod & all_4_decks_valid & "
            "outcome_type in {win, draw}. Pre-Scrollrack pods are included only "
            "where all four external Moxfield/Archidekt decklists were retrieved "
            "and resolved to valid 100-card singleton lists (deck_source=external_url)."
        ),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", default=str(PROCESSED_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--val-start-date", default=DEFAULT_VAL_START_DATE.isoformat())
    args = parser.parse_args(argv)
    meta = build_common_dataset(args.processed_dir, args.out_dir, args.val_start_date)
    print(json.dumps(meta, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
