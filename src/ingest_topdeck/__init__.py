"""TopDeck.gg v2 -> normalized EDH pod/decklist ingestion pipeline."""

from __future__ import annotations

import os
import time
from datetime import date, datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SCRYFALL_DIR = RAW_DIR / "scryfall"
TOPDECK_DIR = RAW_DIR / "topdeck"
TOURNAMENTS_DIR = TOPDECK_DIR / "tournaments"
PROCESSED_DIR = DATA_DIR / "processed"

SCRYFALL_ORACLE_PATH = SCRYFALL_DIR / "oracle_cards.json"
MANIFEST_PATH = TOPDECK_DIR / "manifest.parquet"
WINDOWS_PATH = TOPDECK_DIR / "discovery_windows.parquet"
BUILD_SUMMARY_PATH = PROCESSED_DIR / "build_summary.json"

# Scrollrack structured deckObj snapshot era begins 2025-06-15T00:00:00Z.
SCROLLRACK_ERA_START_TS = 1749945600
SCROLLRACK_ERA_START_DATE = date(2025, 6, 15)
# Pre-Scrollrack TopDeck EDH history starts in 2022 (earliest observed events 2022-08).
MIN_START_TS = int(datetime(2022, 1, 1, tzinfo=timezone.utc).timestamp())
MIN_START_DATE = date(2022, 1, 1)

TOPDECK_BASE_URL = "https://topdeck.gg/api"
SCRYFALL_BULK_URL = "https://api.scryfall.com/bulk-data/oracle-cards"
USER_AGENT = "edh-card-ranking-research/1.0"


def load_api_key() -> str:
    """Load TOPDECKGG_API_KEY from .env (never print/log it)."""
    load_dotenv(REPO_ROOT / ".env")
    key = os.environ.get("TOPDECKGG_API_KEY", "").strip()
    if not key:
        raise RuntimeError("TOPDECKGG_API_KEY is missing from environment/.env")
    return key


def ensure_dirs() -> None:
    for p in (SCRYFALL_DIR, TOPDECK_DIR, TOURNAMENTS_DIR, PROCESSED_DIR):
        p.mkdir(parents=True, exist_ok=True)


def utc_now_ts() -> int:
    return int(time.time())


def date_to_utc_ts(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())
