"""Scryfall Oracle Cards reference database and card-name resolver."""

from __future__ import annotations

import gzip
import json
import logging
import os
import re
import time
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import httpx

from . import SCRYFALL_BULK_URL, SCRYFALL_DIR, SCRYFALL_ORACLE_PATH, USER_AGENT

log = logging.getLogger(__name__)

COLOR_BITS = {"W": 1, "U": 2, "B": 4, "R": 8, "G": 16}
NON_PLAYABLE_LAYOUTS = {"art_series", "token", "double_faced_token", "emblem"}
_MAX_CACHE_AGE_SECONDS = 7 * 24 * 3600


def normalize_card_name(name: str) -> str:
    """NFC-normalize, lowercase, normalize apostrophes, collapse whitespace."""
    s = unicodedata.normalize("NFC", str(name))
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    # Normalize DFC/split separator spacing: "A//B" -> "A // B"
    s = re.sub(r"\s*//\s*", " // ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def color_identity_mask(colors: Iterable[str] | None) -> int:
    mask = 0
    for c in colors or ():
        mask |= COLOR_BITS.get(str(c).upper(), 0)
    return mask


@dataclass(frozen=True, slots=True)
class CardInfo:
    oracle_id: str
    name: str
    color_identity_mask: int
    cmc: float
    type_line: str
    released_at: date
    is_multi_copy_legal: bool


def _is_multi_copy_legal(card: dict[str, Any]) -> bool:
    type_line = card.get("type_line") or ""
    if "Basic" in type_line:
        return True
    text = card.get("oracle_text") or ""
    if "A deck can have any number of cards named" in text:
        return True
    if "A deck can have up to" in text:
        return True
    # Some cards use "You may have any number of cards named ..."
    if "any number of cards named" in text:
        return True
    return False


def _parse_released_at(value: Any) -> date:
    if not value:
        return date(1900, 1, 1)
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return date(1900, 1, 1)


def card_info_from_scryfall(card: dict[str, Any]) -> CardInfo | None:
    oid = card.get("oracle_id")
    name = card.get("name")
    if not oid or not name:
        return None
    return CardInfo(
        oracle_id=str(oid),
        name=str(name),
        color_identity_mask=color_identity_mask(card.get("color_identity")),
        cmc=float(card.get("cmc") or 0.0),
        type_line=str(card.get("type_line") or ""),
        released_at=_parse_released_at(card.get("first_released_at") or card.get("released_at")),
        is_multi_copy_legal=_is_multi_copy_legal(card),
    )


def _alias_names(canonical_name: str) -> list[str]:
    """Return normalized full-name and front-face aliases for a card."""
    aliases = [normalize_card_name(canonical_name)]
    # Scryfall multi-face names are "Front // Back" (DFC, MDFC, split, adventure, etc.)
    if "//" in canonical_name:
        parts = canonical_name.split("//")
        front = parts[0].strip()
        if front:
            aliases.append(normalize_card_name(front))
        # Also index each face individually without the separator (rare list style).
        for part in parts:
            p = part.strip()
            if p:
                aliases.append(normalize_card_name(p))
    # Deduplicate preserving order.
    seen: set[str] = set()
    out: list[str] = []
    for a in aliases:
        if a and a not in seen:
            seen.add(a)
            out.append(a)
    return out


class CardResolver:
    """Resolve raw card names (and Scryfall oracle IDs) to canonical CardInfo."""

    def __init__(self, cards: Iterable[dict[str, Any]]) -> None:
        self.by_oracle_id: dict[str, CardInfo] = {}
        self.by_full_name: dict[str, CardInfo] = {}
        self.by_alias: dict[str, CardInfo] = {}
        self.card_count = 0
        for raw in cards:
            layout = raw.get("layout")
            if layout in NON_PLAYABLE_LAYOUTS:
                continue
            info = card_info_from_scryfall(raw)
            if info is None:
                continue
            self.by_oracle_id[info.oracle_id] = info
            self.card_count += 1
            norm_full = normalize_card_name(info.name)
            # Prefer first (oracle_cards is deterministic) if duplicate full names.
            self.by_full_name.setdefault(norm_full, info)
            for alias in _alias_names(info.name):
                self.by_alias.setdefault(alias, info)

    def resolve(self, raw_name: str | None, oracle_id_hint: str | None = None) -> CardInfo | None:
        if oracle_id_hint:
            info = self.by_oracle_id.get(str(oracle_id_hint))
            if info is not None:
                return info
        if not raw_name:
            return None
        norm = normalize_card_name(raw_name)
        info = self.by_full_name.get(norm)
        if info is not None:
            return info
        return self.by_alias.get(norm)

    def __len__(self) -> int:
        return self.card_count


def _cache_is_fresh(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    age = time.time() - path.stat().st_mtime
    return age <= _MAX_CACHE_AGE_SECONDS


_KEEP_CARD_FIELDS = (
    "oracle_id", "name", "layout", "color_identity", "cmc", "type_line",
    "released_at", "first_released_at", "oracle_text",
)
_CACHE_SCHEMA_VERSION = 2
_CACHE_META_PATH = SCRYFALL_DIR / "oracle_cards.meta.json"


def _find_oracle_entry(meta: Any) -> dict[str, Any] | None:
    """Locate the oracle_cards entry in either the current single-object or legacy list shape."""
    if isinstance(meta, dict):
        if meta.get("type") == "oracle_cards":
            return meta
        entries = meta.get("data")
        if isinstance(entries, list):
            return next((e for e in entries if isinstance(e, dict) and e.get("type") == "oracle_cards"), None)
    if isinstance(meta, list):
        return next((e for e in meta if isinstance(e, dict) and e.get("type") == "oracle_cards"), None)
    return None


def _compact_card(card: dict[str, Any]) -> dict[str, Any]:
    return {k: card.get(k) for k in _KEEP_CARD_FIELDS}


def _cache_is_valid(path: Path) -> bool:
    if not _cache_is_fresh(path):
        return False
    try:
        meta = json.loads(_CACHE_META_PATH.read_text(encoding="utf-8"))
        return int(meta.get("schema_version", 0)) == _CACHE_SCHEMA_VERSION
    except Exception:
        return False


def _fetch_bulk_entry(client: httpx.Client, bulk_type: str) -> dict[str, Any]:
    resp = client.get(f"https://api.scryfall.com/bulk-data/{bulk_type}")
    resp.raise_for_status()
    entry = _find_oracle_entry(resp.json())
    if entry is None:
        # Legacy list endpoint fallback.
        resp = client.get("https://api.scryfall.com/bulk-data")
        resp.raise_for_status()
        data = resp.json()
        entries = data.get("data") if isinstance(data, dict) else data
        entry = next((e for e in (entries or []) if isinstance(e, dict) and e.get("type") == bulk_type), None)
    if entry is None:
        raise RuntimeError(f"Scryfall bulk-data response missing {bulk_type} entry")
    return entry


def _download_gz(client: httpx.Client, uri: str, tmp_path: Path) -> None:
    log.info("Downloading Scryfall bulk file from %s", uri)
    with client.stream("GET", uri) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                fh.write(chunk)


def _download_earliest_release_dates(client: httpx.Client) -> dict[str, str]:
    """Compute min(released_at) per oracle_id from Scryfall default_cards (all printings).

    Scryfall's oracle_cards file selects one printing per oracle id, whose
    released_at can be a later (even future) reprint date; legality needs the
    earliest printing date instead.
    """
    entry = _fetch_bulk_entry(client, "default_cards")
    uri = entry.get("jsonl_download_uri") or entry.get("jsonl_download_url")
    if not uri:
        log.warning("default_cards bulk entry has no JSONL URI; falling back to oracle released_at")
        return {}
    tmp_gz = SCRYFALL_DIR / "default_cards.jsonl.gz.tmp"
    _download_gz(client, uri, tmp_gz)
    earliest: dict[str, str] = {}
    n = 0
    try:
        with gzip.open(tmp_gz, "rt", encoding="utf-8") as src:
            for line in src:
                line = line.strip()
                if not line:
                    continue
                card = json.loads(line)
                oid = card.get("oracle_id")
                rel = card.get("released_at")
                if not oid or not rel:
                    continue
                n += 1
                prev = earliest.get(oid)
                if prev is None or str(rel) < prev:
                    earliest[oid] = str(rel)
    finally:
        tmp_gz.unlink(missing_ok=True)
    log.info("Computed earliest release dates for %d oracle ids from %d printings", len(earliest), n)
    return earliest


def sync_scryfall(*, force: bool = False) -> Path:
    """Download the Scryfall Oracle Cards bulk dataset if missing or older than 7 days.

    Scryfall's current API exposes Oracle Cards as gzipped JSONL via
    ``jsonl_download_uri``; we stream it and cache a compact JSON array at
    ``data/raw/scryfall/oracle_cards.json`` with the fields the pipeline needs.
    """
    SCRYFALL_DIR.mkdir(parents=True, exist_ok=True)
    if not force and _cache_is_valid(SCRYFALL_ORACLE_PATH):
        log.info("Scryfall oracle_cards.json cache is fresh (%s)", SCRYFALL_ORACLE_PATH)
        return SCRYFALL_ORACLE_PATH

    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    log.info("Fetching Scryfall bulk-data metadata")
    with httpx.Client(headers=headers, timeout=120.0, follow_redirects=True) as client:
        meta_resp = client.get(SCRYFALL_BULK_URL)
        meta_resp.raise_for_status()
        oracle_entry = _find_oracle_entry(meta_resp.json())
        if oracle_entry is None:
            meta_resp = client.get("https://api.scryfall.com/bulk-data")
            meta_resp.raise_for_status()
            oracle_entry = _find_oracle_entry(meta_resp.json())
        if oracle_entry is None:
            raise RuntimeError("Scryfall bulk-data response missing oracle_cards entry")
        earliest_release = _download_earliest_release_dates(client)
        jsonl_uri = oracle_entry.get("jsonl_download_uri") or oracle_entry.get("jsonl_download_url")
        json_uri = oracle_entry.get("download_uri") or oracle_entry.get("download_url")
        uri = jsonl_uri or json_uri
        if not uri:
            raise RuntimeError("Scryfall oracle_cards entry missing download_uri/jsonl_download_uri")

        tmp_json = SCRYFALL_ORACLE_PATH.with_suffix(".json.tmp")
        if jsonl_uri:
            tmp_gz = SCRYFALL_DIR / "oracle_cards.jsonl.gz.tmp"
            log.info("Downloading Scryfall oracle_cards JSONL from %s", uri)
            with client.stream("GET", uri) as resp:
                resp.raise_for_status()
                with open(tmp_gz, "wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        fh.write(chunk)
            count = 0
            with gzip.open(tmp_gz, "rt", encoding="utf-8") as src, open(tmp_json, "w", encoding="utf-8") as dst:
                dst.write("[")
                for line in src:
                    line = line.strip()
                    if not line:
                        continue
                    card = json.loads(line)
                    compact = _compact_card(card)
                    oid = compact.get("oracle_id")
                    if oid and oid in earliest_release:
                        compact["first_released_at"] = earliest_release[oid]
                    else:
                        compact["first_released_at"] = compact.get("released_at")
                    if count:
                        dst.write(",")
                    json.dump(compact, dst, ensure_ascii=False, separators=(",", ":"))
                    count += 1
                dst.write("]")
            tmp_gz.unlink(missing_ok=True)
            if count == 0:
                tmp_json.unlink(missing_ok=True)
                raise RuntimeError("Downloaded Scryfall JSONL contained no cards")
        else:
            log.info("Downloading Scryfall oracle_cards JSON from %s", uri)
            with client.stream("GET", uri) as resp:
                resp.raise_for_status()
                with open(tmp_json, "wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        fh.write(chunk)
            with open(tmp_json, "rb") as fh:
                data = json.load(fh)
            if not isinstance(data, list) or not data:
                tmp_json.unlink(missing_ok=True)
                raise RuntimeError("Downloaded Scryfall oracle_cards.json is not a non-empty list")
            count = len(data)
        os.replace(tmp_json, SCRYFALL_ORACLE_PATH)
        meta_tmp = _CACHE_META_PATH.with_suffix(".json.tmp")
        meta_tmp.write_text(json.dumps({
            "schema_version": _CACHE_SCHEMA_VERSION,
            "cards": count,
            "updated_at_ts": int(time.time()),
            "source": uri,
            "includes_first_released_at": bool(earliest_release),
        }, indent=2), encoding="utf-8")
        os.replace(meta_tmp, _CACHE_META_PATH)
    log.info("Scryfall oracle_cards.json updated: %s (%d cards)", SCRYFALL_ORACLE_PATH, count)
    return SCRYFALL_ORACLE_PATH


def load_resolver(*, path: Path | None = None) -> CardResolver:
    path = path or SCRYFALL_ORACLE_PATH
    if not path.exists():
        raise FileNotFoundError(f"Missing Scryfall cache {path}; run sync-scryfall first")
    with open(path, "rb") as fh:
        cards = json.load(fh)
    if not isinstance(cards, list):
        raise RuntimeError(f"Unexpected Scryfall file structure at {path}")
    resolver = CardResolver(cards)
    log.info("Loaded Scryfall resolver: %d playable cards, %d name aliases",
             len(resolver), len(resolver.by_alias))
    return resolver
