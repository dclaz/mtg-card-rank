"""Normalize cached TopDeck.gg tournament payloads into Parquet tables."""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from . import BUILD_SUMMARY_PATH, PROCESSED_DIR, TOURNAMENTS_DIR
from .scryfall import CardInfo, CardResolver, normalize_card_name

log = logging.getLogger(__name__)

COMPLETED_STATUSES = {"Completed", "Complete"}
ACTIVE_STATUSES = {"Active", "Ongoing", "Pending", "Not Started", "NotStarted"}
IGNORED_FRONT_SECTION_KEYS = {"sideboard", "stickers", "attractions", "companion"}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

TOURNAMENTS_SCHEMA = {
    "tid": pl.Utf8,
    "tournament_name": pl.Utf8,
    "start_ts": pl.Int64,
    "start_date": pl.Date,
    "player_count": pl.Int32,
    "swiss_rounds": pl.Int32,
    "top_cut": pl.Int32,
    "valid_deck_rate": pl.Float32,
}

ENTRIES_SCHEMA = {
    "tid": pl.Utf8,
    "pilot_id": pl.Utf8,
    "pilot_name": pl.Utf8,
    "standing": pl.Int32,
    "wins": pl.Int32,
    "draws": pl.Int32,
    "losses": pl.Int32,
    "byes": pl.Int32,
    "deck_source": pl.Utf8,
    "raw_decklist_url": pl.Utf8,
    "deck_hash": pl.Utf8,
    "commander_pair_id": pl.Utf8,
    "commander_names": pl.Utf8,
    "color_identity_mask": pl.UInt8,
    "total_cards": pl.Int16,
    "is_valid_100_singleton": pl.Boolean,
}

DECK_CARDS_SCHEMA = {
    "deck_hash": pl.Utf8,
    "oracle_id": pl.Utf8,
    "card_name": pl.Utf8,
    "section": pl.Utf8,
    "qty": pl.Int8,
    "card_color_mask": pl.UInt8,
}

PODS_SCHEMA = {
    "pod_id": pl.Utf8,
    "tid": pl.Utf8,
    "start_ts": pl.Int64,
    "round_label": pl.Utf8,
    "swiss_round_num": pl.Int16,
    "is_top_cut": pl.Boolean,
    "table_num": pl.Int32,
    "pod_size": pl.Int8,
    "is_valid_4p_pod": pl.Boolean,
    "outcome_type": pl.Utf8,
    "winning_seat": pl.Int8,
    "all_4_decks_valid": pl.Boolean,
}

POD_SEATS_SCHEMA = {
    "pod_id": pl.Utf8,
    "seat": pl.Int8,
    "pilot_id": pl.Utf8,
    "deck_hash": pl.Utf8,
    "commander_pair_id": pl.Utf8,
    "color_identity_mask": pl.UInt8,
    "did_win": pl.Boolean,
    "is_draw": pl.Boolean,
}

UNRESOLVED_SCHEMA = {
    "tid": pl.Utf8,
    "raw_card_name": pl.Utf8,
    "count": pl.Int32,
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def slugify(name: Any) -> str:
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode("ascii")
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s or "unknown"


def normalize_person_name(name: Any) -> str:
    s = unicodedata.normalize("NFC", str(name or ""))
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def _is_draw_token(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() == "draw"


def _as_int(value: Any, default: int | None = None) -> int | None:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return default


def _as_str_or_none(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s if s and s != "None" else None


def _extract_tournament_meta(raw: dict[str, Any], manifest_hint: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize GET (data/standings/rounds) and POST-bulk (flat TID) payload shapes."""
    hint = manifest_hint or {}
    if isinstance(raw.get("data"), dict):
        data = raw["data"]
        tid = data.get("tid") or raw.get("TID") or hint.get("tid")
        name = data.get("name") or raw.get("tournamentName") or hint.get("tournament_name")
        start_ts = data.get("startDate")
        swiss_rounds = data.get("swissNum")
        top_cut = data.get("topCut")
    else:
        data = raw
        tid = raw.get("TID") or raw.get("tid") or hint.get("tid")
        name = raw.get("tournamentName") or raw.get("name") or hint.get("tournament_name")
        start_ts = raw.get("startDate")
        swiss_rounds = raw.get("swissNum")
        top_cut = raw.get("topCut")
    if start_ts is None:
        start_ts = hint.get("start_ts")
    if swiss_rounds is None:
        swiss_rounds = hint.get("swiss_rounds")
    if top_cut is None:
        top_cut = hint.get("top_cut")
    if not tid:
        raise ValueError("Tournament payload has no TID")
    start_ts_i = _as_int(start_ts, 0) or 0
    return {
        "tid": str(tid),
        "name": str(name) if name is not None else str(tid),
        "start_ts": int(start_ts_i),
        "swiss_rounds_hint": _as_int(swiss_rounds),
        "top_cut_hint": _as_int(top_cut),
    }


# ---------------------------------------------------------------------------
# Deck extraction
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RawDeckCard:
    section: str  # "commander" | "mainboard"
    qty: int
    raw_name: str
    oracle_id_hint: str | None = None


@dataclass(slots=True)
class ExtractedDeck:
    source: str  # "deck_obj" | "tilde_text" | "unresolved_or_url"
    url: str | None = None
    cards: list[RawDeckCard] = field(default_factory=list)


_TILDE_HEADER_RE = re.compile(r"^\s*~~(.+?)~~\s*$")
_TILDE_CARD_RE = re.compile(r"^\s*(\d+)\s*[xX]?\s+(.+?)\s*$")


def _classify_section(raw_section: str) -> str | None:
    s = raw_section.strip().lower()
    if "commander" in s:
        return "commander"
    if "mainboard" in s or s in {"main", "main deck", "deck"}:
        return "mainboard"
    if s in IGNORED_FRONT_SECTION_KEYS:
        return None
    return None


def _parse_deck_obj(deck_obj: Any) -> list[RawDeckCard] | None:
    if deck_obj is None:
        return None
    if isinstance(deck_obj, str):
        s = deck_obj.strip()
        if not s or s == "None":
            return None
        if s.startswith("{"):
            try:
                deck_obj = json.loads(s)
            except json.JSONDecodeError:
                return None
        else:
            return None
    if not isinstance(deck_obj, dict) or not deck_obj:
        return None

    # Normalize section key lookup case-insensitively.
    section_items: list[tuple[str, Any]] = []
    for key, value in deck_obj.items():
        if not isinstance(key, str):
            continue
        sec = _classify_section(key)
        if sec is not None:
            section_items.append((sec, value))
    if not section_items:
        return None

    out: list[RawDeckCard] = []
    for section, content in section_items:
        if isinstance(content, dict):
            for raw_name, meta in content.items():
                name = str(raw_name)
                qty = 1
                hint = None
                if isinstance(meta, dict):
                    qty = _as_int(meta.get("count") or meta.get("quantity") or meta.get("qty"), 1) or 1
                    hint = _as_str_or_none(meta.get("id") or meta.get("oracle_id"))
                    if meta.get("name"):
                        name = str(meta["name"])
                elif isinstance(meta, (int, float)):
                    qty = int(meta)
                if qty <= 0:
                    continue
                out.append(RawDeckCard(section=section, qty=qty, raw_name=name, oracle_id_hint=hint))
        elif isinstance(content, list):
            for meta in content:
                if isinstance(meta, dict):
                    name = _as_str_or_none(meta.get("name") or meta.get("card") or meta.get("card_name"))
                    if not name:
                        continue
                    qty = _as_int(meta.get("count") or meta.get("quantity") or meta.get("qty"), 1) or 1
                    hint = _as_str_or_none(meta.get("id") or meta.get("oracle_id"))
                    if qty > 0:
                        out.append(RawDeckCard(section=section, qty=qty, raw_name=name, oracle_id_hint=hint))
        elif isinstance(content, str):
            # Rare: section as plain text lines
            out.extend(_parse_tilde_body(content, section))
    return out if out else None


def _parse_tilde_body(text: str, current_section: str | None = None) -> list[RawDeckCard]:
    out: list[RawDeckCard] = []
    section = current_section
    for line in text.splitlines():
        line_stripped = line.strip()
        if not line_stripped:
            continue
        m = _TILDE_HEADER_RE.match(line_stripped)
        if m:
            section = _classify_section(m.group(1))
            continue
        if section is None:
            continue
        if line_stripped.startswith("#") or line_stripped.startswith("//"):
            continue
        mc = _TILDE_CARD_RE.match(line_stripped)
        if mc:
            qty = int(mc.group(1))
            name = mc.group(2).strip()
        else:
            qty = 1
            name = re.sub(r"^\d+\s*[xX]\s*", "", line_stripped).strip()
        if qty <= 0 or not name:
            continue
        out.append(RawDeckCard(section=section, qty=qty, raw_name=name))
    return out


def _parse_tilde_text(text: str) -> list[RawDeckCard] | None:
    if not isinstance(text, str):
        return None
    if "~~Commanders~~" not in text and "~~Mainboard~~" not in text:
        return None
    cards = _parse_tilde_body(text, None)
    return cards if cards else None


def extract_deck(deck_obj: Any, decklist: Any) -> ExtractedDeck:
    cards = _parse_deck_obj(deck_obj)
    if cards:
        return ExtractedDeck(source="deck_obj", cards=cards)
    if isinstance(decklist, str):
        text = decklist.strip()
        if text and text != "None":
            if text.startswith("http://") or text.startswith("https://"):
                return ExtractedDeck(source="unresolved_or_url", url=text)
            cards = _parse_tilde_text(decklist)
            if cards:
                return ExtractedDeck(source="tilde_text", cards=cards)
    return ExtractedDeck(source="unresolved_or_url", url=None)


# ---------------------------------------------------------------------------
# Tournament parsing
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ParsedTournament:
    tournament_row: dict[str, Any]
    entries: list[dict[str, Any]]
    deck_cards: list[dict[str, Any]]
    pods: list[dict[str, Any]]
    pod_seats: list[dict[str, Any]]
    unresolved: list[dict[str, Any]]
    stats: dict[str, Any]


def _resolve_tournament_pilots(
    tid: str, standings: list[dict[str, Any]], rounds: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, str], dict[str, str | None]]:
    """Return (pilot records for standings, id->pilot, raw-name->pilot, normname->unique pilot)."""
    pilots: list[dict[str, Any]] = []
    id_to_pilot: dict[str, str] = {}
    seen_pilots: set[str] = set()
    for st in standings:
        raw_id = _as_str_or_none(st.get("id"))
        name = st.get("name")
        if raw_id:
            pid = raw_id
        else:
            pid = f"anon::{tid}::{slugify(name)}"
        if pid in seen_pilots:
            # Duplicate standing for same pilot id: keep first for identity map but still record entry.
            pass
        seen_pilots.add(pid)
        pilots.append({"raw_id": raw_id, "pilot_id": pid, "pilot_name": str(name) if name is not None else pid, "standing": st})
        if raw_id:
            id_to_pilot.setdefault(raw_id, pid)

    # Name -> pilot mapping only when unambiguous within this TID.
    name_candidates: dict[str, list[str]] = defaultdict(list)
    for p in pilots:
        nn = normalize_person_name(p["pilot_name"])
        if nn and p["pilot_id"] not in name_candidates[nn]:
            name_candidates[nn].append(p["pilot_id"])
    name_to_pilot: dict[str, str | None] = {
        nn: (ids[0] if len(ids) == 1 else None) for nn, ids in name_candidates.items()
    }
    return pilots, id_to_pilot, name_to_pilot, name_candidates


def _tables_iter(rounds: list[dict[str, Any]]):
    for round_obj in rounds or []:
        if not isinstance(round_obj, dict):
            continue
        round_label = str(round_obj.get("round"))
        for table_obj in round_obj.get("tables") or []:
            if isinstance(table_obj, dict):
                yield round_label, round_obj, table_obj


def _resolve_table_outcome(
    table_obj: dict[str, Any],
    seat_players: list[dict[str, Any]],
) -> tuple[str, int | None]:
    """Resolve pod outcome per INGESTION.md, handling live API draw representation."""
    winner_id_raw = table_obj.get("winner_id")
    winner_name_raw = table_obj.get("winner")
    winner_id = _as_str_or_none(winner_id_raw)
    winner_name = _as_str_or_none(winner_name_raw)
    if winner_id is None and isinstance(winner_id_raw, (int, float)):
        winner_id = str(int(winner_id_raw))

    # Case 3: pod draw (winner_id "Draw", winner "Draw", or both null on a completed table).
    if _is_draw_token(winner_id_raw) or _is_draw_token(winner_name_raw):
        return "draw", None
    if winner_id is None and winner_name is None:
        return "draw", None

    # Case 1: winner by ID (match raw player ID first, then resolved pilot ID).
    if winner_id is not None:
        id_matches = [i + 1 for i, p in enumerate(seat_players) if p["raw_id"] and str(p["raw_id"]) == winner_id]
        if not id_matches:
            id_matches = [i + 1 for i, p in enumerate(seat_players) if p["pilot_id"] == winner_id]
        if len(id_matches) == 1:
            return "win", id_matches[0]
        # Fall through to name fallback only if ID matches nothing (data quality fallback).
        if id_matches:
            return "ambiguous", None

    # Case 2: winner by name (no usable ID) and unique match among seated players.
    if winner_name is not None:
        target = normalize_person_name(winner_name)
        name_matches = [
            i + 1
            for i, p in enumerate(seat_players)
            if normalize_person_name(p.get("name")) == target
        ]
        if len(name_matches) == 1:
            return "win", name_matches[0]
        return "ambiguous", None

    return "ambiguous", None


def parse_tournament(
    raw: dict[str, Any],
    resolver: CardResolver,
    *,
    manifest_hint: dict[str, Any] | None = None,
    deck_cards_registry: dict[str, list[tuple[str, str, str, int, int]]] | None = None,
    external_deck_index: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> ParsedTournament:
    meta = _extract_tournament_meta(raw, manifest_hint)
    tid = meta["tid"]
    if isinstance(raw.get("data"), dict):
        standings = raw.get("standings") or []
        rounds = raw.get("rounds") or []
    else:
        standings = raw.get("standings") or []
        rounds = raw.get("rounds") or []
    if not isinstance(standings, list):
        standings = []
    if not isinstance(rounds, list):
        rounds = []

    start_ts = meta["start_ts"]
    start_date = datetime.fromtimestamp(start_ts, tz=timezone.utc).date() if start_ts else date(1970, 1, 1)

    pilots, id_to_pilot, name_to_pilot, name_candidates = _resolve_tournament_pilots(tid, standings, rounds)

    def resolve_seat_player(p: dict[str, Any]) -> tuple[str, str, str | None]:
        raw_id = _as_str_or_none(p.get("id"))
        name = str(p.get("name") or raw_id or "")
        if raw_id and raw_id in id_to_pilot:
            return id_to_pilot[raw_id], raw_id, name
        if raw_id:
            # Table references a player absent from standings; keep stable ID.
            return raw_id, raw_id, name
        nn = normalize_person_name(name)
        mapped = name_to_pilot.get(nn)
        if mapped:
            return mapped, None, name
        return f"anon::{tid}::{slugify(name)}", None, name

    # Pre-scan round table players so decks present only on round tables can backfill standings.
    table_decks_by_pilot: dict[str, tuple[Any, Any]] = {}
    table_names_by_pilot: dict[str, str] = {}
    computed_round_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"wins": 0, "draws": 0, "losses": 0, "byes": 0}
    )
    for round_label, round_obj, table_obj in _tables_iter(rounds):
        players = table_obj.get("players") or []
        if not isinstance(players, list):
            continue
        seat_players = []
        for p in players:
            if not isinstance(p, dict):
                continue
            pid, raw_id, name = resolve_seat_player(p)
            seat_players.append({"pilot_id": pid, "raw_id": raw_id, "name": name, "raw": p})
            if p.get("deckObj") or p.get("decklist"):
                table_decks_by_pilot.setdefault(pid, (p.get("deckObj"), p.get("decklist")))
            if name:
                table_names_by_pilot.setdefault(pid, name)
        if str(table_obj.get("table")) == "Byes":
            for sp in seat_players:
                computed_round_stats[sp["pilot_id"]]["byes"] += 1
            continue
        status = table_obj.get("status")
        if status not in COMPLETED_STATUSES:
            continue
        outcome_type, winning_seat = _resolve_table_outcome(table_obj, seat_players)
        for idx, sp in enumerate(seat_players, start=1):
            st = computed_round_stats[sp["pilot_id"]]
            if outcome_type == "win":
                if idx == winning_seat:
                    st["wins"] += 1
                else:
                    st["losses"] += 1
            elif outcome_type == "draw":
                st["draws"] += 1
            # ambiguous tables do not contribute W/D/L

    # ---- Entries + deck normalization ----
    entries: list[dict[str, Any]] = []
    unresolved_counts: dict[str, int] = defaultdict(int)
    stats: dict[str, Any] = {
        "tid": tid,
        "entry_count": 0,
        "valid_entry_count": 0,
        "deck_sources": defaultdict(int),
        "deck_obj_resolved_occurrences": 0,
        "deck_obj_unresolved_occurrences": 0,
        "external_url_resolved_occurrences": 0,
        "external_url_unresolved_occurrences": 0,
        "all_resolved_occurrences": 0,
        "all_unresolved_occurrences": 0,
        "table_count": 0,
        "tables_by_status": defaultdict(int),
        "ambiguous_tables": 0,
        "draw_tables": 0,
        "win_tables": 0,
    }
    entry_by_pilot: dict[str, dict[str, Any]] = {}

    for p in pilots:
        st = p["standing"]
        pid = p["pilot_id"]
        pilot_name = p["pilot_name"]
        if not pilot_name and pid in table_names_by_pilot:
            pilot_name = table_names_by_pilot[pid]

        deck_obj = st.get("deckObj")
        decklist = st.get("decklist")
        if not deck_obj and not decklist and pid in table_decks_by_pilot:
            deck_obj, decklist = table_decks_by_pilot[pid]
        extracted = extract_deck(deck_obj, decklist)
        # External provider cache (pre-Scrollrack Moxfield/Archidekt URLs).
        if extracted.source == "unresolved_or_url" and extracted.url and external_deck_index:
            from .decklists import parse_provider_url
            ref = parse_provider_url(extracted.url)
            rec = external_deck_index.get(ref) if ref else None
            if rec and rec.get("status") == "ok":
                ext_cards: list[RawDeckCard] = []
                for c in rec.get("commanders") or []:
                    ext_cards.append(RawDeckCard("commander", int(c.get("qty", 1)), str(c.get("name", ""))))
                for c in rec.get("mainboard") or []:
                    ext_cards.append(RawDeckCard("mainboard", int(c.get("qty", 1)), str(c.get("name", ""))))
                if ext_cards:
                    extracted = ExtractedDeck(source="external_url", url=extracted.url, cards=ext_cards)
        stats["deck_sources"][extracted.source] += 1

        # Resolve cards.
        resolved_cards: list[tuple[CardInfo, str, int]] = []
        unresolved_in_deck: list[tuple[str, int]] = []
        for rc in extracted.cards:
            info = resolver.resolve(rc.raw_name, rc.oracle_id_hint)
            if info is None:
                unresolved_in_deck.append((rc.raw_name, rc.qty))
                unresolved_counts[rc.raw_name] += rc.qty
            else:
                resolved_cards.append((info, rc.section, rc.qty))

        source = extracted.source
        n_unres = sum(q for _, q in unresolved_in_deck)
        n_res = sum(q for _, _, q in resolved_cards)
        stats["all_resolved_occurrences"] += n_res
        stats["all_unresolved_occurrences"] += n_unres
        if source == "deck_obj":
            stats["deck_obj_resolved_occurrences"] += n_res
            stats["deck_obj_unresolved_occurrences"] += n_unres
        if source == "external_url":
            stats["external_url_resolved_occurrences"] += n_res
            stats["external_url_unresolved_occurrences"] += n_unres

        commander_cards = [c for c in resolved_cards if c[1] == "commander"]
        mainboard_cards = [c for c in resolved_cards if c[1] == "mainboard"]
        all_resolved = len(unresolved_in_deck) == 0 and len(extracted.cards) > 0
        commander_qty = sum(q for _, _, q in commander_cards)
        mainboard_qty = sum(q for _, _, q in mainboard_cards)
        total_cards = commander_qty + mainboard_qty if extracted.cards else None

        commander_pair_id: str | None = None
        commander_names: str | None = None
        color_mask: int | None = None
        if commander_cards:
            # Preserve one entry per commander card; partners are distinct oracle_ids.
            cmd_pairs = sorted((info.oracle_id, info.name) for info, _, _ in commander_cards)
            commander_pair_id = "|".join(oid for oid, _ in cmd_pairs)
            commander_names = " | ".join(name for _, name in cmd_pairs)
            mask = 0
            for info, _, _ in commander_cards:
                mask |= info.color_identity_mask
            color_mask = mask

        # Aggregate resolved cards by (oracle_id, section) for validation and deck_cards.
        agg_mainboard: dict[str, int] = defaultdict(int)
        agg_all: dict[str, int] = defaultdict(int)
        agg_info: dict[str, CardInfo] = {}
        for info, section, qty in resolved_cards:
            agg_info[info.oracle_id] = info
            agg_all[info.oracle_id] += qty
            if section == "mainboard":
                agg_mainboard[info.oracle_id] += qty

        deck_hash: str | None = None
        if source in {"deck_obj", "tilde_text", "external_url"} and all_resolved and commander_pair_id:
            h = hashlib.sha256()
            h.update(commander_pair_id.encode("utf-8"))
            for oid in sorted(agg_mainboard):
                h.update(f"|{oid}:{agg_mainboard[oid]}".encode("utf-8"))
            deck_hash = h.hexdigest()

        # Validation.
        is_valid = False
        if source in {"deck_obj", "tilde_text", "external_url"} and all_resolved and commander_pair_id:
            checks = [
                commander_qty in (1, 2),
                total_cards == 100,
                color_mask is not None,
                all(
                    ((info.color_identity_mask & ~color_mask) == 0)
                    for info, _, _ in resolved_cards
                ) if color_mask is not None else False,
                all(
                    (info.released_at <= start_date + timedelta(days=14))
                    for info, _, _ in resolved_cards
                ),
                all(
                    (qty <= 1 or agg_info[oid].is_multi_copy_legal)
                    for oid, qty in agg_all.items()
                ),
            ]
            # If a commander ended up in mainboard with empty Commanders -> invalid (already no commander_pair_id).
            is_valid = all(checks)

        raw_url = extracted.url
        entry_row = {
            "tid": tid,
            "pilot_id": pid,
            "pilot_name": pilot_name,
            "standing": _as_int(st.get("standing")),
            "wins": _as_int(st.get("wins")),
            "draws": _as_int(st.get("draws")),
            "losses": _as_int(st.get("losses")),
            "byes": _as_int(st.get("byes")),
            "deck_source": source,
            "raw_decklist_url": raw_url,
            "deck_hash": deck_hash,
            "commander_pair_id": commander_pair_id,
            "commander_names": commander_names,
            "color_identity_mask": color_mask,
            "total_cards": total_cards,
            "is_valid_100_singleton": is_valid,
        }
        # Fallback W/D/L/B from rounds when standings omit them (GET payloads).
        rstats = computed_round_stats.get(pid)
        if entry_row["wins"] is None:
            entry_row["wins"] = rstats["wins"] if rstats else 0
        if entry_row["draws"] is None:
            entry_row["draws"] = rstats["draws"] if rstats else 0
        if entry_row["losses"] is None:
            entry_row["losses"] = rstats["losses"] if rstats else 0
        if entry_row["byes"] is None:
            entry_row["byes"] = rstats["byes"] if rstats else 0
        if entry_row["standing"] is None:
            entry_row["standing"] = len(entries) + 1

        entries.append(entry_row)
        entry_by_pilot.setdefault(pid, entry_row)
        stats["entry_count"] += 1
        if is_valid:
            stats["valid_entry_count"] += 1

        # Deck cards for this deck_hash (compact tuples; dedup globally by hash).
        if deck_hash is not None and deck_cards_registry is not None and deck_hash not in deck_cards_registry:
            rows_t: list[tuple[str, str, str, int, int]] = []
            commander_agg: dict[str, int] = defaultdict(int)
            for info, section, qty in commander_cards:
                commander_agg[info.oracle_id] += qty
                agg_info[info.oracle_id] = info
            for oid, qty in sorted(commander_agg.items()):
                info = agg_info[oid]
                rows_t.append((oid, info.name, "commander", qty, info.color_identity_mask))
            for oid, qty in sorted(agg_mainboard.items()):
                info = agg_info[oid]
                rows_t.append((oid, info.name, "mainboard", qty, info.color_identity_mask))
            deck_cards_registry[deck_hash] = rows_t

    # ---- Pods + seats ----
    pods: list[dict[str, Any]] = []
    pod_seats: list[dict[str, Any]] = []
    seen_pod_ids: set[str] = set()
    for round_label, round_obj, table_obj in _tables_iter(rounds):
        table_label = table_obj.get("table")
        if str(table_label) == "Byes":
            continue
        status = table_obj.get("status")
        stats["tables_by_status"][str(status)] += 1
        if status not in COMPLETED_STATUSES:
            continue
        stats["table_count"] += 1
        players = table_obj.get("players") or []
        if not isinstance(players, list):
            continue
        seat_players: list[dict[str, Any]] = []
        for p in players:
            if not isinstance(p, dict):
                continue
            pid, raw_id, name = resolve_seat_player(p)
            seat_players.append({"pilot_id": pid, "raw_id": raw_id, "name": name})
        pod_size = len(seat_players)
        if pod_size == 0:
            continue
        outcome_type, winning_seat = _resolve_table_outcome(table_obj, seat_players)
        if outcome_type == "win":
            stats["win_tables"] += 1
        elif outcome_type == "draw":
            stats["draw_tables"] += 1
        else:
            stats["ambiguous_tables"] += 1

        is_top_cut = not round_label.isdigit()
        swiss_round_num = int(round_label) if round_label.isdigit() else None
        table_num = _as_int(table_label, -1)
        if table_num is None:
            table_num = -1
        pod_id = f"{tid}::R{round_label}::T{table_label}"
        if pod_id in seen_pod_ids:
            # Extremely defensive: identical table label repeated in a payload.
            continue
        seen_pod_ids.add(pod_id)

        all_valid = False
        seat_valid_flags = []
        for sp in seat_players:
            ent = entry_by_pilot.get(sp["pilot_id"])
            seat_valid_flags.append(bool(ent and ent["is_valid_100_singleton"]))
        if pod_size == 4 and all(seat_valid_flags):
            all_valid = True

        pods.append({
            "pod_id": pod_id,
            "tid": tid,
            "start_ts": start_ts,
            "round_label": round_label,
            "swiss_round_num": swiss_round_num,
            "is_top_cut": is_top_cut,
            "table_num": table_num,
            "pod_size": pod_size,
            "is_valid_4p_pod": pod_size == 4,
            "outcome_type": outcome_type,
            "winning_seat": winning_seat,
            "all_4_decks_valid": all_valid,
        })
        for idx, sp in enumerate(seat_players, start=1):
            ent = entry_by_pilot.get(sp["pilot_id"])
            pod_seats.append({
                "pod_id": pod_id,
                "seat": idx,
                "pilot_id": sp["pilot_id"],
                "deck_hash": ent["deck_hash"] if ent else None,
                "commander_pair_id": ent["commander_pair_id"] if ent else None,
                "color_identity_mask": ent["color_identity_mask"] if ent else None,
                "did_win": outcome_type == "win" and winning_seat == idx,
                "is_draw": outcome_type == "draw",
            })

    # Tournament summary row.
    n_entries = len(entries)
    valid_rate = (stats["valid_entry_count"] / n_entries) if n_entries else 0.0
    swiss_rounds = meta["swiss_rounds_hint"]
    if swiss_rounds is None:
        numeric_labels = [str(r.get("round")) for r in rounds if isinstance(r, dict)]
        swiss_rounds = sum(1 for x in numeric_labels if x.isdigit())
    top_cut = meta["top_cut_hint"]
    if top_cut is None:
        top_cut = 0
        for r in rounds:
            if isinstance(r, dict):
                lab = str(r.get("round"))
                if not lab.isdigit():
                    m = re.search(r"(\d+)", lab)
                    if m:
                        top_cut = max(top_cut, int(m.group(1)))
    tournament_row = {
        "tid": tid,
        "tournament_name": meta["name"],
        "start_ts": start_ts,
        "start_date": start_date if start_ts else None,
        "player_count": n_entries,
        "swiss_rounds": int(swiss_rounds or 0),
        "top_cut": int(top_cut or 0),
        "valid_deck_rate": float(valid_rate),
    }

    unresolved_rows = [
        {"tid": tid, "raw_card_name": name, "count": int(cnt)}
        for name, cnt in sorted(unresolved_counts.items())
    ]
    return ParsedTournament(
        tournament_row=tournament_row,
        entries=entries,
        deck_cards=[],  # populated via deck_cards_registry
        pods=pods,
        pod_seats=pod_seats,
        unresolved=unresolved_rows,
        stats=stats,
    )


# ---------------------------------------------------------------------------
# Build dataset
# ---------------------------------------------------------------------------


def _write_deck_cards_chunked(
    registry: dict[str, list[tuple[str, str, str, int, int]]], path: Path
) -> int:
    """Write deduplicated deck_cards.parquet in bounded-memory chunks; return row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pa_schema = pa.schema([
        ("deck_hash", pa.string()),
        ("oracle_id", pa.string()),
        ("card_name", pa.string()),
        ("section", pa.string()),
        ("qty", pa.int8()),
        ("card_color_mask", pa.uint8()),
    ])
    total = sum(len(v) for v in registry.values())
    if total == 0:
        pl.DataFrame([], schema=DECK_CARDS_SCHEMA).write_parquet(tmp, compression="zstd")
        os.replace(tmp, path)
        return 0
    chunk_size = 400_000
    writer = pq.ParquetWriter(tmp, pa_schema, compression="zstd")
    cols: list[list[Any]] = [[], [], [], [], [], []]
    n_chunk = 0
    try:
        for dh in sorted(registry):
            for row in registry[dh]:
                cols[0].append(dh)
                cols[1].append(row[0])
                cols[2].append(row[1])
                cols[3].append(row[2])
                cols[4].append(row[3])
                cols[5].append(row[4])
                n_chunk += 1
                if n_chunk >= chunk_size:
                    table = pa.table({
                        "deck_hash": pa.array(cols[0], type=pa.string()),
                        "oracle_id": pa.array(cols[1], type=pa.string()),
                        "card_name": pa.array(cols[2], type=pa.string()),
                        "section": pa.array(cols[3], type=pa.string()),
                        "qty": pa.array(cols[4], type=pa.int8()),
                        "card_color_mask": pa.array(cols[5], type=pa.uint8()),
                    }, schema=pa_schema)
                    writer.write_table(table)
                    cols = [[], [], [], [], [], []]
                    n_chunk = 0
        if n_chunk:
            table = pa.table({
                "deck_hash": pa.array(cols[0], type=pa.string()),
                "oracle_id": pa.array(cols[1], type=pa.string()),
                "card_name": pa.array(cols[2], type=pa.string()),
                "section": pa.array(cols[3], type=pa.string()),
                "qty": pa.array(cols[4], type=pa.int8()),
                "card_color_mask": pa.array(cols[5], type=pa.uint8()),
            }, schema=pa_schema)
            writer.write_table(table)
    finally:
        writer.close()
    os.replace(tmp, path)
    return total


def _write_parquet_atomic(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.write_parquet(tmp, compression="zstd")
    os.replace(tmp, path)


def _load_manifest_hints() -> dict[str, dict[str, Any]]:
    from . import MANIFEST_PATH
    if not MANIFEST_PATH.exists():
        return {}
    try:
        df = pl.read_parquet(MANIFEST_PATH)
    except Exception as exc:
        log.warning("Could not read manifest for metadata hints: %s", exc)
        return {}
    hints: dict[str, dict[str, Any]] = {}
    for row in df.iter_rows(named=True):
        tid = row.get("tid")
        if tid:
            hints[str(tid)] = row
    return hints


def build_dataset(
    *,
    tournaments_dir: Path | None = None,
    processed_dir: Path | None = None,
    resolver: CardResolver | None = None,
    max_files: int | None = None,
) -> dict[str, Any]:
    """Parse all cached tournament payloads and write the six Parquet tables + summary JSON."""
    from .scryfall import load_resolver

    tdir = tournaments_dir or TOURNAMENTS_DIR
    pdir = processed_dir or PROCESSED_DIR
    pdir.mkdir(parents=True, exist_ok=True)
    if resolver is None:
        resolver = load_resolver()
    manifest_hints = _load_manifest_hints()
    try:
        from .decklists import load_external_deck_index
        external_deck_index = load_external_deck_index(rebuild_if_missing=True)
    except Exception as exc:
        log.warning("Could not load external decklist index: %s", exc)
        external_deck_index = {}
    if external_deck_index:
        log.info("Loaded %d external decklist cache entries", len(external_deck_index))

    files = sorted(tdir.glob("*.json.gz"))
    if max_files is not None:
        files = files[:max_files]

    tournament_rows: list[dict[str, Any]] = []
    entry_rows: list[dict[str, Any]] = []
    pod_rows: list[dict[str, Any]] = []
    seat_rows: list[dict[str, Any]] = []
    unresolved_rows: list[dict[str, Any]] = []
    deck_cards_registry: dict[str, list[tuple[str, str, str, int, int]]] = {}

    agg_sources: dict[str, int] = defaultdict(int)
    tot = {
        "deck_obj_resolved_occurrences": 0,
        "deck_obj_unresolved_occurrences": 0,
        "external_url_resolved_occurrences": 0,
        "external_url_unresolved_occurrences": 0,
        "all_resolved_occurrences": 0,
        "all_unresolved_occurrences": 0,
        "table_count": 0,
        "ambiguous_tables": 0,
        "draw_tables": 0,
        "win_tables": 0,
        "tables_by_status": defaultdict(int),
    }
    parse_errors: list[dict[str, str]] = []

    for path in files:
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                raw = json.load(fh)
            parsed = parse_tournament(
                raw,
                resolver,
                manifest_hint=manifest_hints.get(path.name.removesuffix(".json.gz")),
                deck_cards_registry=deck_cards_registry,
                external_deck_index=external_deck_index,
            )
        except Exception as exc:  # Keep building; report failures.
            log.warning("Failed to parse %s: %s: %s", path.name, type(exc).__name__, exc)
            parse_errors.append({"file": path.name, "error": f"{type(exc).__name__}: {exc}"})
            continue
        tournament_rows.append(parsed.tournament_row)
        entry_rows.extend(parsed.entries)
        pod_rows.extend(parsed.pods)
        seat_rows.extend(parsed.pod_seats)
        unresolved_rows.extend(parsed.unresolved)
        for k, v in parsed.stats["deck_sources"].items():
            agg_sources[k] += v
        for k in tot:
            if k == "tables_by_status":
                for sk, sv in parsed.stats["tables_by_status"].items():
                    tot[k][sk] += sv
            else:
                tot[k] += parsed.stats[k]

    # Deterministic ordering.
    tournament_rows.sort(key=lambda r: (r["start_ts"], r["tid"]))
    entry_rows.sort(key=lambda r: (r["tid"], r["standing"] if r["standing"] is not None else 10**9, r["pilot_id"]))
    pod_rows.sort(key=lambda r: (r["tid"], r["round_label"], r["table_num"]))
    seat_rows.sort(key=lambda r: (r["pod_id"], r["seat"]))
    unresolved_rows.sort(key=lambda r: (r["tid"], r["raw_card_name"]))

    tournaments_df = pl.DataFrame(tournament_rows, schema=TOURNAMENTS_SCHEMA, strict=False)
    entries_df = pl.DataFrame(entry_rows, schema=ENTRIES_SCHEMA, strict=False)
    pods_df = pl.DataFrame(pod_rows, schema=PODS_SCHEMA, strict=False)
    pod_seats_df = pl.DataFrame(seat_rows, schema=POD_SEATS_SCHEMA, strict=False)
    unresolved_df = pl.DataFrame(unresolved_rows, schema=UNRESOLVED_SCHEMA, strict=False)

    _write_parquet_atomic(tournaments_df, pdir / "tournaments.parquet")
    _write_parquet_atomic(entries_df, pdir / "entries.parquet")
    n_deck_cards_rows = _write_deck_cards_chunked(deck_cards_registry, pdir / "deck_cards.parquet")
    _write_parquet_atomic(pods_df, pdir / "pods.parquet")
    _write_parquet_atomic(pod_seats_df, pdir / "pod_seats.parquet")
    _write_parquet_atomic(unresolved_df, pdir / "unresolved_cards.parquet")

    # Sanity report metrics.
    swiss_valid = pods_df.filter(
        pl.col("is_valid_4p_pod")
        & (~pl.col("is_top_cut"))
        & (pl.col("outcome_type") != "ambiguous")
    ) if pods_df.height else pods_df

    n_sanity = swiss_valid.height
    seat_rates: dict[str, float] = {}
    if n_sanity:
        outcomes = swiss_valid["outcome_type"].to_list()
        seats = swiss_valid["winning_seat"].to_list()
        draws = sum(1 for o in outcomes if o == "draw")
        seat_counts = {1: 0, 2: 0, 3: 0, 4: 0}
        for o, ws in zip(outcomes, seats):
            if o == "win" and ws in seat_counts:
                seat_counts[ws] += 1
        for s in (1, 2, 3, 4):
            seat_rates[f"seat_{s}_win_rate"] = seat_counts[s] / n_sanity
        seat_rates["draw_rate"] = draws / n_sanity
        seat_rates["probability_sum"] = sum(seat_rates.values())
    else:
        seat_rates = {
            "seat_1_win_rate": 0.0, "seat_2_win_rate": 0.0,
            "seat_3_win_rate": 0.0, "seat_4_win_rate": 0.0,
            "draw_rate": 0.0, "probability_sum": 0.0,
        }

    deck_obj_total = tot["deck_obj_resolved_occurrences"] + tot["deck_obj_unresolved_occurrences"]
    external_total = tot["external_url_resolved_occurrences"] + tot["external_url_unresolved_occurrences"]
    all_total = tot["all_resolved_occurrences"] + tot["all_unresolved_occurrences"]
    resolution = {
        "external_url_resolved_occurrences": tot["external_url_resolved_occurrences"],
        "external_url_unresolved_occurrences": tot["external_url_unresolved_occurrences"],
        "external_url_resolution_rate": (tot["external_url_resolved_occurrences"] / external_total) if external_total else 0.0,
        "deck_obj_resolved_occurrences": tot["deck_obj_resolved_occurrences"],
        "deck_obj_unresolved_occurrences": tot["deck_obj_unresolved_occurrences"],
        "deck_obj_resolution_rate": (tot["deck_obj_resolved_occurrences"] / deck_obj_total) if deck_obj_total else 0.0,
        "all_resolved_occurrences": tot["all_resolved_occurrences"],
        "all_unresolved_occurrences": tot["all_unresolved_occurrences"],
        "all_resolution_rate": (tot["all_resolved_occurrences"] / all_total) if all_total else 0.0,
    }

    # Top unresolved names.
    unresolved_agg: dict[str, int] = defaultdict(int)
    for r in unresolved_rows:
        unresolved_agg[r["raw_card_name"]] += r["count"]
    top_unresolved = sorted(unresolved_agg.items(), key=lambda kv: (-kv[1], kv[0]))[:20]

    summary = {
        "generated_at_ts": int(datetime.now(timezone.utc).timestamp()),
        "tournament_files": len(files),
        "tournaments_parsed": len(tournament_rows),
        "parse_error_count": len(parse_errors),
        "parse_errors": parse_errors[:50],
        "entries": len(entry_rows),
        "valid_entries": int(entries_df["is_valid_100_singleton"].sum()) if entries_df.height else 0,
        "unique_deck_hashes": entries_df.filter(pl.col("deck_hash").is_not_null())["deck_hash"].n_unique() if entries_df.height else 0,
        "external_url_valid_entries": int(entries_df.filter((pl.col("deck_source") == "external_url") & pl.col("is_valid_100_singleton")).height) if entries_df.height else 0,
        "deck_cards_rows": n_deck_cards_rows,
        "pods": len(pod_rows),
        "valid_4p_pods": int(pods_df["is_valid_4p_pod"].sum()) if pods_df.height else 0,
        "all_4_decks_valid_pods": int(pods_df["all_4_decks_valid"].sum()) if pods_df.height else 0,
        "pod_seats_rows": len(seat_rows),
        "deck_sources": dict(agg_sources),
        "outcome_counts": {
            "win_tables": tot["win_tables"],
            "draw_tables": tot["draw_tables"],
            "ambiguous_tables": tot["ambiguous_tables"],
            "tables_by_status": dict(tot["tables_by_status"]),
        },
        "resolution": resolution,
        "seat_distribution": {
            "n_pods": n_sanity,
            **seat_rates,
        },
        "top_unresolved": [{"raw_card_name": n, "count": c} for n, c in top_unresolved],
        "unresolved_rows": len(unresolved_rows),
    }
    BUILD_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = BUILD_SUMMARY_PATH.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)
    os.replace(tmp, BUILD_SUMMARY_PATH)
    return summary
