"""CLI for the resumable TopDeck.gg v2 EDH ingestion pipeline."""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import logging
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl

from . import (
    MANIFEST_PATH,
    MIN_START_DATE,
    MIN_START_TS,
    PROCESSED_DIR,
    SCROLLRACK_ERA_START_DATE,
    TOURNAMENTS_DIR,
    WINDOWS_PATH,
    date_to_utc_ts,
    ensure_dirs,
    load_api_key,
    utc_now_ts,
)
from .client import DailyQuotaExhaustedError, TopDeckClient
from .parser import (
    ACTIVE_STATUSES,
    parse_tournament,
    build_dataset,
)
from .scryfall import load_resolver, sync_scryfall

log = logging.getLogger("ingest_topdeck")

# ---------------------------------------------------------------------------
# Parquet schemas / atomic IO
# ---------------------------------------------------------------------------

MANIFEST_SCHEMA = {
    "tid": pl.Utf8,
    "tournament_name": pl.Utf8,
    "start_ts": pl.Int64,
    "start_date": pl.Date,
    "swiss_rounds": pl.Int32,
    "top_cut": pl.Int32,
    "player_count": pl.Int32,
    "is_league": pl.Boolean,
    "is_team_event": pl.Boolean,
    "discovered_at_ts": pl.Int64,
}

WINDOWS_SCHEMA = {
    "window_start_ts": pl.Int64,
    "window_end_ts": pl.Int64,
    "min_players": pl.Int32,
    "completed_at_ts": pl.Int64,
    "n_results": pl.Int32,
    "n_kept": pl.Int32,
}

HYDRATE_COLUMNS = [
    "name", "id", "decklist", "deckObj", "wins", "winsSwiss", "winsBracket",
    "draws", "losses", "byes", "winRate",
]
HYDRATE_TABLES = ["table", "players", "winner", "status"]
HYDRATE_PLAYERS = ["name", "id", "decklist"]


def _write_parquet_atomic(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.write_parquet(tmp, compression="zstd")
    os.replace(tmp, path)


def _read_parquet(path: Path, schema: dict[str, Any]) -> pl.DataFrame:
    if not path.exists():
        return pl.DataFrame(schema=schema)
    try:
        return pl.read_parquet(path)
    except Exception as exc:
        log.warning("Could not read %s (%s); starting empty", path, exc)
        return pl.DataFrame(schema=schema)


def _safe_tid_filename(tid: str) -> str:
    return tid.replace("/", "_").replace("\\", "_").strip() or "unknown"


def _write_json_gz_atomic(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as fh:
        json.dump(obj, fh, ensure_ascii=False, separators=(",", ":"))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _parse_iso_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise SystemExit(f"Invalid date {value!r}; expected YYYY-MM-DD") from exc


# ---------------------------------------------------------------------------
# smoke-test
# ---------------------------------------------------------------------------


def _summarize_tournament_schema(tid: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Assert expected GET schema and return diagnostics (raises AssertionError on mismatch)."""
    top_keys = set(payload.keys())
    assert {"data", "standings", "rounds"}.issubset(top_keys), (
        f"GET payload missing expected top-level keys: {sorted({'data','standings','rounds'} - top_keys)}"
    )
    standings = payload.get("standings") or []
    rounds = payload.get("rounds") or []
    assert isinstance(standings, list) and standings, "standings must be a non-empty list"
    assert isinstance(rounds, list) and rounds, "rounds must be a non-empty list"

    missing_standing_keys: Counter[str] = Counter()
    n_deck_obj = 0
    n_decklist = 0
    has_wdl = False
    for st in standings:
        for k in ("id", "name", "decklist", "deckObj"):
            if k not in st:
                missing_standing_keys[k] += 1
        if isinstance(st.get("deckObj"), dict) and st.get("deckObj"):
            n_deck_obj += 1
        if isinstance(st.get("decklist"), str) and st.get("decklist") not in ("", "None"):
            n_decklist += 1
        if all(st.get(k) is not None for k in ("wins", "draws", "losses")):
            has_wdl = True

    missing_table_keys: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    winner_id_types: Counter[str] = Counter()
    n_tables = 0
    n_draw_tables = 0
    for r in rounds:
        assert "round" in r and "tables" in r, "round entry missing round/tables"
        for t in r.get("tables") or []:
            n_tables += 1
            for k in ("table", "players", "winner", "winner_id", "status"):
                if k not in t:
                    missing_table_keys[k] += 1
            statuses[str(t.get("status"))] += 1
            wid = t.get("winner_id")
            winner_id_types[type(wid).__name__] += 1
            if isinstance(wid, str) and wid.strip().lower() == "draw":
                n_draw_tables += 1
                assert t.get("winner") is None, "Draw table unexpectedly has non-null winner name"
            for p in t.get("players") or []:
                if "id" not in p or "name" not in p:
                    missing_table_keys["players.id/name"] += 1

    assert not missing_standing_keys, f"Standings missing keys: {dict(missing_standing_keys)}"
    assert not missing_table_keys, f"Tables/players missing keys: {dict(missing_table_keys)}"
    assert n_deck_obj > 0, "GET payload has no structured deckObj in standings"
    assert any(
        isinstance(t.get("winner_id"), str | type(None)) for r in rounds for t in (r.get("tables") or [])
    ), "winner_id absent"

    return {
        "tid": tid,
        "name": (payload.get("data") or {}).get("name"),
        "startDate": (payload.get("data") or {}).get("startDate"),
        "top_keys": sorted(top_keys),
        "n_standings": len(standings),
        "n_with_deckObj": n_deck_obj,
        "n_with_decklist": n_decklist,
        "n_rounds": len(rounds),
        "n_tables": n_tables,
        "table_statuses": dict(statuses),
        "winner_id_types": dict(winner_id_types),
        "draw_tables": n_draw_tables,
        "standings_include_wins_draws_losses": has_wdl,
        "recommended_hydration_mode": "post_batches" if not has_wdl else "get",
    }


def cmd_smoke_test(args: argparse.Namespace) -> int:
    client = TopDeckClient(load_api_key())
    now = utc_now_ts()
    payload = {
        "game": "Magic: The Gathering",
        "format": "EDH",
        "last": 14,
        "participantMin": args.min_players,
        "leagues": False,
        "rounds": False,
        "columns": ["id"],
    }
    log.info("POST /v2/tournaments smoke query (last=14, participantMin=%d)", args.min_players)
    results = client.post_tournaments(payload)
    assert isinstance(results, list) and len(results) > 0, "POST returned an empty list"
    log.info("POST returned %d tournaments", len(results))

    # 'last' can include future/scheduled entries; select completed events in the past 14 days.
    candidates = [
        r for r in results
        if isinstance(r.get("startDate"), (int, float))
        and now - 14 * 86400 <= int(r["startDate"]) <= now
        and r.get("TID")
    ]
    if not candidates:
        raise SystemExit("No completed tournament in past 14 days from POST smoke query")
    candidates.sort(key=lambda r: int(r["startDate"]), reverse=True)

    summary: dict[str, Any] | None = None
    chosen_tid: str | None = None
    last_error: str | None = None
    for cand in candidates[:5]:
        tid = str(cand["TID"])
        log.info("GET /v2/tournaments/%s smoke check", tid)
        try:
            full = client.get_tournament(tid)
            summary = _summarize_tournament_schema(tid, full)
            chosen_tid = tid
            break
        except AssertionError as exc:
            last_error = str(exc)
            log.warning("Smoke candidate %s failed schema check: %s", tid, exc)
        except RuntimeError as exc:
            last_error = str(exc)
            log.warning("Smoke candidate %s GET failed: %s", tid, exc)
    if summary is None:
        raise SystemExit(f"Smoke test failed on candidates; last error: {last_error}")

    summary["post_result_count"] = len(results)
    summary["http_calls"] = {"post": client.post_calls, "get": client.get_calls}
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    client.close()
    return 0


# ---------------------------------------------------------------------------
# sync-scryfall
# ---------------------------------------------------------------------------


def cmd_sync_scryfall(args: argparse.Namespace) -> int:
    path = sync_scryfall(force=args.force)
    resolver = load_resolver(path=path)
    print(json.dumps({
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "playable_cards": len(resolver),
        "name_aliases": len(resolver.by_alias),
    }, indent=2))
    return 0


# ---------------------------------------------------------------------------
# discover
# ---------------------------------------------------------------------------


def _iter_windows(start_d: date, end_d: date, window_days: int = 14) -> list[tuple[int, int]]:
    """Partition [start_date, end_date] into contiguous Unix-second [start, end) intervals."""
    if window_days < 1:
        raise ValueError("window_days must be >= 1")
    start_ts = date_to_utc_ts(start_d)
    end_excl_ts = date_to_utc_ts(end_d + timedelta(days=1))
    windows: list[tuple[int, int]] = []
    ws = start_ts
    step = window_days * 86400
    while ws < end_excl_ts:
        we = min(ws + step, end_excl_ts)
        windows.append((ws, we))
        ws = we
    return windows


def cmd_discover(args: argparse.Namespace) -> int:
    start_d = _parse_iso_date(args.start_date)
    end_d = _parse_iso_date(args.end_date)
    if start_d < MIN_START_DATE:
        raise SystemExit(f"--start-date must be >= {MIN_START_DATE.isoformat()} (earliest TopDeck EDH history)")
    if end_d < start_d:
        raise SystemExit("--end-date must be >= --start-date")
    min_players = int(args.min_players)
    ensure_dirs()

    windows_df = _read_parquet(WINDOWS_PATH, WINDOWS_SCHEMA)
    manifest_df = _read_parquet(MANIFEST_PATH, MANIFEST_SCHEMA)

    completed_windows: set[tuple[int, int, int]] = set()
    if windows_df.height:
        for row in windows_df.iter_rows(named=True):
            completed_windows.add((int(row["window_start_ts"]), int(row["window_end_ts"]), int(row["min_players"])))

    manifest_rows: dict[str, dict[str, Any]] = {}
    if manifest_df.height:
        for row in manifest_df.iter_rows(named=True):
            manifest_rows[str(row["tid"])] = row

    windows: list[tuple[int, int]] = _iter_windows(start_d, end_d, int(args.window_days))
    pending = [w for w in windows if (w[0], w[1], min_players) not in completed_windows]
    log.info("Discovery range %s..%s (%d windows of %dd, %d already complete, %d pending, min_players=%d)",
             start_d, end_d, len(windows), int(args.window_days), len(windows) - len(pending), len(pending), min_players)

    client = TopDeckClient(load_api_key())
    try:
        for idx, (ws, we) in enumerate(pending, start=1):
            payload = {
                "game": "Magic: The Gathering",
                "format": "EDH",
                "start": int(ws),
                "end": int(we),
                "participantMin": min_players,
                "leagues": False,
                "rounds": False,
                "columns": ["id"],
            }
            ws_date = datetime.fromtimestamp(ws, tz=timezone.utc).date().isoformat()
            we_date = datetime.fromtimestamp(we - 1, tz=timezone.utc).date().isoformat()
            log.info("[%d/%d] Discovering %s .. %s", idx, len(pending), ws_date, we_date)
            results = client.post_tournaments(payload)
            n_results = len(results)
            n_kept = 0
            n_new = 0
            now_ts = utc_now_ts()
            for t in results:
                if not isinstance(t, dict):
                    continue
                tid = t.get("TID") or t.get("tid")
                start_ts = t.get("startDate")
                if not tid or not isinstance(start_ts, (int, float)):
                    continue
                start_ts_i = int(start_ts)
                if not (ws <= start_ts_i < we):
                    continue  # client-side window guard (API 'last'/boundary quirks)
                if bool(t.get("isLeague")):
                    continue
                if bool(t.get("isTeamEvent")):
                    continue
                standings = t.get("standings") or []
                player_count = len(standings) if isinstance(standings, list) else 0
                row = {
                    "tid": str(tid),
                    "tournament_name": str(t.get("tournamentName") or t.get("name") or tid),
                    "start_ts": start_ts_i,
                    "start_date": datetime.fromtimestamp(start_ts_i, tz=timezone.utc).date(),
                    "swiss_rounds": int(t.get("swissNum") or 0) if isinstance(t.get("swissNum"), (int, float)) else 0,
                    "top_cut": int(t.get("topCut") or 0) if isinstance(t.get("topCut"), (int, float)) else 0,
                    "player_count": int(player_count),
                    "is_league": bool(t.get("isLeague")),
                    "is_team_event": bool(t.get("isTeamEvent")),
                    "discovered_at_ts": now_ts,
                }
                if str(tid) not in manifest_rows:
                    n_new += 1
                manifest_rows[str(tid)] = row
                n_kept += 1

            # Upsert window marker.
            w_rows = [r for r in windows_df.to_dicts() if not (
                int(r["window_start_ts"]) == ws and int(r["window_end_ts"]) == we and int(r["min_players"]) == min_players
            )]
            w_rows.append({
                "window_start_ts": int(ws),
                "window_end_ts": int(we),
                "min_players": min_players,
                "completed_at_ts": now_ts,
                "n_results": int(n_results),
                "n_kept": int(n_kept),
            })
            windows_df = pl.DataFrame(w_rows, schema=WINDOWS_SCHEMA, strict=False)
            manifest_df = pl.DataFrame(list(manifest_rows.values()), schema=MANIFEST_SCHEMA, strict=False)
            manifest_df = manifest_df.sort(["start_ts", "tid"])
            _write_parquet_atomic(manifest_df, MANIFEST_PATH)
            _write_parquet_atomic(windows_df, WINDOWS_PATH)
            log.info("  fetched=%d kept=%d new=%d manifest_total=%d",
                     n_results, n_kept, n_new, manifest_df.height)
    except DailyQuotaExhaustedError as exc:
        log.error("%s Discovery checkpointed; resumable on next run.", exc)
        client.close()
        return 2
    client.close()
    print(json.dumps({
        "windows_total": len(windows),
        "windows_pending_at_start": len(pending),
        "manifest_tournaments": len(manifest_rows),
        "path": str(MANIFEST_PATH),
    }, indent=2))
    return 0


# ---------------------------------------------------------------------------
# hydrate
# ---------------------------------------------------------------------------


def _tournament_start_ts(payload: dict[str, Any]) -> int | None:
    if isinstance(payload.get("data"), dict):
        v = payload["data"].get("startDate")
    else:
        v = payload.get("startDate")
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _in_progress_reason(payload: dict[str, Any], *, now_ts: int) -> str | None:
    """Return a skip reason if the tournament is active/incomplete/future, else None."""
    start_ts = _tournament_start_ts(payload)
    if start_ts is not None and start_ts > now_ts:
        return "future_start"
    statuses: set[str] = set()
    rounds = payload.get("rounds") or []
    if isinstance(rounds, list):
        for r in rounds:
            if not isinstance(r, dict):
                continue
            for t in r.get("tables") or []:
                if isinstance(t, dict) and t.get("status") is not None:
                    statuses.add(str(t.get("status")))
    active = statuses & ACTIVE_STATUSES
    if active:
        return f"active_table_status:{','.join(sorted(active))}"
    if not rounds and start_ts is not None and (now_ts - start_ts) < 24 * 3600:
        return "started_within_24h_no_rounds"
    return None


def _hydrate_payload_ok(payload: dict[str, Any]) -> bool:
    if isinstance(payload.get("data"), dict):
        return isinstance(payload.get("standings"), list) and isinstance(payload.get("rounds"), list)
    return (
        ("TID" in payload or "tid" in payload)
        and isinstance(payload.get("standings"), list)
        and isinstance(payload.get("rounds"), list)
    )


def _cache_path(tid: str) -> Path:
    return TOURNAMENTS_DIR / f"{_safe_tid_filename(tid)}.json.gz"


def _hydrate_get(
    client: TopDeckClient,
    tid: str,
    *,
    now_ts: int,
    counters: Counter[str],
    skipped: list[tuple[str, str]],
) -> None:
    try:
        payload = client.get_tournament(tid)
    except RuntimeError as exc:
        msg = str(exc)
        if "HTTP 404" in msg:
            counters["failed_404"] += 1
            skipped.append((tid, "http_404"))
            log.warning("GET %s -> 404; skipping", tid)
            return
        raise
    reason = _in_progress_reason(payload, now_ts=now_ts)
    if reason is not None:
        counters["skipped_in_progress"] += 1
        skipped.append((tid, reason))
        log.info("Skipping %s (GET): %s", tid, reason)
        return
    _write_json_gz_atomic(payload, _cache_path(tid))
    counters["cached"] += 1


def cmd_hydrate(args: argparse.Namespace) -> int:
    ensure_dirs()
    manifest_df = _read_parquet(MANIFEST_PATH, MANIFEST_SCHEMA)
    if not manifest_df.height:
        log.error("Manifest is empty; run `discover` first")
        return 1
    all_tids = [str(t) for t in manifest_df["tid"].to_list()]
    cached_tids = {p.name.removesuffix(".json.gz") for p in TOURNAMENTS_DIR.glob("*.json.gz")}
    # Map tid -> cache filename using same safe transformation.
    missing_all = [tid for tid in all_tids if _safe_tid_filename(tid) not in cached_tids]
    already_cached_at_start = len(all_tids) - len(missing_all)
    log.info("Manifest tournaments=%d; cached=%d; missing=%d (via=%s)",
             len(all_tids), already_cached_at_start, len(missing_all), args.via)
    missing = missing_all
    if args.limit is not None:
        missing = missing[: max(0, int(args.limit))]

    if not missing:
        print(json.dumps({
            "manifest_tournaments": len(all_tids),
            "already_cached_at_start": already_cached_at_start,
            "missing_at_start": len(missing_all),
            "missing": 0,
            "cached_this_run": 0,
            "http_calls": {"get": 0, "post": 0},
            "idempotent_zero_refetch": True,
        }, indent=2))
        return 0

    via = args.via
    if via == "auto":
        # Batched POST TID mode is faster (5 RPM * batch_size) and returns official
        # wins/draws/losses/byes + deckObj/winner_id; GET remains the fallback.
        via = "post"
    batch_size = max(1, min(int(args.batch_size), 100))

    client = TopDeckClient(load_api_key())
    counters: Counter[str] = Counter()
    skipped: list[tuple[str, str]] = []
    now_ts = utc_now_ts()

    try:
        if via == "post":
            batches = [missing[i:i + batch_size] for i in range(0, len(missing), batch_size)]
            for bi, batch in enumerate(batches, start=1):
                log.info("[%d/%d] POST TID batch of %d", bi, len(batches), len(batch))
                payload = {
                    "TID": batch,
                    "columns": HYDRATE_COLUMNS,
                    "rounds": True,
                    "tables": HYDRATE_TABLES,
                    "players": HYDRATE_PLAYERS,
                }
                try:
                    results = client.post_tournaments(payload)
                except DailyQuotaExhaustedError:
                    raise
                except Exception as exc:
                    log.warning("POST TID batch failed (%s); falling back to GET for %d TIDs",
                                type(exc).__name__, len(batch))
                    results = []
                    for tid in batch:
                        _hydrate_get(client, tid, now_ts=now_ts, counters=counters, skipped=skipped)
                    continue
                by_tid = {}
                for item in results:
                    if not isinstance(item, dict):
                        continue
                    key = item.get("TID") or item.get("tid")
                    if key:
                        by_tid[str(key)] = item
                for tid in batch:
                    item = by_tid.get(tid)
                    if item is None or not _hydrate_payload_ok(item):
                        counters["post_fallback_get"] += 1
                        _hydrate_get(client, tid, now_ts=now_ts, counters=counters, skipped=skipped)
                        continue
                    reason = _in_progress_reason(item, now_ts=now_ts)
                    if reason is not None:
                        counters["skipped_in_progress"] += 1
                        skipped.append((tid, reason))
                        log.info("Skipping %s (POST): %s", tid, reason)
                        continue
                    _write_json_gz_atomic(item, _cache_path(tid))
                    counters["cached"] += 1
                if bi % 10 == 0 or bi == len(batches):
                    log.info("  progress: cached=%d skipped=%d fallback=%d",
                             counters["cached"], counters["skipped_in_progress"], counters["post_fallback_get"])
        else:
            for tid in missing:
                _hydrate_get(client, tid, now_ts=now_ts, counters=counters, skipped=skipped)
                if counters["cached"] % 50 == 0 and counters["cached"]:
                    log.info("  progress: cached=%d", counters["cached"])
    except DailyQuotaExhaustedError as exc:
        log.error("%s Hydration checkpointed; resume later with `hydrate`.", exc)
        client.close()
        return 2

    http_calls = {"get": client.get_calls, "post": client.post_calls}
    client.close()
    result = {
        "manifest_tournaments": len(all_tids),
        "already_cached_at_start": already_cached_at_start,
        "missing_at_start": len(missing_all),
        "processed_this_run_request": len(missing),
        "cached_this_run": counters["cached"],
        "skipped_in_progress_or_future": counters["skipped_in_progress"],
        "failed_404": counters["failed_404"],
        "post_fallback_get": counters["post_fallback_get"],
        "skipped_examples": [{"tid": t, "reason": r} for t, r in skipped[:20]],
        "http_calls": http_calls,
        "via": via,
    }
    print(json.dumps(result, indent=2))
    return 0


# ---------------------------------------------------------------------------
# build-dataset
# ---------------------------------------------------------------------------


def cmd_build_dataset(args: argparse.Namespace) -> int:
    ensure_dirs()
    summary = build_dataset(max_files=args.max_files)
    print(json.dumps(summary, indent=2, sort_keys=True))

    failures: list[str] = []
    sd = summary.get("seat_distribution") or {}
    res = summary.get("resolution") or {}
    n_pods = int(sd.get("n_pods", 0))
    if n_pods == 0:
        failures.append("No valid 4-player Swiss pods to verify seat distribution")
    else:
        s1 = float(sd.get("seat_1_win_rate", 0.0))
        s4 = float(sd.get("seat_4_win_rate", 0.0))
        draw = float(sd.get("draw_rate", 0.0))
        psum = float(sd.get("probability_sum", 0.0))
        if not (s1 > s4):
            failures.append(f"Seat 1 win rate ({s1:.4f}) must exceed Seat 4 ({s4:.4f})")
        if not (draw > 0):
            failures.append("Draw rate must be non-zero")
        if abs(psum - 1.0) > 1e-4:
            failures.append(f"Outcome probabilities must sum to 1.0 (got {psum:.6f})")
    deck_obj_total = int(res.get("deck_obj_resolved_occurrences", 0)) + int(res.get("deck_obj_unresolved_occurrences", 0))
    if deck_obj_total == 0:
        failures.append("No deckObj card occurrences found to verify card resolution rate")
    elif float(res.get("deck_obj_resolution_rate", 0.0)) <= 0.995:
        failures.append(
            f"deckObj resolution rate {res.get('deck_obj_resolution_rate', 0.0):.4%} must be > 99.5%"
        )
    ext_total = int(res.get("external_url_resolved_occurrences", 0)) + int(res.get("external_url_unresolved_occurrences", 0))
    if ext_total > 0 and float(res.get("external_url_resolution_rate", 0.0)) <= 0.995:
        failures.append(
            f"external_url resolution rate {res.get('external_url_resolution_rate', 0.0):.4%} must be > 99.5%"
        )
    if failures and not args.no_assert:
        log.error("SANITY REPORT FAILED:")
        for f in failures:
            log.error("  - %s", f)
        return 1
    if failures:
        log.warning("Sanity checks failed but --no-assert set: %s", "; ".join(failures))
    else:
        log.info("Sanity report passed: %d valid 4p Swiss pods, deckObj resolution %.4f%%",
                 n_pods, 100.0 * float(res.get("deck_obj_resolution_rate", 0.0)))
    return 0


# ---------------------------------------------------------------------------
# fetch-decklists (external pre-Scrollrack Moxfield/Archidekt decklists)
# ---------------------------------------------------------------------------


def cmd_fetch_decklists(args: argparse.Namespace) -> int:
    from .decklists import (
        build_decklist_index,
        build_fetch_jobs_from_processed,
        fetch_pod_decklists,
    )
    if not (PROCESSED_DIR / "entries.parquet").exists():
        log.error("Processed tables missing; run `build-dataset` first so entries/pods exist")
        return 1
    jobs, meta = build_fetch_jobs_from_processed(
        processed_dir=PROCESSED_DIR,
        pre_scrollrack_only=not bool(getattr(args, "all_eras", False)),
    )
    log.info("Decklist fetch jobs: %s", meta)
    stats = asyncio.run(fetch_pod_decklists(
        jobs,
        concurrency=int(args.concurrency),
        max_rate=float(getattr(args, "rate", 10.0)),
        limit_pods=getattr(args, "limit", None),
    ))
    idx = build_decklist_index()
    status_counts = {}
    if idx.height:
        for r in idx.group_by("status").agg(pl.len().alias("n")).iter_rows(named=True):
            status_counts[str(r["status"])] = int(r["n"])
    result = {
        "job_meta": meta,
        "fetch_stats": stats,
        "index_rows": int(idx.height),
        "index_status_counts": status_counts,
        "index_path": str(__import__("src.ingest_topdeck.decklists", fromlist=["DECKLIST_INDEX_PATH"]).DECKLIST_INDEX_PATH),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


# ---------------------------------------------------------------------------
# recreate (one-command resumable pipeline)
# ---------------------------------------------------------------------------


def cmd_recreate(args: argparse.Namespace) -> int:
    """One-command resumable rebuild: sync-scryfall -> discover -> hydrate -> build.

    Uses the same historical discovery scheme as the committed results:
    91-day windows for the pre-Scrollrack era and 14-day windows thereafter.
    Every phase is checkpointed/idempotent, so an interrupted or repeated run
    resumes with no lost work and zero re-fetches for already cached TIDs.
    """
    start_d = _parse_iso_date(args.start_date)
    end_d = _parse_iso_date(args.end_date)
    if start_d < MIN_START_DATE:
        raise SystemExit(f"--start-date must be >= {MIN_START_DATE.isoformat()}")
    if end_d < start_d:
        raise SystemExit("--end-date must be >= --start-date")

    log.info("recreate [1/6]: sync Scryfall oracle cards")
    rc = cmd_sync_scryfall(argparse.Namespace(force=False))
    if rc:
        return rc

    log.info("recreate [2/6]: discover tournaments")
    if start_d < SCROLLRACK_ERA_START_DATE:
        pre_end = min(end_d, SCROLLRACK_ERA_START_DATE - timedelta(days=1))
        rc = cmd_discover(argparse.Namespace(
            start_date=start_d.isoformat(),
            end_date=pre_end.isoformat(),
            min_players=args.min_players,
            window_days=91,
        ))
        if rc:
            return rc
    if end_d >= SCROLLRACK_ERA_START_DATE:
        post_start = max(start_d, SCROLLRACK_ERA_START_DATE)
        rc = cmd_discover(argparse.Namespace(
            start_date=post_start.isoformat(),
            end_date=end_d.isoformat(),
            min_players=args.min_players,
            window_days=14,
        ))
        if rc:
            return rc

    log.info("recreate [3/6]: hydrate missing tournament payloads")
    rc = cmd_hydrate(argparse.Namespace(via=args.via, batch_size=args.batch_size, limit=None))
    if rc:
        return rc

    # fetch-decklists needs processed entries/pods; build a preliminary dataset if absent.
    if not all((PROCESSED_DIR / f"{n}.parquet").exists() for n in ("entries", "pods", "pod_seats", "tournaments")):
        log.info("recreate [4/6]: preliminary build to enumerate external decklist URLs")
        rc = cmd_build_dataset(argparse.Namespace(max_files=None, no_assert=True))
        if rc:
            return rc
    else:
        log.info("recreate [4/6]: processed tables already present; skipping preliminary build")

    log.info("recreate [5/6]: fetch/cache external pre-Scrollrack decklists (Moxfield/Archidekt)")
    rc = cmd_fetch_decklists(argparse.Namespace(
        concurrency=getattr(args, "decklist_concurrency", 12),
        rate=getattr(args, "decklist_rate", 10.0), limit=None, all_eras=False
    ))
    if rc:
        return rc

    log.info("recreate [6/6]: build final normalized Parquet dataset")
    return cmd_build_dataset(argparse.Namespace(max_files=None, no_assert=False))


# ---------------------------------------------------------------------------
# status (convenience)
# ---------------------------------------------------------------------------


def cmd_status(args: argparse.Namespace) -> int:
    manifest_df = _read_parquet(MANIFEST_PATH, MANIFEST_SCHEMA)
    windows_df = _read_parquet(WINDOWS_PATH, WINDOWS_SCHEMA)
    cached = list(TOURNAMENTS_DIR.glob("*.json.gz")) if TOURNAMENTS_DIR.exists() else []
    info = {
        "manifest_tournaments": manifest_df.height,
        "completed_windows": windows_df.height,
        "cached_payloads": len(cached),
        "processed_tables": {},
    }
    for name in ["tournaments", "entries", "deck_cards", "pods", "pod_seats", "unresolved_cards"]:
        p = PROCESSED_DIR / f"{name}.parquet"
        if p.exists():
            info["processed_tables"][name] = pl.read_parquet(p).height
    print(json.dumps(info, indent=2))
    return 0


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.ingest_topdeck.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("smoke-test", help="Run Step 0 live API/schema verification")
    p.add_argument("--min-players", type=int, default=16)
    p.set_defaults(func=cmd_smoke_test)

    p = sub.add_parser("sync-scryfall", help="Download/update Scryfall Oracle Cards bulk data")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_sync_scryfall)

    p = sub.add_parser("discover", help="Discover tournaments into manifest.parquet")
    p.add_argument("--start-date", default=MIN_START_DATE.isoformat(),
                   help="inclusive start date (default 2022-01-01; pre-Scrollrack history included)")
    p.add_argument("--end-date", default=datetime.now(timezone.utc).date().isoformat())
    p.add_argument("--min-players", type=int, default=16)
    p.add_argument("--window-days", type=int, default=14,
                   help="discovery window size in days (14 default; larger windows reduce POST calls)")
    p.set_defaults(func=cmd_discover)

    p = sub.add_parser("hydrate", help="Download missing raw tournament payloads")
    p.add_argument("--via", choices=["auto", "post", "get"], default="auto",
                   help="auto = batched POST TID mode with GET fallback (faster + full stats)")
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_hydrate)

    p = sub.add_parser("build-dataset", help="Parse cached payloads into processed Parquet tables")
    p.add_argument("--max-files", type=int, default=None)
    p.add_argument("--no-assert", action="store_true")
    p.set_defaults(func=cmd_build_dataset)

    p = sub.add_parser("fetch-decklists", help="Fetch/cache external Moxfield/Archidekt decklists for pre-Scrollrack pods")
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--rate", type=float, default=10.0, help="global max requests/second pacing")
    p.add_argument("--limit", type=int, default=None, help="limit number of pods processed this run")
    p.add_argument("--all-eras", action="store_true", help="include post-Scrollrack entries too (default: pre-Scrollrack only)")
    p.set_defaults(func=cmd_fetch_decklists)

    p = sub.add_parser("recreate", help="One-command resumable full rebuild (scryfall -> discover -> hydrate -> build -> decklists -> final build)")
    p.add_argument("--start-date", default=MIN_START_DATE.isoformat())
    p.add_argument("--end-date", default=datetime.now(timezone.utc).date().isoformat())
    p.add_argument("--min-players", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--via", choices=["auto", "post", "get"], default="auto")
    p.add_argument("--decklist-concurrency", type=int, default=12)
    p.add_argument("--decklist-rate", type=float, default=10.0)
    p.set_defaults(func=cmd_recreate)

    p = sub.add_parser("status", help="Show ingestion progress")
    p.set_defaults(func=cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    logging.Formatter.converter = time.gmtime
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
