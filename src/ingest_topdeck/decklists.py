"""External pre-Scrollrack decklist fetcher and compact cache.

Supported providers:
- moxfield:  GET https://api2.moxfield.com/v3/decks/all/{deck_id}
- archidekt: GET https://archidekt.com/api/decks/{deck_id}/

Decklists are cached as compact normalized records at
``data/raw/decklists/{provider}/{deck_id}.json.gz`` (never the huge raw
provider JSON) and summarized in ``data/raw/decklists/index.parquet``.
Unretrievable decks are cached with a non-ok status to avoid refetching.

For modeling, only pods where all four seats have a valid retrieved decklist
survive (Stage 0 keeps ``all_4_decks_valid`` pods).
"""

from __future__ import annotations

import asyncio
import gzip
import json
import logging
import os
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import polars as pl

from . import DATA_DIR, PROCESSED_DIR, RAW_DIR, SCROLLRACK_ERA_START_TS, USER_AGENT

log = logging.getLogger(__name__)

DECKLIST_RAW_DIR = RAW_DIR / "decklists"
DECKLIST_INDEX_PATH = DECKLIST_RAW_DIR / "index.parquet"
SUPPORTED_PROVIDERS = ("moxfield", "archidekt")

_MOXFIELD_RE = re.compile(r"moxfield\.com/decks/([A-Za-z0-9_-]+)", re.IGNORECASE)
_ARCHIDEKT_RE = re.compile(r"archidekt\.com/decks/(\d+)", re.IGNORECASE)
_MANABOX_RE = re.compile(r"manabox\.app/decks/([A-Za-z0-9_-]+)", re.IGNORECASE)

_RATE_LIMIT_EVENTS: Counter[str] = Counter()


class AsyncPacer:
    """Global minimum-interval pacer shared across workers."""

    def __init__(self, rate_per_second: float) -> None:
        self.interval = 1.0 / rate_per_second if rate_per_second and rate_per_second > 0 else 0.0
        self._lock = asyncio.Lock()
        self._next_time = 0.0

    async def wait(self) -> None:
        if self.interval <= 0:
            return
        loop = asyncio.get_running_loop()
        async with self._lock:
            now = loop.time()
            target = max(now, self._next_time)
            self._next_time = target + self.interval
        delay = target - loop.time()
        if delay > 0:
            await asyncio.sleep(delay)
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) edh-card-ranking-research/1.0",
    "Accept": "application/json, */*",
}


def parse_provider_url(url: str | None) -> tuple[str, str] | None:
    """Extract (provider, deck_id) from a raw decklist URL, or None if unsupported."""
    if not url:
        return None
    u = str(url).strip()
    if not u:
        return None
    m = _MOXFIELD_RE.search(u)
    if m:
        return "moxfield", m.group(1)
    m = _ARCHIDEKT_RE.search(u)
    if m:
        return "archidekt", m.group(1)
    # Manabox recognized as a provider but currently unsupported (web app only).
    return None


def _moxfield_compact(j: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    # v2 returns direct boards {"commanders": {...}, "mainboard": {...}, ...};
    # v3 nests them under {"boards": {"mainboard": {"cards": {...}}}}.
    if isinstance(j.get("boards"), dict):
        boards = j["boards"]
    else:
        boards = {
            name: {"cards": j.get(name)}
            for name in ("commanders", "mainboard", "companions")
            if j.get(name) is not None
        }

    def board_cards(name: str) -> list[dict[str, Any]]:
        board = boards.get(name) or {}
        cards = board.get("cards") if isinstance(board, dict) else None
        out: list[dict[str, Any]] = []
        if isinstance(cards, dict):
            for entry in cards.values():
                if not isinstance(entry, dict):
                    continue
                card = entry.get("card") or {}
                nm = card.get("name") if isinstance(card, dict) else None
                if not nm:
                    continue
                qty = entry.get("quantity") or 1
                try:
                    qty = int(qty)
                except (TypeError, ValueError):
                    qty = 1
                out.append({"name": str(nm), "qty": qty})
        elif isinstance(cards, list):
            for entry in cards:
                if not isinstance(entry, dict):
                    continue
                card = entry.get("card") or {}
                nm = card.get("name") if isinstance(card, dict) else entry.get("name")
                if not nm:
                    continue
                qty = entry.get("quantity") or 1
                out.append({"name": str(nm), "qty": int(qty)})
        return out

    commanders = board_cards("commanders")
    mainboard = board_cards("mainboard")
    companions = board_cards("companions")
    # Companion rules: companion card is part of the 100-card deck but Moxfield
    # may place it on its own board; include only if needed to reach 100.
    if companions:
        total_without = sum(c["qty"] for c in commanders) + sum(c["qty"] for c in mainboard)
        total_with = total_without + sum(c["qty"] for c in companions)
        if total_without != 100 and total_with == 100:
            mainboard.extend(companions)
    return commanders, mainboard, companions


def _archidekt_compact(j: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cats_meta = j.get("categories") or []
    excluded: set[str] = set()
    companion_cats: set[str] = set()
    for c in cats_meta:
        if not isinstance(c, dict):
            continue
        nm = str(c.get("name") or "")
        low = nm.lower()
        if c.get("includedInDeck") is False:
            excluded.add(low)
        if low in {"sideboard", "side board", "maybeboard"}:
            excluded.add(low)
        if "companion" in low:
            companion_cats.add(low)

    commanders: list[dict[str, Any]] = []
    mainboard: list[dict[str, Any]] = []
    companions: list[dict[str, Any]] = []
    for item in j.get("cards") or []:
        if not isinstance(item, dict):
            continue
        if item.get("deletedAt"):
            continue
        cats = {str(c).lower() for c in (item.get("categories") or [])}
        if cats & excluded:
            continue
        card = item.get("card") or {}
        oracle_card = card.get("oracleCard") if isinstance(card, dict) else None
        nm = None
        if isinstance(oracle_card, dict):
            nm = oracle_card.get("name")
        if not nm and isinstance(card, dict):
            nm = card.get("displayName") or card.get("name")
        if not nm:
            continue
        qty = item.get("quantity") or 1
        try:
            qty = int(qty)
        except (TypeError, ValueError):
            qty = 1
        entry = {"name": str(nm), "qty": qty}
        if "commander" in cats:
            commanders.append(entry)
        elif item.get("companion") or (cats & companion_cats):
            companions.append(entry)
        else:
            mainboard.append(entry)
    if companions:
        total_without = sum(c["qty"] for c in commanders) + sum(c["qty"] for c in mainboard)
        total_with = total_without + sum(c["qty"] for c in companions)
        if total_without != 100 and total_with == 100:
            mainboard.extend(companions)
    return commanders, mainboard


def _safe_filename(deck_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", deck_id)


def cache_path(provider: str, deck_id: str) -> Path:
    return DECKLIST_RAW_DIR / provider / f"{_safe_filename(deck_id)}.json.gz"


def write_record_atomic(record: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=1) as fh:
        json.dump(record, fh, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def read_record(path: Path) -> dict[str, Any] | None:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


async def _fetch_one(
    client: httpx.AsyncClient,
    provider: str,
    deck_id: str,
    *,
    max_attempts: int = 4,
    pacer: AsyncPacer | None = None,
) -> dict[str, Any]:
    """Fetch and compact one deck. Returns a record; status may be ok/unavailable."""
    if provider == "moxfield":
        url = f"https://api.moxfield.com/v2/decks/all/{deck_id}"
    elif provider == "archidekt":
        url = f"https://archidekt.com/api/decks/{deck_id}/"
    else:
        return {"provider": provider, "deck_id": deck_id, "status": "unsupported",
                "fetched_at_ts": int(time.time()), "commanders": [], "mainboard": []}

    last_status = None
    for attempt in range(1, max_attempts + 1):
        try:
            if pacer is not None:
                await pacer.wait()
            resp = await client.get(url)
        except httpx.HTTPError as exc:
            last_status = type(exc).__name__
            if attempt < max_attempts:
                await asyncio.sleep(min(30.0, 1.5 * (2 ** (attempt - 1))) + random.random())
            continue
        code = resp.status_code
        last_status = code
        if code == 200:
            try:
                j = resp.json()
            except ValueError:
                last_status = "invalid_json"
                if attempt < max_attempts:
                    await asyncio.sleep(2.0 * attempt)
                continue
            ts = int(time.time())
            if provider == "moxfield":
                commanders, mainboard, companions = _moxfield_compact(j)
                deck_name = j.get("name")
                visibility = j.get("visibility")
            else:
                commanders, mainboard = _archidekt_compact(j)
                companions = []
                deck_name = j.get("name")
                visibility = "private" if j.get("private") else "public"
            if not commanders or not mainboard:
                status = "empty"
            else:
                status = "ok"
            return {
                "provider": provider,
                "deck_id": deck_id,
                "status": status,
                "deck_name": str(deck_name) if deck_name is not None else None,
                "visibility": visibility,
                "fetched_at_ts": ts,
                "commanders": commanders,
                "mainboard": mainboard,
                "companions_extra": companions,
            }
        if code in (404, 410):
            return {"provider": provider, "deck_id": deck_id, "status": "not_found",
                    "http_status": code, "fetched_at_ts": int(time.time()),
                    "commanders": [], "mainboard": []}
        if code in (401, 403):
            return {"provider": provider, "deck_id": deck_id, "status": "forbidden",
                    "http_status": code, "fetched_at_ts": int(time.time()),
                    "commanders": [], "mainboard": []}
        if code == 429 or 500 <= code < 600:
            if code == 429:
                _RATE_LIMIT_EVENTS["429"] += 1
                if _RATE_LIMIT_EVENTS["429"] <= 10:
                    log.warning("Moxfield/Archidekt 429 for %s/%s (attempt %d)", provider, deck_id, attempt)
            # Respect Retry-After when present; exponential backoff otherwise.
            ra = resp.headers.get("Retry-After")
            delay = None
            if ra:
                try:
                    delay = float(ra)
                except ValueError:
                    delay = None
            if delay is None:
                delay = min(60.0, 2.0 * (2 ** (attempt - 1)))
            if attempt < max_attempts:
                await asyncio.sleep(delay + random.random())
            continue
        # Other 4xx: permanent failure.
        return {"provider": provider, "deck_id": deck_id, "status": f"http_{code}",
                "http_status": code, "fetched_at_ts": int(time.time()),
                "commanders": [], "mainboard": []}
    return {"provider": provider, "deck_id": deck_id, "status": "transient_error",
            "error": str(last_status), "fetched_at_ts": int(time.time()),
            "commanders": [], "mainboard": []}


@dataclass
class PodFetchJob:
    pod_id: str
    seats: list[tuple[str, str]]  # [(provider, deck_id), ...] length 4


def _load_cached_status(provider: str, deck_id: str) -> dict[str, Any] | None:
    p = cache_path(provider, deck_id)
    if not p.exists():
        return None
    return read_record(p)


async def fetch_pod_decklists(
    jobs: list[PodFetchJob],
    *,
    concurrency: int = 24,
    max_rate: float = 25.0,
    limit_pods: int | None = None,
) -> dict[str, Any]:
    """Fetch decklists pod-by-pod (stop a pod at first unavailable deck), caching compact records."""
    DECKLIST_RAW_DIR.mkdir(parents=True, exist_ok=True)
    if limit_pods is not None:
        jobs = jobs[: max(0, int(limit_pods))]
    queue: asyncio.Queue[PodFetchJob] = asyncio.Queue()
    for j in jobs:
        queue.put_nowait(j)

    _RATE_LIMIT_EVENTS.clear()
    stats: Counter[str] = Counter()
    stats["pods_targeted"] = len(jobs)
    pod_status_counts: Counter[str] = Counter()
    deck_fetch_counts: Counter[str] = Counter()
    lock = asyncio.Lock()
    start = time.time()

    limits = httpx.Limits(max_connections=max(4, concurrency * 2), max_keepalive_connections=concurrency * 2)
    timeout = httpx.Timeout(60.0)
    pacer = AsyncPacer(max_rate)
    async with httpx.AsyncClient(headers=_HEADERS, limits=limits, timeout=timeout, follow_redirects=True) as client:
        async def worker(wid: int) -> None:
            while True:
                try:
                    job = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                all_ok = True
                for provider, deck_id in job.seats:
                    cached = _load_cached_status(provider, deck_id)
                    if cached is not None:
                        async with lock:
                            stats["deck_cache_hits"] += 1
                        if cached.get("status") != "ok":
                            all_ok = False
                            pod_status_counts["failed_cached"] += 1
                            break
                        continue
                    record = await _fetch_one(client, provider, deck_id, pacer=pacer)
                    # Only cache permanent outcomes (ok or unavailable); retry transient later.
                    if record.get("status") in {"ok", "not_found", "forbidden", "empty"} or str(record.get("status", "")).startswith("http_"):
                        write_record_atomic(record, cache_path(provider, deck_id))
                        async with lock:
                            stats["deck_fetched"] += 1
                            deck_fetch_counts[record.get("status", "?")] += 1
                    else:
                        async with lock:
                            stats["deck_transient_fail"] += 1
                        all_ok = False
                        pod_status_counts["transient_fail"] += 1
                        break
                    if record.get("status") != "ok":
                        all_ok = False
                        pod_status_counts["failed_fetched"] += 1
                        break
                if all_ok:
                    pod_status_counts["all_ok"] += 1
                queue.task_done()
                async with lock:
                    done = sum(pod_status_counts.values())
                    if done % 100 == 0:
                        elapsed = time.time() - start
                        log.info("fetch progress: pods=%d/%d fetched_decks=%d cache_hits=%d 429s=%d status=%s elapsed=%.0fs",
                                 done, len(jobs), stats.get("deck_fetched", 0), stats.get("deck_cache_hits", 0),
                                 _RATE_LIMIT_EVENTS["429"], dict(pod_status_counts), elapsed)

        workers = [asyncio.create_task(worker(i)) for i in range(max(1, concurrency))]
        await asyncio.gather(*workers)

    stats["rate_limit_429_events"] = int(_RATE_LIMIT_EVENTS["429"])
    stats["pod_statuses"] = dict(pod_status_counters) if False else dict(pod_status_counts)
    stats["deck_statuses"] = dict(deck_fetch_counts)
    stats["elapsed_seconds"] = round(time.time() - start, 1)
    return dict(stats)


def build_decklist_index(decklist_dir: Path = DECKLIST_RAW_DIR) -> pl.DataFrame:
    """Scan compact cache files and write data/raw/decklists/index.parquet."""
    rows: list[dict[str, Any]] = []
    if decklist_dir.exists():
        for provider_dir in sorted(decklist_dir.iterdir()):
            if not provider_dir.is_dir():
                continue
            for fp in sorted(provider_dir.glob("*.json.gz")):
                rec = read_record(fp)
                if not rec:
                    continue
                commanders = rec.get("commanders") or []
                mainboard = rec.get("mainboard") or []
                rows.append({
                    "provider": str(rec.get("provider") or provider_dir.name),
                    "deck_id": str(rec.get("deck_id") or fp.name.removesuffix(".json.gz")),
                    "status": str(rec.get("status") or "unknown"),
                    "deck_name": rec.get("deck_name"),
                    "visibility": rec.get("visibility"),
                    "fetched_at_ts": int(rec.get("fetched_at_ts") or 0),
                    "n_commanders": int(sum(int(c.get("qty", 1)) for c in commanders)),
                    "n_mainboard": int(sum(int(c.get("qty", 1)) for c in mainboard)),
                    "commanders_json": json.dumps(commanders, ensure_ascii=False, separators=(",", ":")),
                    "mainboard_json": json.dumps(mainboard, ensure_ascii=False, separators=(",", ":")),
                })
    schema = {
        "provider": pl.Utf8, "deck_id": pl.Utf8, "status": pl.Utf8,
        "deck_name": pl.Utf8, "visibility": pl.Utf8, "fetched_at_ts": pl.Int64,
        "n_commanders": pl.Int32, "n_mainboard": pl.Int32,
        "commanders_json": pl.Utf8, "mainboard_json": pl.Utf8,
    }
    df = pl.DataFrame(rows, schema=schema, strict=False) if rows else pl.DataFrame(schema=schema)
    decklist_dir.mkdir(parents=True, exist_ok=True)
    tmp = DECKLIST_INDEX_PATH.with_suffix(".parquet.tmp")
    df.write_parquet(tmp, compression="zstd")
    os.replace(tmp, DECKLIST_INDEX_PATH)
    return df


def load_external_deck_index(
    *, index_path: Path | None = None, rebuild_if_missing: bool = True
) -> dict[tuple[str, str], dict[str, Any]]:
    """Load index.parquet into a dict keyed by (provider, deck_id)."""
    path = index_path or DECKLIST_INDEX_PATH
    if not path.exists():
        if not rebuild_if_missing or not DECKLIST_RAW_DIR.exists():
            return {}
        build_decklist_index()
    if not path.exists():
        return {}
    df = pl.read_parquet(path)
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for r in df.iter_rows(named=True):
        key = (str(r["provider"]), str(r["deck_id"]))
        if r["status"] != "ok":
            out[key] = {"status": r["status"]}
            continue
        try:
            commanders = json.loads(r["commanders_json"] or "[]")
            mainboard = json.loads(r["mainboard_json"] or "[]")
        except json.JSONDecodeError:
            continue
        out[key] = {"status": "ok", "commanders": commanders, "mainboard": mainboard}
    return out


def build_fetch_jobs_from_processed(
    *,
    processed_dir: Path = PROCESSED_DIR,
    pre_scrollrack_only: bool = True,
) -> tuple[list[PodFetchJob], dict[str, Any]]:
    """Build pod-wise fetch jobs for 4p pods where all 4 seats have supported provider URLs."""
    t = pl.read_parquet(processed_dir / "tournaments.parquet")
    e = pl.read_parquet(processed_dir / "entries.parquet")
    p = pl.read_parquet(processed_dir / "pods.parquet")
    ps = pl.read_parquet(processed_dir / "pod_seats.parquet")

    if pre_scrollrack_only:
        pre_tids = set(t.filter(pl.col("start_ts") < SCROLLRACK_ERA_START_TS)["tid"].to_list())
    else:
        pre_tids = set(t["tid"].to_list())

    pods_4p = p.filter(pl.col("is_valid_4p_pod") & pl.col("tid").is_in(pre_tids))
    seats = ps.filter(pl.col("pod_id").is_in(pods_4p["pod_id"].to_list()))
    urls = e.filter(pl.col("tid").is_in(pre_tids) & pl.col("raw_decklist_url").is_not_null()).select(
        ["tid", "pilot_id", "raw_decklist_url"]
    )
    seats = seats.join(pods_4p.select(["pod_id", "tid"]), on="pod_id", how="left").join(
        urls, on=["tid", "pilot_id"], how="left"
    )
    refs = [parse_provider_url(u) for u in seats["raw_decklist_url"].to_list()]
    seats = seats.with_columns(
        pl.Series("provider", [r[0] if r else None for r in refs]),
        pl.Series("provider_deck_id", [r[1] if r else None for r in refs]),
    )
    grouped = seats.group_by("pod_id").agg(
        pl.len().alias("n"),
        (pl.col("provider").is_in(list(SUPPORTED_PROVIDERS))).all().alias("all_supported"),
        pl.col("provider_deck_id").null_count().alias("n_null"),
        pl.col("provider").alias("providers"),
        pl.col("provider_deck_id").alias("deck_ids"),
    )
    eligible = grouped.filter(
        (pl.col("n") == 4) & pl.col("all_supported") & (pl.col("n_null") == 0)
    )
    jobs: list[PodFetchJob] = []
    for r in eligible.iter_rows(named=True):
        seats_list = list(zip(r["providers"], r["deck_ids"]))
        jobs.append(PodFetchJob(pod_id=str(r["pod_id"]), seats=[(str(a), str(b)) for a, b in seats_list]))
    meta = {
        "pre_scrollrack_only": pre_scrollrack_only,
        "pods_total_4p": int(pods_4p.height),
        "eligible_pods": len(jobs),
        "unique_decks": len({s for j in jobs for s in j.seats}),
        "urls_with_supported_provider": int(seats.filter(pl.col("provider").is_in(list(SUPPORTED_PROVIDERS))).height),
    }
    return jobs, meta
