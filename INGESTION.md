# Task: Build Resumable TopDeck.gg v2 EDH Pod & Decklist Ingestion Pipeline (2022-Present, Pre/Post-Scrollrack)

Build a deterministic, rate-limited, resumable Python ingestion pipeline that downloads 4-player Commander (`EDH`) tournament data from TopDeck.gg API v2 across the **full available history (2022-01-01 -> present)**, normalizes all cards against Scryfall's canonical `Oracle Cards` bulk dataset, and outputs clean Parquet tables ready for 4-player pod Plackett-Luce / Factorization Machine modeling. The data spans two decklist eras: **pre-Scrollrack** (`start_ts < 2025-06-15`, native `deckObj` is null and decklists are external URLs, which `fetch-decklists` retrieves from supported providers and normalizes to the same schema) and the **Scrollrack structured `deckObj` era** (`start_ts >= 2025-06-15`).

---

## 1. Environment & Stack Constraints

- **Scope Constraint:** Ingest tournaments from `2022-01-01T00:00:00Z` (`1640995200`; earliest observed TopDeck EDH events are 2022-08) through the present. The Scrollrack structured `deckObj` era starts at `2025-06-15T00:00:00Z` (`1749945600`). Pre-Scrollrack events have the same normalized schemas; their native `deckObj` is null and decklists are external URLs. The `fetch-decklists` phase retrieves supported providers (**Moxfield**, **Archidekt** — covering ~99.5% of pre-era URLs) into a compact cache, resolves card names to Scryfall `oracle_id`s, and marks successfully parsed lists as `deck_source = "external_url"`. Entries that remain URL-only/unavailable stay `unresolved_or_url` with `raw_decklist_url` populated. **Only pods where all four decks resolve to valid 100-card singleton lists enter modeling (Stage 0 `all_4_decks_valid`)**; all entries/pod seats are still retained in processed tables so pod outcomes are never lost.
- **API Key:** Load `TOPDECKGG_API_KEY` from `.env` at the repo root (use `python-dotenv`). Never log, print, or commit the key.
- **Python Libraries:** `httpx` (with persistent connection pooling), `polars`, `pyarrow`, `pydantic` (optional for payload validation), `python-dotenv`, `tenacity` (or custom backoff).
- **Directory Structure:**
  - `src/ingest_topdeck/` (`__init__.py`, `client.py`, `scryfall.py`, `parser.py`, `cli.py`)
  - `data/raw/scryfall/` (cached Scryfall `oracle_cards.json`)
  - `data/raw/topdeck/manifest.parquet` (discovered tournament IDs + metadata)
  - `data/raw/topdeck/tournaments/{TID}.json.gz` (immutable raw per-tournament payloads)
  - `data/raw/decklists/{moxfield,archidekt}/{deck_id}.json.gz` (compact normalized external decklists: commanders/mainboard names+qty, status) and `data/raw/decklists/index.parquet`
  - `data/processed/` (`tournaments.parquet`, `entries.parquet`, `deck_cards.parquet`, `pods.parquet`, `pod_seats.parquet`, `unresolved_cards.parquet`)

---

## 1.5. Live-API Verification Notes (2026-12-23)

The pipeline was built and verified against the live TopDeck.gg v2 API and Scryfall on 2026-12-23. The following corrections to the original assumptions are now implemented in `src/ingest_topdeck/`:

- **Python/uv:** `pyproject.toml` pins `requires-python = ">=3.14"`; `uv sync` provisions CPython 3.14.6 and all dependencies. Run commands with `uv run python -m src.ingest_topdeck.cli ...`.
- **Scryfall bulk data shape changed:** `GET /bulk-data/oracle-cards` now returns a single bulk-data object with `jsonl_download_uri` (gzipped JSONL), not a `data[]` list with `download_uri`. `sync-scryfall` handles both shapes and caches a compact JSON array at `data/raw/scryfall/oracle_cards.json` plus `oracle_cards.meta.json` (cache schema version).
- **Earliest printing date required for legality:** Scryfall's `oracle_cards` file selects one printing per oracle id, and that printing's `released_at` can be a future reprint (e.g. *Mountain* resolved to `2027-04-09` while tournaments are in 2026). Using it directly falsely invalidated ~52% of valid decks. `sync-scryfall` now also streams `default_cards` and stores `first_released_at = min(released_at)` per `oracle_id`; validation uses that field.
- **`deckObj` card IDs are Scryfall `oracle_id`s:** `deckObj` entries look like `{"Commanders": {"Yuriko, the Tiger's Shadow": {"id": "a7043fbd-...", "count": 1}}, ...}`. The resolver uses `id` as the primary oracle-id hint and falls back to normalized name aliases. Resolution on the 60-day verification slice was 100.0% of deckObj card occurrences.
- **Live table status enum is `Completed` / `Active` / `Pending` / `Bye`** (not `Complete`/`Ongoing`/`Not Started`). The parser accepts `Completed` (and legacy `Complete`), skips `Byes` tables and non-completed tables.
- **Draw representation on pod tables:** a timed/intentional draw has `winner_id == "Draw"` and `winner == null` (the string `"Draw"` may also appear in legacy/1v1 bulk payloads). Completed tables with both `winner_id` and `winner` null are also draws. A table with `winner == "Unknown"` and `winner_id == null` (observed in 35 of 12,980 tables) is classified `ambiguous`.
- **Winner name whitespace:** `winner` can carry trailing spaces; name matching normalizes whitespace/case before unique-seat matching.
- **GET vs POST hydration:** `GET /v2/tournaments/{TID}` returns `data`, `standings`, `rounds` with `deckObj`/`decklist` and table `winner_id`, but its standings omit `wins/draws/losses/byes` and `data` omits `swissNum`/`topCut`. `POST /v2/tournaments` in TID mode (with `columns`, `rounds: true`, `tables`, `players: ["name","id","decklist"]`) returns flat `TID`/`tournamentName`/`startDate`/`swissNum`/`topCut` + standings including `wins`, `winsSwiss`, `winsBracket`, `draws`, `losses`, `byes`, `deckObj`, and rounds with deckObj in players. **Hydration default (`--via auto`) therefore uses batched `POST` TID mode** (batch size 50 default; 10/25/50/100 all verified; the full backfill used `--batch-size 100`) with automatic per-TID `GET` fallback, which is both faster than `GET` (5 RPM x batch 50/100 vs. 40 RPM) and supplies official W/D/L/B stats. `--via get` remains supported (W/D/L/B are then derived from completed round tables).
- **`last` bulk query can return future/scheduled events:** the smoke test selects a completed event with `startDate` in the past 14 days; discovery filters returned tournaments client-side to `window_start <= startDate < window_end`. The smoke test may need to try up to 5 candidates because casual events often have no submitted `deckObj`.
- **Discovery checkpointing:** discovered tournaments are upserted to `data/raw/topdeck/manifest.parquet` after every discovery window (default 14 days, configurable via `--window-days`; 91-day windows were used for the 2022-2025 pre-era backfill to reduce POST calls); completed window markers are stored in `data/raw/topdeck/discovery_windows.parquet` keyed by `(window_start_ts, window_end_ts, min_players)`.
- **In-progress guard:** skips future starts (`start_ts > now`) and tables with statuses `Active`, `Pending`, `Not Started`, `Ongoing`; also skips events started within 24h with no rounds. Manifest metadata (`swiss_rounds`, `top_cut`, `tournament_name`, `start_ts`) is used as a fallback when GET omits those fields.
- **Pre-Scrollrack payloads verified:** GET and POST TID mode have the same `data`/`standings`/`rounds`/`tables` structure and `Completed` statuses; POST TID mode still returns official `wins/draws/losses/byes` columns. In a 2024-06 sample, 3,062/4,761 standings with lists pointed at Moxfield URLs (plus Manabox/Archidekt/LigaMagic/topdeck.gg), 1,684 were null, and a handful were sectionless plaintext; `deckObj` was `null` for all. Draw tables use `winner_id: "Draw"`/`winner: "Draw"` or null. These normalize cleanly into `raw_decklist_url` (leading/trailing whitespace stripped).
- **External decklist providers (pre-Scrollrack):** `fetch-decklists` supports **Moxfield** (`GET https://api.moxfield.com/v2/decks/all/{id}`, ~391 KB/deck; v3 also supported by parser; boards `commanders`/`mainboard`/`companions`) and **Archidekt** (`GET https://archidekt.com/api/decks/{id}/`, cards with category names; excludes `Sideboard`, `Maybeboard`, `Tokens & Extras` and any `includedInDeck=false` category; commander category is `Commander`). Unsupported hosts (Manabox web app, mtggoldfish, tappedout, ligamagic, etc.) and unavailable decks (HTTP 404/410/403) are cached as non-ok statuses and excluded. Moxfield rate behavior: paced requests at ~10 req/s with concurrency 12 are near the sustainable quota; higher concurrency/bursts trigger HTTP 429 and retries, so default is concurrency 12 + global pacer 10 req/s (backoff on 429/5xx); fetcher defaults to concurrency 12 with a 10 req/s global pacer and Retry-After/429 exponential backoff and pod-wise early exit (stop fetching a pod at first missing deck). Moxfield v3 card objects expose `scryfall_id` (printing, not oracle) and `name`, so resolution uses normalized names via the Scryfall alias index. Archidekt exposes `card.oracleCard.name` (also name-based resolution).

### Verification Slice Results (2026-10-24 -> 2026-12-23, `min-players 32`)

- Discovered 234 tournaments in five 14-day windows; hydrated 234/234 with 0 GET calls (10 POST batches), then re-ran `hydrate` -> **0 HTTP calls** (idempotent).
- Parsed 11,581 entries (9,162 `deck_obj`, 2,419 `unresolved_or_url`), 9,162 valid 100-card singleton decks, 8,155 unique deck hashes, 12,980 completed pods (11,907 valid 4-player pods; 11,167 valid 4p Swiss non-ambiguous), 50,844 pod seats.
- Scrollrack/deckObj card resolution: **100.000%** (916,200 / 916,200 occurrences).
- Swiss valid 4-player pod outcomes: Seat 1 **21.92%**, Seat 2 **18.18%**, Seat 3 **14.58%**, Seat 4 **12.64%**, Draw **32.69%**; probabilities sum to 1.0000 (Seat 1 > Seat 4 monotonic). Draw frequency in this era is higher than the originally guessed 18-28%, confirmed independently by standings W/D/L (29.5% player-draw share).

### Post-Scrollrack Backfill Results (2025-06-15 -> 2026-12-23, `min-players 16`)

- Discovery: 40 x 14-day windows -> **7,954 tournaments** in `manifest.parquet` (excluded leagues/team events/future dates).
- Hydration: 7,954/7,954 payloads cached as `data/raw/topdeck/tournaments/{TID}.json.gz` (1.3 GB compressed) using 100-TID POST batches (75 batches; 0 GETs, 0 skips, 0 failures). Re-running `hydrate` -> 0 HTTP calls.
- Processed (`data/processed/`, 56 MB total): `tournaments` 7,954 rows; `entries` 217,475 rows (117,527 `deck_obj`, 99,948 `unresolved_or_url` — mostly events where no decklist was submitted); `deck_cards` 9,234,225 rows across 94,483 unique deck hashes; `pods` 204,167 rows; `pod_seats` 792,930 rows; `unresolved_cards` 0 rows.
- Valid decks: **117,506** (`deck_obj` validation pass rate 99.98%; the few rejections are genuinely illegal, e.g. cards released >14 days after the event).
- Card resolution: **100.000%** (11,752,701 / 11,752,701 occurrences).
- Pod outcomes (all 204,167 completed tables): 153,644 wins, 45,389 draws, 5,134 ambiguous (2.5%; mostly `winner: "Unknown"` / missing winner).
- Valid 4-player Swiss non-ambiguous pods (n=166,474): Seat 1 **23.76%**, Seat 2 **19.92%**, Seat 3 **16.75%**, Seat 4 **14.13%**, Draw **25.45%**; sum = 1.0000.
- Pilot IDs: `entries.pilot_id` and `pod_seats.pilot_id` are non-null for every row; 69,929 distinct pilots (20,059 appear in multiple tournaments; no null-ID guests required synthetic IDs in this backfill).

### Pre-Scrollrack Backfill Results (2022-01-01 -> 2025-06-14, `min-players 16`)

- Discovery: 14 x 91-day windows (`--window-days 91` to reduce POST calls) -> **3,424 tournaments** added; earliest observed event 2022-08-27. Manifest total: 11,378 tournaments; 59 completed window markers.
- Hydration: 3,424/3,424 cached via 35 POST TID batches of 100 (0 GETs, 0 skips/failures); raw cache total 11,378 `.json.gz` payloads (~1.3 GB compressed).
- Normalized entries: 104,611 -> `deck_obj` **614** (613 valid; these are 30 late-pre-era tournaments from 2025-05-31..2025-06-14 where TopDeck had already begun returning `deckObj`), `unresolved_or_url` **103,997** (pre-era decklists are mostly Moxfield/Archidekt/Manabox URLs or absent). `raw_decklist_url` is populated for **66,409** entries (top domains: `www.moxfield.com` 49,383, `moxfield.com` 16,226, `archidekt.com` 305, `manabox.app` 170, plus minor hosts); URLs are whitespace-stripped. Sectionless plaintext lists and missing decklists leave `raw_decklist_url = null`. No external scraping was performed.
- Pods: 105,158 completed tables, 98,971 valid 4-player pods, 91,193 valid 4p Swiss non-ambiguous pods. Outcomes: Seat 1 **24.24%**, Seat 2 **21.07%**, Seat 3 **18.71%**, Seat 4 **16.28%**, Draw **19.70%** (sum = 1.0000). Pre-era `all_4_decks_valid_pods` = 338 (only the 614 structured decks).
- Standardization: identical schemas and keys as the post-Scrollrack era; pre-era rows are identifiable by `tournaments.start_ts < 1749945600` (or `start_date < 2025-06-15`). All pre-era entries/pod seats/pods are retained even when `deck_hash` is null, so pilot and pod outcomes remain usable; card-level modeling uses the `deck_source = deck_obj` / valid-deck subset.

### Unified Dataset Results (2022-08-27 -> 2026-12-23, `min-players 16`)

- `data/raw/topdeck/tournaments/`: **11,378** payloads (~1.3 GB compressed); `manifest.parquet` 11,378 rows; `discovery_windows.parquet` 59 rows.
- `data/processed/` (**63 MB**): `tournaments` 11,378; `entries` 322,086 (118,141 `deck_obj`, 203,945 `unresolved_or_url`); `deck_cards` 9,284,730 across 94,995 unique deck hashes; `pods` 309,325; `pod_seats` 1,207,339; `unresolved_cards` 0.
- Valid 100-card singleton decks: **118,119**; all 11,814,101 deckObj card occurrences resolve to Scryfall oracle IDs (100.000%).
- Unified 4p Swiss non-ambiguous pod outcomes (n=257,667): Seat 1 **23.93%**, Seat 2 **20.32%**, Seat 3 **17.44%**, Seat 4 **14.89%**, Draw **23.42%**; sum = 1.0000.
- Re-running `hydrate` after the pre-era backfill makes **0 HTTP calls** (all 11,378 cached).

### External Decklist Backfill Snapshot (2026-12-23, in progress)

- Portable resumable archive: `archive/mtg-card-rank-resume-20261223.tar.gz` (sha256 in `.sha256`), containing TopDeck raw cache, Scryfall cache, compact decklist cache+index, processed tables, Stage 0 artifacts, and `RESUME.md`. See `RESUME.md` / `README.md` for restore and continue commands.
- `fetch-decklists` paused after visiting 16,400 / 56,758 eligible pre-Scrollrack 4p pods: **30,904 compact cache records** (27,291 Moxfield ok, 125 Archidekt ok, 3,424 not_found, 64 empty/other). Re-running `fetch-decklists --concurrency 12 --rate 10` skips all cached outcomes and resumes remaining ~14.5k URLs. Sustained Moxfield limit observed ~8–10 req/s (429s back off and do not lose work).
- `build-dataset` with the snapshot: 40,478 `external_url` entries -> 24,089 valid 100-card decks; `all_4_decks_valid` pods 109,951 (up from 100,285); valid entries 142,208; deck_cards rows 11,710,049; unresolved cards 2 (Alchemy `A-Teferi, Time Raveler`, `A-The One Ring`); resolution 99.99995%.
- Stage 0 after rebuild: 109,005 model pods (86,419 train / 22,586 val), 4p pre-Scrollrack pods included only when all four external decklists resolve valid.

---

## 2. Critical TopDeck.gg API v2 Contract & Quirks

- **Base URL:** `https://topdeck.gg/api`
- **Authentication Header (No `Bearer` Prefix):**
  TopDeck.gg expects the raw API key string directly in the `Authorization` header. Adding `"Bearer "` will cause authentication failure.
  ```python
  headers = {
      "Authorization": os.environ["TOPDECKGG_API_KEY"],  # CRITICAL: Raw key only!
      "Accept": "application/json",
      "Content-Type": "application/json",
      "User-Agent": "edh-card-ranking-research/1.0",
  }
  ```
- **Strict Dual-Bucket Rate Limiting:**
  1. `POST /v2/tournaments`: Rate limit is **5 requests / minute** (shared across the `POST` tier). Enforce a strict minimum interval of **13.0 seconds between `POST` calls** ($\approx 4.6\text{ RPM}$), concurrency = `1`.
  2. `GET /v2/tournaments/{TID}`: Rate limit is **50 requests / minute** (shared across the `GET` tier). Enforce a token bucket capped at **40 requests / minute** ($\approx 1.5\text{ seconds}$ average spacing, max concurrency = `2`).
  3. **Daily Quota & HTTP `429` Handling:** TopDeck enforces a $1,000,000$-document read limit per UTC day. On HTTP `429`, inspect `Retry-After` if present; otherwise back off exponentially (`15s -> 30s -> 60s -> 120s`). If 5 consecutive `429` responses occur after waiting, checkpoint progress cleanly and exit with a clear log message noting potential UTC daily quota exhaustion.

---

## 3. Step 0: Mandatory Smoke Test (Run Before Any Bulk Loop)

Before running multi-window discovery, implement and run `python -m src.ingest_topdeck.cli smoke-test`:

1. Issue **one** `POST https://topdeck.gg/api/v2/tournaments` request for the past 14 days:
   ```json
   {
     "game": "Magic: The Gathering",
     "format": "EDH",
     "last": 14,
     "participantMin": 16,
     "leagues": false,
     "rounds": false,
     "columns": ["id"]
   }
   ```
2. Assert HTTP `200` and a non-empty JSON array response. Select one completed tournament `TID`.
3. Issue **one** `GET https://topdeck.gg/api/v2/tournaments/{TID}` request.
4. Inspect and assert the exact JSON structure:
   - Verify top-level keys (`data`, `standings`, `rounds`).
   - Verify `standings` entries contain `id`, `name`, `decklist`, and structured `deckObj` dictionaries (`Commanders`, `Mainboard`).
   - Verify `rounds` entries contain `round` and `tables`, and `tables` entries contain `table`, `players` (with `id` and `name`), `winner`, `winner_id`, and `status` (enum `Completed`/`Active`/`Pending`/`Bye`).
   - **Fallback / Preferred Bulk Rule:** `GET` omits `wins/draws/losses/byes` from standings and `swissNum`/`topCut` from `data`, while `POST /v2/tournaments` in TID mode returns them plus `deckObj`, `winner_id`, and rounds when called with `"TID": [batch_of_50_tids]` (10/25/100 also verified), `"columns": ["name", "id", "decklist", "deckObj", "wins", "winsSwiss", "winsBracket", "draws", "losses", "byes", "winRate"]`, `"rounds": true`, `"tables": ["table", "players", "winner", "status"]`, `"players": ["name", "id", "decklist"]` spaced at `13.0s` intervals. Hydration therefore defaults to batched POST TID mode with GET fallback. Log the verified schema summary during the smoke test.

---

## 4. Pipeline Architecture

### Phase 1: Reference Card Database (`scryfall.py`)

1. Call `GET https://api.scryfall.com/bulk-data/oracle-cards` (with a valid `User-Agent` and `Accept: application/json`), extract `jsonl_download_uri` (current API; fall back to legacy `download_uri`), and stream-download to the compact cache `data/raw/scryfall/oracle_cards.json` if missing or older than 7 days. Also stream Scryfall `default_cards` to compute `first_released_at = min(released_at)` per `oracle_id` (see section 1.5); cache a meta sidecar recording cache schema version.
2. Build an in-memory lookup dictionary mapping normalized card names (plus `oracle_id` from `deckObj` hints) to `(oracle_id, canonical_name, color_identity_bitmask, cmc, type_line, first_released_at, is_multi_copy_legal)`; `first_released_at` is the earliest printing date from `default_cards`, used for legality validation:
   - **Color Identity Bitmask:** `W=1, U=2, B=4, R=8, G=16` (unsigned integer `0..31`).
   - **Name Alias Indexing:** Index **both** full card names (`"Wear // Tear"`, `"Delver of Secrets // Insectile Aberration"`) **and** front-face / split-face aliases (lowercased, Unicode NFC normalized, curly apostrophes `’` normalized to `'`, extra whitespace collapsed), so variant spellings in tournament lists resolve deterministically to a single `oracle_id`.
   - **Layout Filtering:** Exclude non-playable entries (`layout in {"art_series", "token", "double_faced_token", "emblem"}`) when resolving front-face names.
   - **Multi-Copy Legality Flag:** Flag basic lands (`"Basic" in type_line`) and cards whose `oracle_text` contains `"A deck can have any number of cards named"` or `"A deck can have up to"` (e.g., *Nazgûl*, *Seven Dwarves*, *Dragon's Approach*, *Relentless Rats*) so singleton validation does not falsely reject legal lists.

### Phase 2: Windowed Tournament Discovery (`POST /v2/tournaments`)

1. CLI flags on `discover`:
   - `--start-date` (default `2022-01-01`; enforce minimum floor of `2022-01-01`)
   - `--end-date` (default today UTC)
   - `--min-players` (default `16`)
   - `--window-days` (default `14`; use e.g. `91` for bulk pre-Scrollrack backfills to cut POST calls)
2. Partition `[start_date, end_date]` into contiguous **`window_days` Unix-second `[start, end)` intervals** (default 14 days; end boundary = `end_date + 1 day` 00:00 UTC).
3. For each uncompleted interval, query `POST /v2/tournaments` using the 13-second rate limiter, then filter response rows client-side to `window_start <= startDate < window_end` (the live API can return scheduled future events):
   ```json
   {
     "game": "Magic: The Gathering",
     "format": "EDH",
     "start": window_start_unix,
     "end": window_end_unix,
     "participantMin": min_players,
     "leagues": false,
     "rounds": false,
     "columns": ["id"]
   }
   ```
   *(Note: `"format": "EDH"` is strictly case-sensitive!)*
4. Exclude any tournament where `isLeague` is `True` or `isTeamEvent` is `True`.
5. Upsert discovered `TID` metadata into `data/raw/topdeck/manifest.parquet` and completed window markers into `data/raw/topdeck/discovery_windows.parquet` after every window so discovery can pause and resume with zero lost work.

### Phase 3b: External Decklist Fetch (Pre-Scrollrack `fetch-decklists`)

1. Build pod jobs from processed `pods`/`pod_seats`/`entries`: 4-player pre-Scrollrack pods where all four seats have a `raw_decklist_url` from a supported provider (Moxfield/Archidekt).
2. Fetch pod-by-pod concurrently (default 12 workers with a global 10 req/s pacer): stop a pod at the first unavailable deck; cache compact normalized records to `data/raw/decklists/{provider}/{deck_id}.json.gz` (HTTP 404/410/403/empty cached as permanent non-ok statuses; transient 429/5xx retried with backoff and retried on later runs because not cached).
3. `fetch-decklists` skips any already-cached `(provider, deck_id)` and rebuilds `data/raw/decklists/index.parquet` at the end. Re-running resumes with zero refetches.
4. `build-dataset` loads the index and resolves `external_url` decks exactly like native `deckObj` decks; only pods with all four valid decks are usable for card-level modeling.

### Phase 3: Atomic Per-Tournament Hydration (Batched `POST /v2/tournaments` TID mode + GET fallback)

1. Diff `manifest.parquet` against existing `data/raw/topdeck/tournaments/{TID}.json.gz` files on disk. If none are missing, exit with 0 HTTP calls (idempotency).
2. Default (`--via auto` -> `post`): batch missing TIDs (default 50 per call; 100 also verified) and fetch `POST /v2/tournaments` TID mode at 13.0 s spacing; write each returned tournament object as `{TID}.json.gz`. Any TID absent/incomplete in the batch falls back to `GET /v2/tournaments/{TID}` at the 40-RPM limiter. `--via get` uses GET for all TIDs.
3. **In-Progress Guard:** Do not cache future starts (`startDate > now`) or tournaments containing any table with `status in {"Active", "Pending", "Not Started", "Ongoing"}`; also skip events started within the last 24h with no rounds yet.
4. Write completed tournament payloads atomically (`{TID}.json.gz.tmp` -> `os.replace` -> `{TID}.json.gz`). Skips are not permanently recorded, so future runs retry them.
5. Payload parser accepts both shapes: GET (`data`/`standings`/`rounds`) and POST bulk (flat `TID`/`tournamentName`/`startDate`/`swissNum`/`topCut`/`standings`/`rounds`). Manifest metadata fills `swiss_rounds`/`top_cut`/`start_ts` when GET omits them.

### Phase 4: Normalization & Edge-Case Parsing (`parser.py`)

Parse all cached `{TID}.json.gz` files into normalized Polars DataFrames saved to `data/processed/`:

#### A. Player Identity Resolution (Critical for Pilot Skill Shrinkage)
- Primary key within a tournament: `player.get("id")`.
- **Walk-in / Guest Fallback:** If `id` is `None` or empty on `standings[]` or `tables[].players[]`, match within that specific `TID` by exact normalized `name`, and assign synthetic pilot ID `f"anon::{tid}::{slugify(name)}"`. Never merge null-ID guests across different tournaments by display name.

#### B. Decklist Extraction (`deckObj` Primary + `~~Section~~` Fallback)
For each player entry in `standings`:
1. **Priority 1 (`deckObj`):** If `deckObj` is a non-empty dictionary, extract sections case-insensitively:
   - Commanders from `"Commanders"` / `"commanders"`
   - Mainboard from `"Mainboard"` / `"mainboard"`
   - Ignore `"Sideboard"`, `"Stickers"`, `"Attractions"`
   - Read card quantity via `card_meta.get("count") or card_meta.get("quantity") or 1`. Set `deck_source = "deck_obj"`.
2. **Priority 2 (Scrollrack Tilde Text):** Else if `decklist` is a string containing `~~Commanders~~` or `~~Mainboard~~`, parse `~~Section~~` headers and `<qty> <card_name>` lines. Set `deck_source = "tilde_text"`. If a standing has neither `deckObj` nor `decklist`, fall back to the matching round-table player's `deckObj`/`decklist` if present (same pilot id).
2b. **Priority 2b (External Provider Cache):** Else if `raw_decklist_url` maps to a cached `status == "ok"` record in `data/raw/decklists` (Moxfield/Archidekt), load its commanders/mainboard, set `deck_source = "external_url"`, and run the exact same Scryfall resolution, `commander_pair_id`/color-mask, `deck_hash`, and 100-card singleton validation below. Unsupported/failed URLs remain `unresolved_or_url`.
3. **Priority 3 (Unresolved / External URL):** Else set `deck_source = "unresolved_or_url"`, store `raw_decklist_url = decklist.strip()` if it starts with `http`/`https`, and set `deck_hash = None` and `is_valid_100_singleton = False` (unless Priority 2b resolved it from the external decklist cache as `external_url`). This is the path for unsupported-provider/unavailable pre-Scrollrack URLs and sectionless plaintext lists. **Crucial:** Keep the player's entry and pod seat row in `entries.parquet` and `pod_seats.parquet` so the 4-player pod structure remains intact!
4. **Validation & Hashing (for resolved decks):**
   - Resolve every card to Scryfall `oracle_id`: use the `deckObj` card's `id` as an `oracle_id` hint first, then normalized card-name aliases (record any unmapped strings in `data/processed/unresolved_cards.parquet` with `(tid, raw_card_name, count)`).
   - If a commander ended up inside `Mainboard` with an empty `Commanders` dict, leave `is_valid_100_singleton = False` rather than guessing.
   - Compute `commander_pair_id` as sorted commander `oracle_id`s joined by `"|"` (1 commander, or 2 for Partner / Friends Forever / Background / Doctor's Companion).
   - Compute `color_identity_mask` (`0..31`) as the bitwise OR of the commander(s)' Scryfall `color_identity` bitmasks.
   - Compute `deck_hash` (SHA-256 hex digest of `commander_pair_id` + sorted `(oracle_id, qty)` mainboard pairs) to deduplicate identical 100-card lists across entries.
   - Set `is_valid_100_singleton = True` iff all of the following hold:
     - All 100 cards resolved to a Scryfall `oracle_id`
     - `commander_qty in {1, 2}` and `commander_qty + mainboard_qty == 100`
     - Every card with `qty > 1` has `is_multi_copy_legal == True`
     - Every card satisfies `(card_color_mask & ~color_identity_mask) == 0`
     - Every card satisfies `first_released_at <= tournament_start_date + 14 days` (earliest printing, allowing prerelease weekend legality)

#### C. Round, Seat & Pod Outcome Resolution
For each `round_obj` in `rounds` and each `table_obj` in `round_obj["tables"]`:
1. **Skip Byes:** Ignore entries where `str(table_obj.get("table")) == "Byes"`.
2. **Require Completed Status:** Only include tables where `table_obj.get("status") in {"Completed", "Complete"}` (live enum is `Completed`).
3. **Round Classification:** Set `round_label = str(round_obj["round"])`. Set `is_top_cut = not round_label.isdigit()`, and parse `swiss_round_num = int(round_label)` when `round_label.isdigit()` (else `None`).
4. **Turn-Order Seat Assignment:** `players = table_obj["players"]`. The array index `enumerate(players, start=1)` defines `seat` (`1, 2, 3, 4` corresponding to turn order). Record `pod_size = len(players)` and `is_valid_4p_pod = (pod_size == 4)`.
5. **Winner vs. Timed/Intentional Draw Logic:**
   - Read `winner_id = table_obj.get("winner_id")` and `winner_name = table_obj.get("winner")`.
   - **Case 1 (Win by ID):** `winner_id` is not `None`, `winner_id != "Draw"`, and matches one seated player's resolved `pilot_id` $\rightarrow$ `outcome_type = "win"`, `winning_seat = matched_seat`.
   - **Case 2 (Win by Name Fallback):** (`winner_id is None` or `winner_id == ""`) and `winner_name` is not `None`, `winner_name != "Draw"`, and uniquely matches one seated player's `name` $\rightarrow$ `outcome_type = "win"`, `winning_seat = matched_seat`.
   - **Case 3 (Pod Draw):** `winner_id == "Draw"` or `winner_name == "Draw"` or (`winner_id is None` and `winner_name is None` on a completed table) $\rightarrow$ `outcome_type = "draw"`, `winning_seat = None`. Live pod draws are `winner_id: "Draw"`, `winner: null`.
   - **Case 4 (Ambiguous):** Any other state (e.g. `winner: "Unknown"`, `winner_id: null`) $\rightarrow$ `outcome_type = "ambiguous"`, `winning_seat = None`.

---

## 5. Output Parquet Schemas (`data/processed/`)

1. **`tournaments.parquet`**
   - `tid` (`Utf8`), `tournament_name` (`Utf8`), `start_ts` (`Int64`), `start_date` (`Date`), `player_count` (`Int32`), `swiss_rounds` (`Int32`), `top_cut` (`Int32`), `valid_deck_rate` (`Float32`)
2. **`entries.parquet`**
   - `tid` (`Utf8`), `pilot_id` (`Utf8`), `pilot_name` (`Utf8`), `standing` (`Int32`), `wins` (`Int32`), `draws` (`Int32`), `losses` (`Int32`), `byes` (`Int32`), `deck_source` (`Utf8`), `raw_decklist_url` (`Utf8`, nullable), `deck_hash` (`Utf8`, nullable), `commander_pair_id` (`Utf8`, nullable), `commander_names` (`Utf8`, nullable), `color_identity_mask` (`UInt8`, nullable), `total_cards` (`Int16`, nullable), `is_valid_100_singleton` (`Boolean`)
3. **`deck_cards.parquet`** *(Deduplicated by `deck_hash`)*
   - `deck_hash` (`Utf8`), `oracle_id` (`Utf8`), `card_name` (`Utf8`), `section` (`Utf8`: `"commander"` or `"mainboard"`), `qty` (`Int8`), `card_color_mask` (`UInt8`)
4. **`pods.parquet`**
   - `pod_id` (`Utf8`: `f"{tid}::R{round_label}::T{table_num}"`), `tid` (`Utf8`), `start_ts` (`Int64`), `round_label` (`Utf8`), `swiss_round_num` (`Int16`, nullable), `is_top_cut` (`Boolean`), `table_num` (`Int32`), `pod_size` (`Int8`), `is_valid_4p_pod` (`Boolean`), `outcome_type` (`Utf8`: `"win"`, `"draw"`, `"ambiguous"`), `winning_seat` (`Int8`, nullable), `all_4_decks_valid` (`Boolean`)
5. **`pod_seats.parquet`**
   - `pod_id` (`Utf8`), `seat` (`Int8`: `1..4`), `pilot_id` (`Utf8`), `deck_hash` (`Utf8`, nullable), `commander_pair_id` (`Utf8`, nullable), `color_identity_mask` (`UInt8`, nullable), `did_win` (`Boolean`), `is_draw` (`Boolean`)

---

## 6. CLI Commands & Acceptance Verification

Expose a clean CLI via `python -m src.ingest_topdeck.cli`:
- `smoke-test`: Runs Step 0 verification against 1 tournament and prints schema diagnostics.
- `sync-scryfall`: Downloads/updates Scryfall `Oracle Cards`.
- `discover --start-date 2022-01-01 --end-date <YYYY-MM-DD> --min-players 16 [--window-days 14]`: Populates `manifest.parquet` (pre-Scrollrack history included; resumable per window).
- `hydrate`: Downloads missing `{TID}.json.gz` files with resumable checkpointing.
- `fetch-decklists [--concurrency 12] [--rate 10] [--limit N] [--all-eras]`: Fetches/caches external Moxfield/Archidekt decklists for eligible pre-Scrollrack 4p pods; resumable, cached compactly, prints status summary.
- `build-dataset`: Parses all cached tournaments into the 6 Parquet tables and prints the sanity report below.
- `recreate`: One-command resumable rebuild (`sync-scryfall` -> pre/post-era `discover` -> `hydrate` -> `build-dataset`); re-running skips completed windows and cached TIDs with zero re-fetch.
- `status`: Prints manifest/window/cached/processed counts.

### Reproducing the dataset from scratch

```bash
uv sync
uv run python -m src.ingest_topdeck.cli recreate
```

`recreate` runs six resumable phases: sync-scryfall -> discover (91-day pre-Scrollrack windows, 14-day post-era windows, min-players 16) -> hydrate (batched POST TID, batch 100) -> preliminary build if needed -> `fetch-decklists` (Moxfield/Archidekt external pre-era URLs, cached) -> final `build-dataset`. Optional flags: `--start-date` (default 2022-01-01), `--end-date` (default today UTC), `--min-players` (default 16), `--batch-size` (default 100), `--via auto|post|get`, `--decklist-concurrency` (default 12), `--decklist-rate` (default 10). Each phase is checkpointed/idempotent. A fresh run is dominated by network time: TopDeck POST limit (~45 min) plus external decklist fetching (~45k Moxfield/Archidekt URLs, ~30–60 min depending on concurrency/unavailable rate); local builds take ~3–6 minutes. See `README.md` for the overview and output table.

Additional outputs: `data/processed/build_summary.json` (machine-readable build/sanity metrics), `data/raw/scryfall/oracle_cards.meta.json` (Scryfall cache schema version).

### Required Post-Build Sanity Report (Must Pass Before Task Completion)
Run an end-to-end verification slice over a 60-day window (`--min-players 32`) before launching the full June 2025–present backfill, and assert:
1. **Turn-Order Seat Win & Draw Distribution** (on `is_valid_4p_pod == True` and `is_top_cut == False` and `outcome_type != "ambiguous"`):
   - Print empirical rates for `Seat 1 Win %`, `Seat 2 Win %`, `Seat 3 Win %`, `Seat 4 Win %`, and `Draw %`.
   - Confirm `Seat 1 Win % > Seat 4 Win %` (observed on the 2026 60-day min-32 slice: 21.9% declining monotonically to 12.6% for Seat 4), `Draw %` is non-zero (observed ~29-33% in the 2026 meta, higher than the originally guessed 18-28%), and the 5 probabilities sum to $1.0000$.
2. **Scrollrack Card Resolution Rate:**
   - Confirm $> 99.5\%$ of card occurrences across `deckObj` lists resolve to a valid Scryfall `oracle_id`. Print the top 20 unresolved card names if any exist.
3. **Idempotency / Zero Re-Fetch:**
   - Confirm re-running `hydrate` makes `0` HTTP calls (GET and POST) for already cached `{TID}.json.gz` files.