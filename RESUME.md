# Resume / Restore Guide — Data Archive Snapshot (2026-12-23)

This repository's generated data is not committed to git (`.gitignore` excludes `data/`,
`logs/`, `archive/`). A portable archive of the current resumable state is produced at:

```
archive/mtg-card-rank-resume-20261223.tar.gz
archive/mtg-card-rank-resume-20261223.tar.gz.sha256
```

The archive contains:

- `data/raw/topdeck/` — manifest, discovery windows, and all 11,378 cached TopDeck tournament payloads
- `data/raw/scryfall/` — compact Oracle Cards cache (+ meta)
- `data/raw/decklists/` — compact pre-Scrollrack decklist cache + `index.parquet` (30,904 records at snapshot)
- `data/processed/` — normalized Parquet tables + `build_summary.json`
- `data/prepared/` — Stage 0 shared model-ready artifacts
- `RESUME.md` — this file

It excludes `.env` (API key), `.venv`, logs, and source code (source is in git).

## Snapshot status (2026-12-23)

- TopDeck: 11,378 tournaments cached; all processed tables built; sanity checks pass.
- External decklists: 30,904 cache records (27,291 Moxfield ok, 125 Archidekt ok, 3,424 not_found, 64 empty/other).
  `fetch-decklists` had visited 16,400 / 56,758 eligible pre-Scrollrack pods before pausing; the remaining
  unique Moxfield/Archidekt decks still need to be fetched (~14.5k unvisited URLs).
- Integration results at snapshot: 40,478 `external_url` entries, 24,089 valid new 100-card decks,
  `all_4_decks_valid` pods = 109,951; Stage 0 model pods = 109,005 (86,419 train / 22,586 val from 2026-09-01).
- `deckObj` + `external_url` card resolution: 99.99995% (2 unresolved Alchemy `A-...` names only).

## Restore from the archive

```bash
git clone git@github.com:dclaz/mtg-card-rank.git
cd mtg-card-rank
# put the archive in ./archive/ (or copy it from wherever you stored it)
sha256sum -c archive/mtg-card-rank-resume-20261223.tar.gz.sha256
tar -xzf archive/mtg-card-rank-resume-20261223.tar.gz -C .
printf 'TOPDECKGG_API_KEY=your_raw_key_here\n' > .env
uv sync
```

## Continue the build

The decklist fetch is resumable and skips every cached `(provider, deck_id)`, including cached
`not_found`/`empty` outcomes. Re-run:

```bash
uv run python -m src.ingest_topdeck.cli fetch-decklists --concurrency 12 --rate 10
uv run python -m src.ingest_topdeck.cli build-dataset
uv run python -m src.mtg_rank.stage0
```

Or use the single idempotent entry point (discovery/hydration skip completed windows and cached
payloads; fetch-decklists resumes; final build runs):

```bash
uv run python -m src.ingest_topdeck.cli recreate
```

Then continue modeling, e.g.:

```bash
uv run python methods/method-1/train.py --out-dir methods/method-1/outputs
```

## Re-create the archive

```bash
tar -cf - RESUME.md data/raw data/processed data/prepared | gzip -1 > archive/mtg-card-rank-resume-YYYYMMDD.tar.gz
sha256sum archive/mtg-card-rank-resume-YYYYMMDD.tar.gz > archive/mtg-card-rank-resume-YYYYMMDD.tar.gz.sha256
```
