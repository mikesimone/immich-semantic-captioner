# AI Project Context

## Purpose
`immich-semantic-captioner` adds semantic descriptions to Immich assets to improve natural-language search. It performs OCR/caption generation, cleanup, deterministic identity injection, and writes descriptions back to Immich.

## Runtime / deployment
- Canonical production instance runs on WOPR as the `immich_captioner` Docker container.
- API-only mode is the recommended/default integration; direct Postgres mode exists for faster candidate discovery and is more schema-sensitive.
- GPU acceleration is preferred for the production library.
- Secrets and deployment-specific `.env` values remain outside Git.
- On WOPR, `IMMICH_API_KEY` and `IMMICH_DB_PASSWORD` live in the fleet's Infisical vault and reach the container only as RAM files (`/run/fleet/captioner` mounted at `/run/secrets`, read by `_secret()` in captioner.py; never env vars), not `.env`; `docker-compose.yml` hardcodes the in-network addresses (`http://immich_server:2283`, `immich_postgres`) behind `CAPTIONER_*` overrides. Recreate the container with `scripts/compose.sh`, never with a URL from the host shell (the login shell exports a host-side `IMMICH_URL`).
- WOPR deployment truth and host paths are documented in `mikesimone/Environment`.

## Important invariants
- Identity injection is deterministic and configured; do not add guessy person-identification heuristics.
- Avoid permanent skips for transient Immich thumbnail/API failures; retry behavior matters.
- Direct database access must remain optional and clearly separated from supported API behavior.
- Commands that wipe/reset descriptions are destructive and must remain conspicuously documented.
- Upload routing (new uploads filed by a fixed order: CamSpy, known person, anthro, nudity, porn categories) and album-move handling (creampie counts on Multiple Creampie / 100.000.x) are specified by the owner; see README "Upload Routing and Album Moves". Filenames starting with `SpyVideo` that are still unarchived get Camspy + archive + a one-sentence scene caption; archived ones are left alone. Album membership by a human stays authoritative, and person filing comes only from Immich face recognition, plus the owner-requested LydiaDog face match for anthro stills.
- Immich search calls use the 4.0 `filter`/`cursor` shape via `immich_search_metadata()` in `captioner/captioner.py` (never the deprecated top-level `albumIds`/`type`/`page` fields, which 4.0 rejects when mixed with `filter`); asset updates use `PATCH /api/assets`, not PUT.
- Routing state lives in `captioner_*` tables in the Immich database and needs PG credentials even in API-only mode; without them routing is off.

## Working rules
Read `README.md` before changing caption selection, identity handling, skip/retry behavior, or deployment. Preserve API compatibility where possible. Never commit Immich API keys or database credentials. Update docs when runtime model, identity configuration, schema interaction, or deployment behavior changes.
- Creampie counting comes only from the video scorer (`CREAMPIE_SCORER_URL`, porn-classifier `model/serve.py`). The frame-based counter was removed at the owner's instruction on 2026-09-25 and must not come back as a fallback; if the scorer can't answer, the asset is deferred and retried.
- Hand-timed creampie counts (`captioner_hand_counted`) are authoritative; never overwrite them with a model count.
