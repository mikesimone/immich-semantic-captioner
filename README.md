# Immich Semantic Captioner

![Docker](https://img.shields.io/badge/docker-required-blue)
![GPU Optional](https://img.shields.io/badge/GPU-optional-green)
![Model](https://img.shields.io/badge/model-Florence--2-purple)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Adds OCR-first, Florence-2 powered semantic descriptions to Immich assets.

This service automatically generates human-readable descriptions for images stored in Immich and writes them into `asset_exif.description`, enabling significantly improved natural-language search.

---

## Quickstart

### Prerequisites

- Immich already running
- Docker
- (Recommended) NVIDIA GPU + NVIDIA Container Toolkit for acceleration
- Immich API key
- Network access from this container to:
  - Immich server (`IMMICH_URL`)
  - Immich Postgres (`PGHOST`, usually `immich_postgres`)

### 1) Clone

```
git clone https://github.com/mikesimone/immich-semantic-captioner.git
cd immich-semantic-captioner
```

### 2) Configure

```
cp .env.example .env
```

Secrets are not kept in `.env` and are not passed as environment variables. The container reads each one
from a file in `/run/secrets` (`captioner.py` `_secret()`: environment first, then the file), which compose
mounts read-only from the host directory `/run/fleet/captioner`. On WOPR that directory is RAM-only: written
from the fleet's Infisical vault by `fleet-sync` and restored at boot from a TPM-sealed copy, so neither the
disk nor Docker's saved container config holds a secret. Files:

- `IMMICH_API_KEY`
- `IMMICH_DB_PASSWORD` (Immich's `DB_PASSWORD`)
- `CREAMPIE_SCORER_TOKEN` (optional)

Addresses default to the Immich docker network (`http://immich_server:2283`,
`immich_postgres:5432`, db `immich`, user `postgres`). Override them in `.env`
only if your stack differs, using `CAPTIONER_IMMICH_URL`, `CAPTIONER_PGHOST`,
`CAPTIONER_PGPORT`, `CAPTIONER_PGDATABASE`, `CAPTIONER_PGUSER`. The prefix keeps a
host-side `IMMICH_URL` in your shell from leaking into the container.

Edit `.env` and set:

- USE_API_ONLY (default true): Set to 'true' for fully API-supported operation (recommended for most users). Set to 'false' only if you're comfortable with direct Postgres access and need maximum speed on large libraries.

### 3) Run (GPU mode)

```
scripts/compose.sh up -d immich-captioner
```

`scripts/compose.sh` checks that `/run/fleet/captioner` is populated and runs `docker compose`.

### 4) Watch logs

```
docker logs -f immich_captioner
```

---

## CPU-only Mode

This project can run on CPU, but it will be significantly slower.

### Steps

1) Remove the `gpus: all` line from `docker-compose.yml`

2) Set in `.env`:

```
CUDA_BASE_IMAGE=ubuntu:24.04
```

3) Rebuild:

```
scripts/compose.sh build --no-cache immich-captioner
scripts/compose.sh up -d immich-captioner
```

---

## What This Does

For each Immich asset with an empty description:

1. Finds candidates via Immich's `/search/metadata` API (default, `USE_API_ONLY=true`), or
   directly from Immich's Postgres when that's turned off.
2. Fetches the thumbnail (stills) or samples frames from the original (videos) via the API.
3. Runs Florence-2-large OCR (screenshots, memes, documents) and a JoyCaption detailed
   caption (8-bit LLM, batched on the GPU); OCR text is kept in front when it's meaningful.
4. Cleans watermark and meme boilerplate text.
5. Injects deterministic identity tokens from album names and named Immich People.
6. Files new uploads and reacts to album moves (see below), asking the porn-classifier
   scoring service for event counts.
7. Writes the description back via Immich's API; transient failures are retried, not skipped.

This repo is one part of a larger system (annotator, video classifier, LoRA training):
see `docs/media-ai-pipeline.md` in `mikesimone/Environment` for the map.

---

## Upload Routing and Album Moves

When Postgres credentials are available (`PG*`, even with `USE_API_ONLY=true`), the captioner
also files new uploads and reacts to albums you file things into. Set `ROUTING_ENABLED=0` to
turn this off.

**Auto-archiving (Mike, 2026-11-12): only CamSpy.** Every "archived" below now means "would be archived with
`AUTO_ARCHIVE=all`". With the default `AUTO_ARCHIVE=camspy`, routing still files into the same albums but leaves
everything except CamSpy in the timeline, so mislabels are visible; skipped archives log `[archive] ... left in timeline`.

**New uploads** (in no album, never captioned before) are routed in this order. Each step can
stop processing; a stopped asset still gets its normal caption so it isn't re-queued.

1. **CamSpy**: EXIF make `Meta` (Ray-Ban Meta) or a filename containing `SpyPhoto` goes to
   `400.001`, gets the full narrative caption, and is archived.
   A filename **starting** with `SpyVideo` (`CAMSPY_MINIMAL_PREFIX`) is the exception, but
   only while the asset is still **unarchived**: the file is added to `400.001` (any albums
   it's already in stay), archived, and captioned with only one factual sentence about the
   scene, taken from the middle frame. Already-archived SpyVideos are never redone this way.
2. **Known person**: the asset waits (up to `FACE_WAIT_MAX_SECONDS`) for Immich's face
   recognition. A named person with an album titled after them (`002.000 - Lydia`, `Me`, ...)
   gets filed there and captioned with their name, and stays in the timeline. People without an
   album just get named in the caption. `ROUTING_PERSON_EXCLUDE` (LydiaDog by default) is skipped.
3. **Anthro**: `300.000.000 - Furry Stuff`. Videos also go to `300.001` (and `300.002` for
   anthro/anthro sex or `300.004` for human/anthro sex). A video counts as anthro only when more than half of its sampled frames say so (`ANTHRO_MIN_FRACTION`, default 0.5). Stills go to `300.005` for human/anthro sex,
   `300.000.002` for an anthro cow, and `300.006.000 - Lydia Dog` when the generation info names her
   LoRA, Immich tags her, or a low-threshold face re-detection matches her tagged faces. Archived.
4. **Nudity**: without nudity, the regular caption, left in the timeline -- except:
   **4a. Obvious memes** (stills, no nudity; Mike, 2026-11-11) go to `020.000 - Unsorted - New Memes`, the inbox a
   scheduled ChatGPT routine sorts into the 020.x topic albums, and are archived (`MEME_ARCHIVE=0` keeps them in the
   timeline). "Obvious" = `_MEME_DESCRIBE_PROMPT` names it a MEME **and** OCR finds real text, or a meme-site watermark
   (imgflip, iFunny, 9gag, r/...) is present. Deliberately strict: a dry run (`scripts/check_meme_route.py`) caught 8/12
   sorted memes and filed 0/12 personal photos; misses just stay in the timeline. `MEME_ROUTING_ENABLED=0` turns it off.
   A known person (step 2) still wins, and nothing with nudity can reach 020.000 (it's visible to the MCP/ChatGPT).
5. **Porn categories**: solo woman goes to `200.010.000`, plus `200.010.001` if masturbating;
   cow print or horns go to Hucow; lactation goes to `200.010.002`; glory wall goes to
   `200.000.006`; tentacles or the Hentaied logo go to `200.000.008` (archive and stop). Videos
   get the compact porn-ID caption with no creampie count. A studio logo, title card, or filename
   (Slutwife Jessica/Marion, Puta Locura, Creampie Squad, Gangbang/5 Guy Creampie) files the video
   into that studio album plus `200.000.000`, counts creampies with the scorer, and archives it. Otherwise a
   creampie found by the scorer gets the caption `Please Categorize | ...`. It stays in the timeline, and if
   she's restrained it also goes to `200.002.000 - Bondage Creampie`. Anything else filed into a
   porn album is archived, unless a still shows cum in or leaking from a vagina.

**Album moves** are detected by snapshotting album membership every `MOVE_POLL_SECONDS`.
Additions the captioner makes itself, and everything already filed when routing first starts,
don't count.

- Added to `200.000.000 - Multiple Creampie`: the scorer's count replaces the `Separate Creampies`
  field and keeps the other fields. The asset is archived.
- Added to `200.001.000 - Single Creampie`: archived.
- Added to `020.000 - Unsorted - New Memes` (the meme inbox): archived, however it got there -- ChatGPT uploads through
  immich-mcp, a hand drag, a share (Mike, 2026-11-11). Off with `MEME_ARCHIVE=0`.
- Added to any `100.000.x` album: the scorer counts creampies, and archive state is left alone.

**Video titles:** every video caption ends with `Title | <original filename without extension>`
(Mike, 2026-09-26), added by the captioner and backfilled by `scripts/backfill_video_titles.py`.
It's the last field so the count logic still finds `Separate Creampies` first. Names with no
information get no title: UUIDs, long hex, random letter+digit ids, gfycat-style random words,
and camera/phone/timestamp names (IMG_, PXL_, RDT_…, `signal-2026-…`, `SpyVideo_2026…`). A bare
`Please Categorize` caption is left bare.

**Mike's dogs are named by album** (2026-09-26): `000.001 - Ruby` ... `000.010 - Randy` are mapped by
prefix in `IDENTITY_ALBUM_PREFIX_MAP` with dog noun hints, so captions name the dog and the prompt
says it is a real dog, never a person (same for the Immich Person "Lolo", which is a dog face).
Prefix-mapped identities only take noun hints on an exact name match, so people like "Katie Mac"
never inherit a dog's hints. Existing captions got a `Dog | <name(s)>` field via
`scripts/backfill_dog_names.py` (text-only, before any trailing `Title` field).

**Real animals are never furry** (Mike, 2026-09-26): the caption prompt describes photos of real
animals plainly (never "anthropomorphic"/"furry"/"nude"), the upload triage answers ANTHRO: N for
real pets/livestock/wildlife, and assets in `captioner_not_furry` are never auto-filed into Furry
Stuff or routed as anthro, whatever their caption says (seeded with Bella and other pet photos).

`200.001.002 - MSOG` ("multiple shots on goal": the same man repeatedly, or the same woman across
scenes) sits after Creampie Compilation, outside the 200.000.xxx multi range, so it gets no
creampie count -- only 200.000.xxx is counted. `NO_COUNT_ALBUM_PREFIXES` (default empty) can exempt
an album inside the multi range. `200.000.009 - Multi-Potato` holds low-resolution multi-creampie
videos (short side under 384 px) and is counted like its siblings.

**Creampie counting is done only by the creampie scorer** (`CREAMPIE_SCORER_URL`):
porn-classifier's `model/serve.py`, a V-JEPA 2 model that watches 4-second clips instead of single
frames, running as the `creampie_scorer` container next to the captioner on WOPR. The old
per-frame counter was removed (2026-09-25): it never worked. If the scorer is unset, unreachable
or times out, nothing is guessed. The video is left uncaptioned, deferred for
`CREAMPIE_SCORER_RETRY_SECONDS` (default 600), and retried; a pending album move is retried on
the next poll. Anything in `200.000.000` never reads below `MULTI_CREAMPIE_MIN_COUNT` (default 2).
Counts Mike timed by hand live in the `captioner_hand_counted` table (asset id + creampie start
seconds, plus an optional `creampie_count` when he gave a count without times, e.g. 0 for a
misfiled video) and always win: any count (queue, album move, studio routing) for those assets returns the
hand count, never floored and never re-scored. Add a row there to lock a video's count.
`200.001.000 - Single Creampie` needs no scorer: it's captioned `Separate Creampies | 1` with no
timestamp. When both want the GPU, the scorer waits for free memory rather than refusing.

- A `Please Categorize` caption loses that prefix once the asset is filed anywhere.
- Added to any `300.006.x` (Lydia Dog) album: the still gets the `Lydia Dog` Person tag on its
  main face, or on the whole frame when no face is found.

Routing albums are found by number (see `_DEFAULT_ROUTING_ALBUM_NUMBERS` in `captioner.py`,
overridable with `ROUTING_ALBUM_NUMBERS`), so the text after the number can change freely.

State lives in four tables the captioner creates in the Immich database: `captioner_meta`,
`captioner_routed` (assets already routed, seeded with everything captioned before the first
run), `captioner_face_wait`, and `captioner_album_member`.

---

## Architecture Overview

```
Immich API /search/metadata  ──→  Candidate Selection  (or Postgres, direct-DB mode)
        │
        ↓
Immich API  ──→  Thumbnail / original fetch (video: sampled frames)
        │
        ↓
Florence-2 OCR  +  JoyCaption detailed caption (GPU, batched)
        │
        ↓
Caption Cleanup + Identity Injection
        │
        ├──→  creampie_scorer (porn-classifier, POST /score) for video event counts
        ↓
Upload routing / album-move handling  (state in captioner_* tables, Immich Postgres)
        │
        ↓
Immich API  ──→  Description update, albums, archive, tags
```

---

## Identity Injection Logic

Album naming convention used by default:

```
NNN(.NNN)* - PersonName [optional text]
```

Examples:

```
002.000 - Lydia
002.002 - Lydia Being a Good Girl
100.000.005 - Jen K
```

Injected identity:

- First name
- Or first name + last initial (if present)

Identity is guaranteed to appear in the caption.

Example:

```
Lydia: The image shows ...
```

### Important

You do **not** need to use numeric prefixes.

The numbering scheme shown above is purely organizational and used for manual sorting.  
Any album naming structure is valid as long as a recognizable person name appears at the start of the album title.

Valid examples without numbers:

```
Lydia
Lydia - Photoshoot
Jen K
Joey Graduation
```

The system extracts the first name token (and optional last initial) and ignores non-person suffix text.

## Configuring Recognized People

You must explicitly define which names should be recognized and injected.

Edit your `.env` file:

IDENTITY_ALBUM_MAP=Lydia:Lydia,Me:Me,Joey:Joey
IDENTITY_NOUN_HINTS=Lydia:woman|girl,Me:man|guy,Joey:boy|child
IDENTITY_ENSURE_MODE=prefix

### IDENTITY_ALBUM_MAP

Maps album title tokens to the canonical name injected into captions.

Format:
MatchToken:CanonicalName

Example:
Album "002.002 - Lydia Being a Good Girl"
→ Injects: Lydia

You can name albums anything you want.
The system only looks for defined match tokens.

### IDENTITY_NOUN_HINTS (Optional)

Used to replace generic phrases like:
- "a woman"
- "the man"
- "a young boy"

If omitted, the identity will still be injected,
but generic noun replacement will be skipped.

### Important

Only names defined in IDENTITY_ALBUM_MAP are injected.
No guessing. No heuristics.

---

## Database Changes

## API-Only Mode (Recommended / Default)

By default, `USE_API_ONLY=true` — the tool scans for uncaptioned assets using paginated calls to Immich's `/search/metadata` endpoint (with `with_exif=true`).

The scan uses Immich 4.0's search shape (`filter` + `cursor`, with `trashedAt == null` so trashed assets stay excluded) through `immich_search_metadata()` in `captioner/captioner.py`; the scripts in `scripts/` use the same helper. Asset updates go through `PATCH /api/assets` (PUT is deprecated in 4.0 and dropped in v5).

This is fully supported by Immich, requires no DB credentials, and avoids any risk from direct database access.

Trade-off: Slower on very large libraries (full pagination through all assets), but safe and future-proof.

To use direct DB mode (faster candidate discovery):
- Set `USE_API_ONLY=false`
- Ensure valid Postgres credentials are set
- Be aware: Immich does not officially support direct DB reads; schema changes may break this.

Direct DB mode is for advanced/power users only.


If you disable API-only, it creates one additional table if not present:

```
captioner_skip
```

Used to track assets that failed processing.

Upload routing (see above) adds the `captioner_meta`, `captioner_routed`, `captioner_face_wait`
and `captioner_album_member` tables whenever Postgres credentials are set, in either mode. No
other schema changes are made.

---

## Reset All Captions

⚠ **DANGER: This command wipes ALL descriptions in your Immich library!**  
Only run this if you KNOW you want to zero them out and start captioning from scratch (e.g., after changing models or cleanup rules).

⚠ WARNING: This overwrites all descriptions.

```
docker exec -i immich_postgres psql -U postgres -d immich -c "UPDATE asset_exif SET description='';"
```

After running, restart the captioner container to begin re-processing everything.

---

## Performance Notes

- OCR captions are faster than detailed captions.
- GPU strongly recommended for large libraries.
- Uses thumbnails for speed and reduced VRAM usage.
- HuggingFace cache stored in a Docker volume.
- Safe to run continuously; processes only uncaptionsed assets.

---

## Why This Improves Immich Search

Immich’s default ML search relies on embeddings and object detection.

This system:

- Ensures deterministic identity presence in captions.
- Prioritizes OCR for memes, screenshots, and text-heavy images.
- Stores structured descriptions in a first-class searchable field.
- Enables reliable natural-language queries like:

  - "Lydia black dress"
  - "Joey graduation stage"
  - "Me tattoo progress"
  - "funny meme about work"

---
## Important

This project is not affiliated with [Immich](https://github.com/immich-app/immich)
## License

MIT License. See `LICENSE`.




