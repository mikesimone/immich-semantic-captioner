#!/usr/bin/env bash
# dimension_sweep.sh - re-read metadata for Immich images that have no width/height.
#
# Why (2026-12-01): an upload that sets the description right after POST starts a second metadata read; when that
# read overlaps the storage-template move it hits "File not found" at the old /upload/ path and stores NO
# dimensions, and Immich's viewer then shows the image stretched. ~4,200 assets were hit (tumblr-intake caption
# uploads, Nov 13/17 and Dec 1). tumblr-intake no longer does that (caption embedded in the file, see its
# immich_upload.py); this sweep is the backstop for anything else that does. "Refresh metadata" fixes them.
# Only images older than 2 minutes, so a fresh upload's own first read is never doubled up on.
set -euo pipefail
ids=$(docker exec immich_postgres psql -U postgres -d immich -At -c \
  "select id from asset where width is null and type='IMAGE' and \"deletedAt\" is null and \"createdAt\" < now() - interval '2 minutes';")
n=$(printf '%s' "$ids" | grep -c . || true)
[ "$n" -eq 0 ] && exit 0
echo "$(date -Is) refreshing metadata for $n image(s) without dimensions"
printf '%s\n' "$ids" | /home/msimone/Environment/bin/fleet-secrets run -- python3 -I -c '
import json, os, sys, urllib.request
ids = [l.strip() for l in sys.stdin if l.strip()]
base = os.environ["IMMICH_URL"].rstrip("/") + "/api"
for i in range(0, len(ids), 500):
    req = urllib.request.Request(base + "/assets/jobs", method="POST",
        data=json.dumps({"assetIds": ids[i:i + 500], "name": "refresh-metadata"}).encode(),
        headers={"x-api-key": os.environ["IMMICH_API_KEY"], "content-type": "application/json"})
    urllib.request.urlopen(req, timeout=60)
'
