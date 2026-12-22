#!/bin/bash
set -euo pipefail
umask 077
base=$(realpath "$1")
log=$2
out=${3:-"$base/p0-v2/run"}
v1="$base/nexus-v1/run/feed.json"
v2="$base/nexus-v2/run/feed.json"
if [ "$#" = 3 ]; then
    v1="$out/v1.json"
    v2="$out/v2.json"
fi
/usr/bin/python3 -B -m kvshadow.p0 --log "$log" --table examples/workspace.txt --fleet "$base/four" --out "$out" --meter
/usr/bin/python3 -B -m kvshadow.nexus --asset "$base/nexus-v1/asset.json" --source "$out/nexus.json" --long "$base/long-v3" --out "$v1"
raw="$v2"
if [ "$#" = 2 ] && [ -f "$base/cold-v1/enabled" ] && [ -f "$base/cold-v1/mirror-ready" ]; then
    raw="$base/nexus-v2/run/legacy.json"
fi
/usr/bin/python3 -B -m kvshadow.fleet_feed --config "$base/nexus-v2/local.json" --source "$v1" --out "$raw"
# Source immediately after fleet_feed, before optional cold extension.
if [ -f kvshadow/front.py ]; then
    python3 -B -m kvshadow.front "$log" "$raw" || echo 'No complete front join, keeping original feed' >&2
fi
# Optional extension, kept off the legacy mirror. Never suppress a valid v2 export.
if [ "$#" = 2 ] && [ -f "$base/cold-v1/enabled" ]; then
    cold="$base/nexus-v2/run/cold.json"
    selected="$raw"
    if (cd "$base/cold-v1" && /usr/bin/python3 -B -m kvshadow.cold --log "$log" --source "$raw" --out "$cold"); then
        selected="$cold"
    else
        echo "Cold export failed, retaining cluster telemetry" >&2
    fi
    if [ "$raw" != "$v2" ]; then
        cp "$selected" "$v2.next"
        mv "$v2.next" "$v2"
    fi
fi
