# Source immediately after fleet_feed, before optional cold extension.
if [ -f kvshadow/front.py ]; then
    python3 -B -m kvshadow.front "$log" "$raw" || echo 'No complete front join, keeping original feed' >&2
fi
