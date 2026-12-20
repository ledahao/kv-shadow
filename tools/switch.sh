#!/bin/bash
# Run as lab owner in p0-v5. Only transient shadow units are in scope.
set -euo pipefail
base=$(realpath ..)
test "$PWD" = "$base/p0-v5"
log="$HOME/leizi/dsgb10_service_1214/logs/rank.0.log"
backup=/run/kv-shadow-p5-backup
old=(kv-shadow-metrics.timer kv-nexus-export.timer kv-nexus-fleet.timer kv-four-fleet-ab.service kv-long-ab-v3.service)
files=("${old[@]}" kv-shadow-metrics.service kv-nexus-export.service kv-nexus-fleet.service)
rollback() {
    for u in kv-shadow-ab-gate.timer kv-shadow-unified.timer; do
        sudo -n systemctl stop "$u" || true
    done
    for u in kv-shadow-ab-gate kv-shadow-unified; do
        if systemctl is-active --quiet "$u" || systemctl show "$u" -p MainPID --value | grep -q "^[1-9]"; then
            echo "Wait for active shadow job to finish"; return 1
        fi
    done
    for f in "${files[@]}"; do
        sudo -n install -m644 "$backup/$f" "/run/systemd/system/$f"
    done
    sudo -n systemctl daemon-reload
    sudo -n systemctl start "${old[@]}"
}
if [ "${1:-}" = rollback ]; then rollback; exit; fi
test -s run/test/v2.json
test -s "$log"
test "$(pgrep -xc dsgb10_rank)" = 1
grep -q blocked_by_workload ../four/gate.json
grep -q waiting ../long-v3/gate.json
for f in "${files[@]}"; do
    test ! -e "/run/systemd/system/$f"
    test -f "/run/systemd/transient/$f"
done
sudo -n mkdir -m700 "$backup"
for f in "${files[@]}"; do
    sudo -n cp "/run/systemd/transient/$f" "$backup/"
done
trap 'rollback' ERR
sudo -n systemctl stop "${old[@]}"
for u in kv-shadow-metrics kv-nexus-export kv-nexus-fleet; do
    while systemctl is-active --quiet "$u" || systemctl show "$u" -p MainPID --value | grep -q "^[1-9]"; do sleep 1; done
done
sudo -n systemd-run --unit=kv-shadow-unified --uid="$(id -un)" --working-directory="$PWD" \
  --on-active=2s --on-unit-active=120s --timer-property=AccuracySec=4s -p Type=oneshot \
  -p CPUQuota=10% -p MemoryMax=96M -p ProtectSystem=strict \
  -p "ReadWritePaths=$base/p0-v2/run $base/nexus-v1/run $base/nexus-v2" \
  -p Nice=19 -p IOSchedulingClass=idle -p NoNewPrivileges=yes -p TimeoutStartSec=45s \
  /bin/bash "$PWD/tools/tick.sh" "$base" "$log"
sudo -n systemd-run --unit=kv-shadow-ab-gate --uid="$(id -un)" --working-directory="$PWD" \
  --on-active=2s --on-unit-active=60s --timer-property=AccuracySec=4s -p Type=oneshot \
  -p TimeoutStartSec=infinity -p KillMode=mixed -p TimeoutStopSec=25s -p Nice=15 \
  -p IOSchedulingClass=idle -p NoNewPrivileges=yes -p UMask=0077 --setenv=KV_ARM_TIMER=1 \
  /usr/bin/python3 -B -m tools.ab_tick "$base"
sleep 12
for u in kv-shadow-unified kv-shadow-ab-gate; do
    systemctl is-active "$u.timer"
    test "$(systemctl show "$u" -p Result --value)" = success
done
python3 - <<'PY'
import json,time
data=json.load(open("../nexus-v2/run/feed.json"))
assert abs(time.time()-data['generated'])<25
print(data['gates'],[(x['state'],x.get('stamp',0)-data['generated']) for x in data['nodes']])
PY
