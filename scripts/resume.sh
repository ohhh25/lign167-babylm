#!/bin/bash
# Resume everything after a pause/crash/reboot. Safe to run anytime (no-op parts are skipped).
cd "$(dirname "$0")/.." || exit 1
PY=~/anaconda3/envs/lign167-babylm/bin/python
W=$(system_profiler SPPowerDataType 2>/dev/null | awk -F': ' '/Wattage/{print $2; exit}')
echo "AC charger wattage: ${W:-none}"
if [ -n "$W" ] && [ "$W" -lt 60 ]; then echo "WARNING: charger < 60 W, the GPU will throttle. Use the MacBook's own charger."; fi
pgrep -f scripts/orchestrate.py >/dev/null || nohup caffeinate -dimsu $PY scripts/orchestrate.py >> runs/orchestrator.log 2>&1 &
sleep 2
pgrep -f scripts/aoa_worker.py >/dev/null || nohup $PY scripts/aoa_worker.py >> runs/aoa_worker.log 2>&1 &
sleep 2
pgrep -fl "orchestrate|aoa_worker|src.train" | cut -c1-110
