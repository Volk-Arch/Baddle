#!/bin/bash
# scripts/live_judge.sh — the live judge, chained and detached: autopilot 300 s of world builds the map (CL_ROUTE=Right
# turns at every junction), then the substrate drives the same runtime 300 s; the map is saved after autopilot.
# Needs ONE CARLA on port 2000 — a fresh engine per leg (`scripts/carla_engine.sh`); the judge only waits for the port.
# Detach on Windows: PowerShell `Start-Process "C:\Program Files\Git\usr\bin\bash.exe" -ArgumentList scripts/live_judge.sh
# -WindowStyle Hidden` (Git Bash has no setsid; a tool's background run is capped at 10 minutes). Log: $1.
export PATH="/usr/bin:/mingw64/bin:$PATH"   # a bare bash.exe (Start-Process) has no coreutils on PATH: date, dirname, sleep were missing
LOG="${1:-$TEMP/baddle_live_judge.log}"; OUT="$(dirname "$LOG")"
cd "$(dirname "$0")/.." || exit 1
export PYTHONIOENCODING=utf-8 CL_CHAIN=1 CL_ONLY="${CL_ONLY:-autopilot,substrate}" CL_SECONDS="${CL_SECONDS:-300}" CL_ROUTE="${CL_ROUTE:-Right}"
export CL_SAVE="${CL_SAVE:-$OUT/warm_live.json}"
echo "$(date +%T) live judge starts: CL_ONLY=$CL_ONLY CL_SECONDS=$CL_SECONDS CL_ROUTE=$CL_ROUTE CL_SAVE=$CL_SAVE" > "$LOG"
.venv/Scripts/python.exe scripts/lived_judge_probe.py >> "$LOG" 2>&1
echo "EXIT $? $(date +%T)" >> "$LOG"
touch "${CARLA_STOP:-$TEMP/baddle_carla_stop}"
