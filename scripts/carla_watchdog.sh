#!/bin/bash
# scripts/carla_watchdog.sh — keeps ONE CarlaUnreal alive on port 2000 until the stop file appears. ⚠ 09-16: the first edition started a new engine
# every loop while the port was still closed (an engine takes ~60 s to open it) — fifteen UE instances froze the machine.
# Rules now: never start while any Carla process exists; at most one start per 3 minutes; log every decision.
export PATH="/usr/bin:/mingw64/bin:$PATH"   # a bare bash.exe (Start-Process) has no coreutils on PATH: date, dirname, sleep were missing
STOP="${1:-$TEMP/baddle_carla_stop}"; LOG="${2:-$TEMP/baddle_carla_watchdog.log}"
PY=/c/git/Baddle/.venv/Scripts/python.exe
last_start=0
port_open() { "$PY" -c "import socket,sys; s=socket.socket(); s.settimeout(1.5); sys.exit(0 if s.connect_ex(('127.0.0.1',2000))==0 else 1)"; }
carla_running() { tasklist 2>/dev/null | grep -qi "CarlaUnreal"; }
while [ ! -f "$STOP" ]; do
  if port_open; then
    sleep 5
  elif carla_running; then
    echo "$(date +%T) port closed, an engine is up — waiting" >> "$LOG"; sleep 10
  elif [ $(( $(date +%s) - last_start )) -lt 180 ]; then
    echo "$(date +%T) port closed, no engine, started <3 min ago — waiting" >> "$LOG"; sleep 10
  else
    echo "$(date +%T) starting ONE CarlaUnreal.exe -RenderOffScreen" >> "$LOG"
    last_start=$(date +%s)
    (cd /c/git/Baddle/Carla2 && ./CarlaUnreal.exe -RenderOffScreen > /dev/null 2>&1 &)
    sleep 60
  fi
done
echo "$(date +%T) stop file seen — watchdog exits" >> "$LOG"
