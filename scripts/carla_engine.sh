#!/bin/bash
# scripts/carla_engine.sh — a FRESH engine for every leg (Igor 10-03: «нельзя запускать несколько прогонов без перезапуска движка,
# он падает»). CARLA leaks across clients (camera listen, traffic manager, reloaded worlds — carla issues #7156 #2781 #6122) and our
# engine hung or voided after a few legs in a row. So a chain does not keep one engine alive (`carla_watchdog.sh`); it sources this
# file and calls `engine_fresh` before each leg and `engine_down` after it.
# Laws kept from the watchdog (09-16, fifteen UE instances froze the machine): never start while any Carla process exists; at most
# one start per 3 minutes; one chain at a time (lock dir); every decision logged.
#   usage in a chain:  . /c/git/Baddle/scripts/carla_engine.sh "$LOG";  engine_fresh || …;  <leg>;  engine_down
export PATH="/usr/bin:/mingw64/bin:$PATH"
ENGINE_LOG="${1:-$TEMP/baddle_carla_engine.log}"
ENGINE_LOCK="$TEMP/baddle_carla_lock"
ENGINE_LAST="$TEMP/baddle_carla_last_start"
PYC=/c/git/Baddle/.venv-carla10/Scripts/python.exe

_elog() { echo "$(date +%T) [engine] $*" >> "$ENGINE_LOG"; }
_running() { tasklist 2>/dev/null | grep -qi "CarlaUnreal"; }
_port_open() { "$PYC" -c "import socket,sys; s=socket.socket(); s.settimeout(1.5); sys.exit(0 if s.connect_ex(('127.0.0.1',2000))==0 else 1)"; }
_world_ready() { "$PYC" -c "import carla; c=carla.Client('127.0.0.1',2000); c.set_timeout(20.0); c.get_world().get_map().name" > /dev/null 2>&1; }

engine_lock() {   # one chain owns the engine; a watchdog must not be running beside it
  if ! mkdir "$ENGINE_LOCK" 2>/dev/null; then _elog "another chain holds $ENGINE_LOCK — refuse"; return 1; fi
  trap 'engine_down; rmdir "$ENGINE_LOCK" 2>/dev/null' EXIT
  touch "$TEMP/baddle_carla_stop"            # a watchdog, if any, exits and does not restart what we kill
  return 0
}

engine_down() {   # kill by exact names, wait until no Carla process is left
  _running || return 0
  _elog "down"
  taskkill //F //T //IM CarlaUnreal.exe > /dev/null 2>&1
  taskkill //F //T //IM CarlaUnreal-Win64-Shipping.exe > /dev/null 2>&1
  for k in $(seq 1 30); do _running || { _elog "down after ${k} s"; return 0; }; sleep 1; done
  _elog "⚠ a Carla process survived taskkill"; return 1
}

engine_fresh() {  # → 0 when a fresh world answers; one start, then up to 3 min to open
  engine_down || return 1
  local last now wait
  last=$(cat "$ENGINE_LAST" 2>/dev/null || echo 0); now=$(date +%s); wait=$(( 180 - (now - last) ))
  if [ "$wait" -gt 0 ]; then _elog "last start $((now - last)) s ago — wait ${wait} s"; sleep "$wait"; fi
  # the world's look is declared here, not left in the engine's user folder (09-28: no Lumen, no virtual shadows)
  mkdir -p "$LOCALAPPDATA/CarlaUnreal/Saved/Config/Windows"
  cp /c/git/Baddle/scripts/carla_engine.ini "$LOCALAPPDATA/CarlaUnreal/Saved/Config/Windows/Engine.ini"
  date +%s > "$ENGINE_LAST"
  _elog "start ONE CarlaUnreal.exe -RenderOffScreen"
  (cd /c/git/Baddle/Carla2 && ./CarlaUnreal.exe -RenderOffScreen > /dev/null 2>&1 &)
  for k in $(seq 1 36); do
    sleep 5
    _running || { _elog "⚠ the engine died while opening (${k}·5 s)"; return 1; }
    if _port_open && _world_ready; then _elog "ready after $((k * 5)) s"; return 0; fi
  done
  _elog "⚠ not ready in 180 s — down"; engine_down; return 1
}
