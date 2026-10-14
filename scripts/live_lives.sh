#!/bin/bash
# scripts/live_lives.sh — THE LIVES JUDGE (roadmap III · 6: the series of legs lives in scripts/; principles «Как судить»: does the
# body learn — a chain of lives judges it, every life wakes from the bundle of its previous one). One body: life 1 wakes BARE (no
# bundle, no teacher), each next life wakes from the previous life's bundle; a FRESH engine per life (`carla_engine.sh`).
#   usage: live_lives.sh <tree> <results dir> [lives=5] [seconds=120]
#     <tree> — a snapshot of the repo (git archive into %TEMP%) WITH a junction .venv-carla10 → C:\git\Baddle\.venv-carla10
#     extra env passes through to every life (e.g. CL_TALK=1 — the mouth talks while the body drives)
#   then: .venv/Scripts/python.exe scripts/lives_judge.py <results dir>
export PATH="/usr/bin:/mingw64/bin:$PATH"
TREE="$1"; R="$2"; N="${3:-5}"; SEC="${4:-120}"
[ -n "$TREE" ] && [ -n "$R" ] || { echo "usage: live_lives.sh <tree> <results dir> [lives] [seconds]"; exit 2; }
cd "$TREE" || exit 1
[ -x "$TREE/.venv-carla10/Scripts/python.exe" ] || { echo "no .venv-carla10 in $TREE (make the junction)"; exit 1; }
PY=/c/git/Baddle/.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
mkdir -p "$R"; LOG="$R/lives.log"; : > "$LOG"
. /c/git/Baddle/scripts/carla_engine.sh "$LOG"; engine_lock || exit 1
life() {  # k
  engine_fresh || { echo "$(date +%T) life $1 engine never ready" >> "$LOG"; return 1; }
  if [ "$1" -eq 1 ]; then W=""; C="1"; else W="$R/life$(( $1 - 1 )).json"; C=""; fi
  echo "$(date +%T) life $1 · $SEC s · wakes from ${W:-bare}" >> "$LOG"
  CL_CHAIN=$C CL_WARM=$W CL_SAVE_OWN="$R/life$1.json" CL_SPAWN="${CL_SPAWN:-82}" CL_ROUTE="${CL_ROUTE:-Straight}" \
    BADDLE_LIGHTS="${BADDLE_LIGHTS:-0}" CL_TRAFFIC="${CL_TRAFFIC:-12}" CL_ONLY=substrate CL_SECONDS="$SEC" CL_COLD_PLACES=1 \
    CL_OBSTACLE="${CL_OBSTACLE:-40:0.0}" "$PY" scripts/lived_judge_probe.py > "$R/life$1_own.log" 2>&1
  rc=$?; engine_down; echo "$(date +%T) life $1 EXIT $rc" >> "$LOG"
  grep "связка\|^substrate \|чем коснулось\|ЭЛЕМЕНТАРНО\|РАЗГОВОР\|СТОЯ\|РУКИ\|ТАКТ\|объезд:\|мозжечок:\|Traceback\|Error" "$R/life$1_own.log" \
    | sed "s/^/  [life$1] /" >> "$LOG"
  mp=$(grep -o "след руля: .*pkl" "$R/life$1_own.log" | sed "s/след руля: //" | tr '\' '/')
  if [ -n "$mp" ] && [ -f "$mp" ]; then cp "$mp" "$R/life$1_motor.pkl"; fi
  raw=$(grep -o "сырьё ноги: .*" "$R/life$1_own.log" | head -1 | sed "s/сырьё ноги: //" | tr '\' '/')
  pl=$(echo "$raw" | awk -F' · ' '{print $1}'); tk=$(echo "$raw" | awk -F' · ' '{print $3}')
  if [ -n "$pl" ] && [ -f "$pl" ]; then cp "$pl" "$R/life$1_pose.csv"; fi      # лог позы хоста — сырьё судьи
  if [ -n "$tk" ] && [ -f "$tk" ]; then cp "$tk" "$R/life$1_tact.pkl"; fi      # такт: стенки, ожидания замков, «глаз взял»
  [ -f "$R/life$1.json" ] || { echo "  life $1: no bundle saved — the chain stops" >> "$LOG"; return 1; }
  return 0
}
for k in $(seq 1 "$N"); do life "$k" || break; done
echo "$(date +%T) done" >> "$LOG"
