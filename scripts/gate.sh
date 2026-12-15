#!/bin/bash
# БЫСТРЫЙ УРОВЕНЬ судей — на каждую правку, ~10 мин стенки: проводка ⊕ организм ⊕ имена в волнах ⊕ мысль частями ⊕ lived на
# кольце, по четыре процесса на видеокарте. Полный уровень (имена записи на шести траекториях, lived 2048, места,
# determinism, ухо, такт один) — перед коммитом.  usage: bash scripts/gate.sh [папка логов]
# RJ — чем звать судью записи (по умолчанию scripts/record_judge.py этого дерева; записи — в его media/)
cd "$(dirname "$0")/.." || exit 1
PY=${PY:-.venv/Scripts/python.exe}
[ -x "$PY" ] || PY=/c/git/Baddle/.venv/Scripts/python.exe
O=${1:-$(mktemp -d)}
mkdir -p "$O"
export PYTHONIOENCODING=utf-8 BADDLE_AUTO_LOAD=0
run() { name=$1; shift; "$@" > "$O/$name.log" 2>&1; }
run static "$PY" scripts/check.py static
(run organism "$PY" scripts/check.py organism) &
(run names "$PY" scripts/check.py names) &
(THOUGHT_PARTS=medium,causal run thought_a "$PY" scripts/check.py thought) &
(THOUGHT_PARTS=theme,void,echo run thought_b "$PY" scripts/check.py thought) &
wait
(THOUGHT_PARTS=walk run thought_c "$PY" scripts/check.py thought) &
(THOUGHT_PARTS=body run thought_d "$PY" scripts/check.py thought) &
(RT_SET=carla_ring_0919 run lived ${RJ:-"$PY" scripts/record_judge.py} lived) &
wait
for f in "$O"/*.log; do
  echo "$(basename "$f" .log): $(grep -h 'ВСЁ ПРОШЛО\|НЕ ПРОШЛО\|Traceback' "$f" | tail -1)"
  grep -h "FAIL" "$f" | cut -c1-200
done
echo "логи: $O"
