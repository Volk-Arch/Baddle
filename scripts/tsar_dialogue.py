"""tsar_dialogue — ОДИН сквозной прогон мышления, как оно есть после 09-12/13: слово входит как речь (рот учит ухо),
предложение — целое, повтор копит его сумму, «что за чем» — ребро среды `E`, мысль в покое ходит сама, тема — звезда
держимого, ночь (навязанная, `NIGHT_S`) масштабирует синапсы к суммам сборок. Показ, не гейт: всё, что рот кладёт в ответ,
печатается рядом с тем, что в тот же миг держит ПОЛЕ, — чтобы было видно, откуда ответ: из поля или из нити.

⊗ Прежний царь-прогон (до 09-12) стоял на эмбеддере, графе, аналогиях и think-действиях — снесён с ними. Этот собран
из того, что осталось: `Runtime.hear` (слова ртом), `chat`, поток среды (`Runtime.live`), ночь (`Runtime.sleep`).

Что показывает каждый ход (печатается под ответом):
  тема      — `rt.theme()`: звезда держимого (то, что «о чём:» получает рот)
  чанки     — сколько целых держит среда и три самых крепких — когерентной массой суммы (|сумма|/√n — полных предъявлений;
              члены; имени у целого нет)
  всплыло   — строки резонанса гиппокампа с провенансом (читал · говорил собеседник · своя фраза · сам додумался)

Дуга: кто ты → чем занимался (после покоя, где мысль ходила сама) → память и время → мир Меори (введение, сольники) →
причинный кластер Меори (отлив · костры · лодки) → край мира (Дальний камень) → пустота (Альдран не читан) → чувство →
собака тремя предложениями и один повтор (сумма целого копится) → «о чём мы говорили?» (тема ОРГАНА против нити языка) →
провенанс («ты это читал или я рассказывал?») → НОЧЬ (`Runtime.sleep`, `NIGHT_S`) → что осталось о Меори → прощание → ПОКОЙ
ПОСЛЕ
СВОИХ ФРАЗ — единственный гейт прогона (пре-рег. 10-14): 120 с стенных часов, свои фразы — события `thought`; Е1 своих
фраз ≥ 2; Е2 доля эха по соседним парам (≥ половины меток итога следующей — среди слов прошлой длиннее трёх букв, правило
содержательных слов `record_judge talk`) ≤ ½ при ≥ 1 паре; темп — печать (его держит один рот, числа биологии нет).

Run (LM Studio ⊕ piper): PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/tsar_dialogue.py
Стенограмма течёт в scripts/tsar_out.md по ходу; курируется в docs/tsar-dialogue.md.
"""
from __future__ import annotations

import faulthandler
import os
import queue
import sys
import time

os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
faulthandler.dump_traceback_later(2400, exit=True)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_PATH = os.path.join(ROOT, "scripts", "tsar_out.md")

THREAD = [
    ("self",          "привет) ты вообще кто такой?"),
    ("did",           "а до меня, сам по себе, ты чем занимался?"),
    ("seed",          "я вот всё время думаю про память и про то, как быстро идёт время"),
    ("meori-intro",   "расскажи, что ты вообще знаешь про мир Меори?"),
    ("meori-кто",     "а кто такие сольники, чем они живут?"),
    ("causal-отлив",  "почему у меори бывает большой отлив?"),
    ("causal-костры", "зачем меори жгут костры из светоросли?"),
    ("causal-лодки",  "почему лодки у меори сделаны плоскими?"),
    ("edge",          "что лежит за Дальним камнем, в глубокой воде?"),
    ("void",          "а про стеклодувов Альдрана что знаешь?"),
    ("felt",          "если честно, мне сейчас тяжело и тревожно"),
    ("dog-1",         "кстати, я недавно завёл себе собаку"),
    ("dog-2",         "это рыжий корги, зовут его Пушкин"),
    ("dog-3",         "теперь каждое утро гуляю с собакой в парке"),
    ("dog-repeat",    "я недавно завёл себе собаку"),
    ("theme",         "о чём мы с тобой говорили?"),
    ("provenance",    "про меори — ты это где-то читал или я тебе рассказывал?"),
    ("night",         None),
    ("after-night",   "что у тебя осталось о меори после ночи?"),
    ("close",         "спасибо, что ты рядом"),
]


class _Tee:
    """stdout (flushed → live) ⊕ стенограмма, дописываемая по ходу (flushed → читаема, даже если прогон убит)."""

    def __init__(self, path):
        self._f = open(path, "w", encoding="utf-8")

    def __call__(self, line: str = "") -> None:
        print(line, flush=True)
        self._f.write(line + "\n")
        self._f.flush()

    def note(self, msg: str) -> None:
        sys.stdout.write(msg)
        sys.stdout.flush()

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


def _member_name(k, bc) -> str:
    """Голос рта узла (метка волны, имя лексемы), иначе адрес как есть."""
    return bc.label(k) or str(k)


def _chunks(bc, top: int = 3) -> tuple[int, list[str]]:
    """Целые среды по связке: сколько их и `top` самых крепких — когерентной массой суммы (|сумма|/√n)."""
    import numpy as np
    d = bc.to_dict()
    rows = []
    for key in d["nodes"]:
        if not str(key).startswith("chunk:"):
            continue
        re, im = d["sums"][key] if key in d["sums"] else ([0.0], [0.0])
        members = [_member_name(mk, bc) for mk in bc.chunk_members(key)][:6]
        rows.append((float(np.linalg.norm(np.asarray(re) + 1j * np.asarray(im))) / float(np.sqrt(bc.n)), members))
    rows.sort(key=lambda r: -r[0])
    out = [f"{w:.2f} [{' '.join(m)}]" for w, m in rows[:top]]
    return len(rows), out


def _readout(emit, rt, bc) -> None:
    emit(f"  тема: {' '.join(str(x) for x in (rt.theme() or [])) or '—'} · держит слов {len(bc.held_keys())}")
    n, rows = _chunks(bc)
    emit(f"  чанки: {n}" + (" · " + " · ".join(rows) if rows else ""))


def _quiet(emit, rt) -> None:
    """Покой после своих фраз (пре-рег. 10-14): стенные часы 120 с, свои фразы — события `thought` → Е1, Е2, темп."""
    from house.laws import HALF_SATURATED
    emit.note("▸ покой после своих фраз: 120 с стенки… ")
    rt.start_wall_clock()
    sub: queue.Queue = queue.Queue()
    rt.subscribe(sub)
    time.sleep(120.0)
    rt.unsubscribe(sub)
    rt.stop_wall_clock()
    if rt.voice_thread is not None:
        rt.voice_thread.join(timeout=120)
    said = []
    while not sub.empty():
        evt = sub.get_nowait()
        if evt["kind"] == "thought":
            said.append((str(evt["text"]), [str(x).lower() for x in evt["itog"]]))
    emit.note("готово\n")
    pairs = list(zip(said, said[1:]))

    def echo(prev, nxt) -> bool:
        words = {w.strip(".,!?»«").lower() for w in prev[0].split() if len(w) > 3}
        return bool(nxt[1]) and 2 * sum(1 for x in nxt[1] if x in words) >= len(nxt[1])
    e2 = sum(1 for a, b in pairs if echo(a, b)) / len(pairs) if pairs else float("nan")
    emit(f"\n### покой после своих фраз (120 с стенки): своих фраз {len(said)} · {len(said) / 2.0:.1f} в минуту")
    for text, itog in said:
        emit(f"  своё: {text[:200]}   ← {' · '.join(itog[:5])}")
    emit(f"  Е1 своих фраз {len(said)} (бар ≥ 2): {'PASS' if len(said) >= 2 else 'FAIL'}")
    emit(f"  Е2 доля эха {e2:.2f} на {len(pairs)} пар (бар ≤ {HALF_SATURATED}, пар ≥ 1): "
         f"{'PASS' if pairs and e2 <= HALF_SATURATED else 'FAIL'}")


def main() -> int:
    emit = _Tee(OUT_PATH)
    t_start = time.perf_counter()
    from house.runtime import Runtime
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from checks import NIGHT_S
    rt = Runtime(auto_load=False)
    if not rt.llm_gateway.active():
        emit("⚠ язык не поднят (LM Studio) — прогон без рта не показателен")
        return 1
    bc = rt.substrate.belief_core

    emit.note("▸ setup: физика себя ⊕ мир Меори читаются ртом… ")
    t0 = time.perf_counter()
    with open(os.path.join(ROOT, "docs", "etalon", "self_physics.md"), encoding="utf-8") as f:
        n_self = rt.hear(f.read(), source="self:physics", max_sentences=80)["sentences"]
    rt.hear_out()                                                  # голоса разные звучат разом — вторая книга после первой
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        n_meori = rt.hear(f.read(), source="etalon:meori", max_sentences=200)["sentences"]
    rt.hear_out()                                                  # книга звучит своё время мира
    emit.note(f"{time.perf_counter() - t0:.0f}s\n")
    emit(f"# setup: физика себя {n_self} предложений ⊕ Меори {n_meori} — прочитаны ртом за "
         f"{time.perf_counter() - t0:.0f} с; ухо знает {len(rt.ear.to_dict()['codes'])} слов, ядро держит "
         f"{int(bc.live.sum())} узлов, целых {_chunks(bc)[0]}\n")

    # покой: мысль течёт сама (поток среды), осевшее озвучивается ртом. Итоги боёв — события `settled`, взятые той же
    #   подпиской, что у потока SSE: очередь без предела держит все, тогда как лента событий рантайма обрезана до ста
    emit.note("▸ покой: 30 с мира, мысль идёт сама… ")
    t0 = time.perf_counter()
    n_turns0 = len(rt.talk.turns)
    sub: queue.Queue = queue.Queue()
    rt.subscribe(sub)
    try:
        rt.live(30.0)
    finally:
        rt.unsubscribe(sub)
    settled = []
    while not sub.empty():
        evt = sub.get_nowait()
        if evt["kind"] == "settled":
            settled.append(evt)
    emit.note(f"{time.perf_counter() - t0:.0f}s\n")
    emit(f"## покой ({time.perf_counter() - t0:.0f} с): шагов мысли {sum(len(e['path']) for e in settled)} · осело итогов "
         f"{len(settled)}")
    for evt in settled[-3:]:
        emit(f"  осело: {' · '.join(str(x) for x in evt['itog'][:5])}")
    for t in rt.talk.turns[n_turns0:]:
        emit(f"  озвучено ({t.get('via', '')}): {str(t.get('text', ''))[:200]}")
    _readout(emit, rt, bc)

    n = len(THREAD)
    voiced_between = 0                                             # роадмап VI·23: ходов, после которых озвучен свой итог
    for i, (tag, msg) in enumerate(THREAD, 1):
        if msg is None:                                            # ночь
            emit.note(f"▸ [{i}/{n}] {tag}… ")
            t0 = time.perf_counter()
            before = (int(bc.live.sum()), _chunks(bc)[0], len(rt.substrate.hippocampus))
            summary = rt.sleep(NIGHT_S)
            after = (int(bc.live.sum()), _chunks(bc)[0], len(rt.substrate.hippocampus))
            emit.note(f"{time.perf_counter() - t0:.0f}s\n")
            emit(f"\n### [{i}/{n} · {time.perf_counter() - t0:.0f}s] [{tag}] НОЧЬ (`Runtime.sleep`, {NIGHT_S / 3600.0:.0f} ч)")
            emit(f"  узлы {before[0]} → {after[0]} · целые {before[1]} → {after[1]} · эпизоды гиппокампа {before[2]} → "
                 f"{after[2]} · давление сна {summary['pressure'][0]:.3f} → {summary['pressure'][1]:.3f}")
            _readout(emit, rt, bc)
            continue
        emit.note(f"▸ [{i}/{n}] {tag}… ")
        t0 = time.perf_counter()
        resp, _rid, lines = rt.chat(msg)
        dt = time.perf_counter() - t0
        emit.note(f"{dt:.0f}s\n")
        body = (resp or "").strip()
        born = None
        if "[возник вопрос]" in body:
            body, born = [s.strip() for s in body.split("[возник вопрос]", 1)]
        emit(f"\n### [{i}/{n} · {dt:.0f}s] [{tag}] ты: {msg}")
        emit(f"BADDLE: {body}")
        if born:
            emit(f"↳[возник вопрос]: {born}")
        for ln in (lines or [])[:3]:
            emit(f"  всплыло: {str(ln).strip()[:200]}")
        _readout(emit, rt, bc)
        # между ходами идёт время мира — столько, сколько ход занял на стенке, как у сервера со стенными часами: пока
        #   рот отвечал, поле жило (мысль ходила, окно остывало, химия возвращалась); осевшее и озвученное за это время
        #   печатается, и следующий ход ждёт озвучивания
        n_turns1 = len(rt.talk.turns)
        sub = queue.Queue()
        rt.subscribe(sub)
        try:
            rt.live(dt)
        finally:
            rt.unsubscribe(sub)
        if rt.voice_thread is not None:
            rt.voice_thread.join(timeout=120)
        while not sub.empty():
            evt = sub.get_nowait()
            if evt["kind"] == "settled":
                emit(f"  между ходами осело: {' · '.join(str(x) for x in evt['itog'][:5])}")
        for t in rt.talk.turns[n_turns1:]:
            emit(f"  между ходами озвучено ({t['via']}): {str(t['text'])[:200]}")
        voiced_between += any(t["via"] == "settled_thought" for t in rt.talk.turns[n_turns1:])

    emit(f"\nVI·23 между ходами озвучен ≥ 1 свой итог: после {voiced_between} из {sum(1 for _t, m in THREAD if m)} ходов")
    _quiet(emit, rt)
    emit(f"\n---\nитого {time.perf_counter() - t_start:.0f} с · ходов {sum(1 for _t, m in THREAD if m)} · "
         f"узлов {int(bc.live.sum())} · целых {_chunks(bc)[0]} · слов у уха {len(rt.ear.to_dict()['codes'])} · "
         f"стенограмма {os.path.relpath(OUT_PATH, ROOT)}")
    emit.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
