"""tsar_dialogue — ОДИН сквозной прогон мышления, как оно есть после 09-12/13: слово входит как речь (рот учит ухо),
предложение — чанк, повтор углубляет чанк, «что за чем» — ребро `W_asym`, мысль в покое ходит сама, тема читается из
держимых чанков, ночь спускает не подкреплённое. Показ, не гейт: всё, что рот кладёт в ответ, печатается рядом с тем,
что в тот же миг держит ПОЛЕ, — чтобы было видно, откуда ответ: из поля или из нити.

⊗ Прежний царь-прогон (до 09-12) стоял на эмбеддере, графе, аналогиях и think-действиях — снесён с ними. Этот собран
из того, что осталось: `ingest_book` (слова ртом), `chat`, `_think_step` в такте, `run_rem_cycle`.

Что показывает каждый ход (печатается под ответом):
  вход      — неожиданность ⊕ новизна прочитанного (`_last_input_surprise`: чего поле ждало после слова и что пришло)
  тема      — `rt._theme`: держимые чанки глубоким вперёд, потом слова, хабы вон (то, что «о чём:» получает рот)
  чанки     — сколько долговременных чанков держит ядро и три самых глубоких (имя ртом, если дано; члены)
  причинно  — `causal_completion` от последнего услышанного слова: причина ← · следствие → по рёбрам `W_asym`
  всплыло   — строки резонанса гиппокампа с провенансом (читал · говорил собеседник · своя фраза · сам додумался)

Дуга: кто ты → чем занимался (после покоя, где мысль ходила сама) → память и время → мир Меори (введение, сольники) →
причинный кластер Меори (отлив · костры · лодки) → край мира (Дальний камень) → пустота (Альдран не читан) → чувство →
собака тремя предложениями и один повтор (чанк углубляется) → «о чём мы говорили?» (тема ОРГАНА против нити языка) →
провенанс («ты это читал или я рассказывал?») → НОЧЬ (`run_rem_cycle`) → что осталось о Меори → прощание.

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
    """Голос рта узла (метка волны, имя лексемы, имя чанка), иначе адрес как есть."""
    return bc.label(k) or str(k)


def _chunks(bc, top: int = 3) -> tuple[int, list[str]]:
    rows = []
    for key, (depth, _w, _acc) in bc.to_dict()["basins"].items():   # долговременные бассейны — из связки
        if not str(key).startswith("chunk:"):
            continue
        members = [_member_name(mk, bc) for mk in bc.chunk_members(key)][:6]
        rows.append((float(depth), bc.chunk_name(key), members))
    rows.sort(key=lambda r: -r[0])
    out = [f"{w:.2f}{' «' + n + '»' if n else ''} [{' '.join(m)}]" for w, n, m in rows[:top]]
    return len(rows), out


def _causal(rt, bc) -> str:
    lh = rt._last_heard
    if lh is None:
        return "—"
    word, ph = lh
    try:
        c = bc.causal_completion(ph)
    except Exception as e:
        return f"({type(e).__name__})"
    cause = f"{_member_name(c['cause'][0], bc)} ({c['cause'][1]:.2f})" if c["cause"] else f"∅ ({c['cause_ov']:.2f})"
    effect = f"{_member_name(c['effect'][0], bc)} ({c['effect'][1]:.2f})" if c["effect"] else f"∅ ({c['effect_ov']:.2f})"
    return f"{cause} ← «{bc.label(word)}» → {effect}"


def _readout(emit, rt, bc) -> None:
    s = rt._last_input_surprise or {}
    if s:
        emit(f"  вход: неожиданность {s.get('surprise', 0):.2f} · новизна {s.get('novelty', 0):.2f} "
             f"({s.get('new_words', 0)} новых из {s.get('words', 0)} слов)")
    emit(f"  тема: {' '.join(str(x) for x in (rt._theme or [])) or '—'} · держит слов {len(bc.held_keys())}")
    n, rows = _chunks(bc)
    emit(f"  чанки: {n}" + (" · " + " · ".join(rows) if rows else ""))
    emit(f"  причинно: {_causal(rt, bc)}")


def main() -> int:
    emit = _Tee(OUT_PATH)
    t_start = time.perf_counter()
    from api.runtime import Runtime
    from process.rem_cycle import run_rem_cycle
    rt = Runtime(auto_load=False)
    if not rt._llm_active():
        emit("⚠ язык не поднят (LM Studio) — прогон без рта не показателен")
        return 1
    bc = rt.substrate.belief_core

    emit.note("▸ setup: физика себя ⊕ мир Меори читаются ртом… ")
    t0 = time.perf_counter()
    with open(os.path.join(ROOT, "docs", "etalon", "self_physics.md"), encoding="utf-8") as f:
        n_self = rt.ear.ingest_book(f.read(), source="self:physics", max_sentences=80)
    with open(os.path.join(ROOT, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        n_meori = rt.ear.ingest_book(f.read(), source="etalon:meori", max_sentences=200)
    emit.note(f"{time.perf_counter() - t0:.0f}s\n")
    emit(f"# setup: физика себя {n_self} предложений ⊕ Меори {n_meori} — прочитаны ртом за "
         f"{time.perf_counter() - t0:.0f} с; ухо знает {len(rt.ear.hearing._codes)} слов, ядро держит "
         f"{bc.n_nodes} узлов, чанков {sum(1 for k in bc.to_dict()['basins'] if str(k).startswith('chunk:'))}\n")

    # покой: мысль ходит сама (такт), осевшее озвучивается ртом. Итоги боёв — события `settled`, взятые той же
    #   подпиской, что у потока SSE: очередь без предела держит все, тогда как лента событий рантайма обрезана до ста
    emit.note("▸ покой: 150 тактов, мысль идёт сама… ")
    t0 = time.perf_counter()
    n_turns0 = len(rt._chat_turns)
    sub: queue.Queue = queue.Queue()
    rt._event_subscribers.append(sub)
    try:
        rt.tick(150)
    finally:
        rt._event_subscribers.remove(sub)
    settled = []
    while not sub.empty():
        evt = sub.get_nowait()
        if evt["kind"] == "settled":
            settled.append(evt)
    emit.note(f"{time.perf_counter() - t0:.0f}s\n")
    emit(f"## покой ({time.perf_counter() - t0:.0f} с): шагов мысли {sum(int(e['steps']) for e in settled)} · осело итогов "
         f"{len(settled)}")
    for evt in settled[-3:]:
        emit(f"  осело: {' · '.join(str(x) for x in evt['itog'][:5])}")
    for t in rt._chat_turns[n_turns0:]:
        emit(f"  озвучено ({t.get('via', '')}): {str(t.get('text', ''))[:200]}")
    _readout(emit, rt, bc)

    n = len(THREAD)
    for i, (tag, msg) in enumerate(THREAD, 1):
        if msg is None:                                            # ночь
            emit.note(f"▸ [{i}/{n}] {tag}… ")
            t0 = time.perf_counter()
            before = (bc.n_nodes, sum(1 for k in bc.to_dict()['basins'] if str(k).startswith('chunk:')), len(rt.substrate.phase_memory._snapshots))
            summary = run_rem_cycle(rt.substrate, runtime=rt)
            after = (bc.n_nodes, sum(1 for k in bc.to_dict()['basins'] if str(k).startswith('chunk:')), len(rt.substrate.phase_memory._snapshots))
            emit.note(f"{time.perf_counter() - t0:.0f}s\n")
            emit(f"\n### [{i}/{n} · {time.perf_counter() - t0:.0f}s] [{tag}] НОЧЬ (`run_rem_cycle`)")
            emit(f"  узлы {before[0]} → {after[0]} · чанки {before[1]} → {after[1]} · снимки гиппокампа {before[2]} → {after[2]}")
            for k in ("belief", "hippocampus", "hearing"):
                if k in summary:
                    emit(f"  {k}: {summary[k]}")
            _readout(emit, rt, bc)
            continue
        emit.note(f"▸ [{i}/{n}] {tag}… ")
        t0 = time.perf_counter()
        resp, _rid, lines = rt.chat(msg, session_id="tsar")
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
        n_turns1 = len(rt._chat_turns)
        sub = queue.Queue()
        rt._event_subscribers.append(sub)
        try:
            rt.live(dt)
        finally:
            rt._event_subscribers.remove(sub)
        if rt._voice_thread is not None:
            rt._voice_thread.join(timeout=120)
        while not sub.empty():
            evt = sub.get_nowait()
            if evt["kind"] == "settled":
                emit(f"  между ходами осело: {' · '.join(str(x) for x in evt['itog'][:5])}")
        for t in rt._chat_turns[n_turns1:]:
            emit(f"  между ходами озвучено ({t.get('via', '')}): {str(t.get('text', ''))[:200]}")

    emit(f"\n---\nитого {time.perf_counter() - t_start:.0f} с · ходов {sum(1 for _t, m in THREAD if m)} · "
         f"узлов {bc.n_nodes} · чанков {sum(1 for k in bc.to_dict()['basins'] if str(k).startswith('chunk:'))} · слов у уха {len(rt.ear.hearing._codes)} · "
         f"стенограмма {os.path.relpath(OUT_PATH, ROOT)}")
    emit.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
