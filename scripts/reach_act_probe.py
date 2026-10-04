"""ДОХОДИТ ЛИ ОРГАН ДО АКТА — какие величины субстрат считает, но НЕ действует ими.

⊗⊗⊗⊗ ПОВОД (хэндофф 08-09, счётом): «до акта доходит ОДНА НОГА ИЗ ЧЕТЫРЁХ» — мотор читает два
числа, оба от поля; вигор не читает НИКТО; зрение «что дальше» доходит до точности канала, тело —
до чувства и взгляда. И там же назван вопрос, которого не задаёт НИ ОДИН прибор проекта:
**«ЧЕЙ ПОТРЕБИТЕЛЬ УМЕР»**. `wiring_probe` смотрит «есть ли читатель», `cohesion_probe` — «кто чей
`self` читает», `dead_name_probe` — «кого не зовут». Ни один не спрашивает, ДОХОДИТ ЛИ величина до
того, чем субстрат действует на мир.

## ⊙⊙⊙⊙ ВЕЛИЧИНА (названа ДО замера)

Потребитель — решение «какого сцепления не хватает». Он живёт НЕ числом читателей, а **длиной пути
до ВЫХОДА**: орган, от которого нет пути к акту, не участвует в поведении, сколько бы раз его ни
прочли. ⇒ мера = достижимость выхода по графу «величина влияет на величину».

  · УЗЕЛ    — имя атрибута (`.attr` где угодно): величина, у которой есть имя;
  · РЕБРО   — X → Y, если СУЩЕСТВУЕТ функция, которая читает X и пишет Y;
  · ВЫХОД   — функция, которая ДЕЙСТВУЕТ: пишет команду мотора, зовёт `_record_action(command=)`,
              говорит, двигает взгляд или рисует. Всё, что она читает, — достигает акта.

⚠ ФУНКЦИЯ БЕРЁТСЯ ЧЁРНЫМ ЯЩИКОМ: считается, что всё читаемое влияет на всё записываемое. Это даёт
ЛИШНИЕ рёбра, то есть мера ЗАВЫШАЕТ связность ⇒ **«не достигает» есть надёжный вывод, а
«достигает» — нет**. Прибор честен ровно в ту сторону, ради которой построен.

## ПРЕ-РЕГИСТРАЦИЯ (бар проговорён)

Известно из 08-09: `pedal` и `v_open` ДОХОДИЛИ (обе ноги поля), вигор (`_pace_floor`) — НЕТ.
⊗ 09-13: поля вождения нет с 08-28, `pedal` в дереве не существует — канарейка «доходит» держала прибор
сломанным две недели, и список никто не читал. ⊗ 09-14: `_lived_turn` (канарейка 09-13) и вигор `_pace_floor`
снесены вместе с упреждением взгляда и репером маршрута — их читателями. Живая нога, что заведомо доходит:
`_motor_steer` — состояние самого руля (`_motor_emit`). Заведомо НЕ доходит — синтетический модуль `_CANARY_SRC`,
разобранный тем же проходом, что и организм: его акт пишет команду мотора из `_reach_canary_cmd` и тут же пишет
`_reach_canary_side`, которую читает только показ (форма вигора: записано внутри мотора, мотором не прочитано).
Заведомо недоходящую величину организм держать не обязан — поэтому она подложена (⚠ «тема поля» в канарейки не
годится: всё, что идёт в рот, доходит до руля через химию → энергию → размах блуждания).
⇒ канарейки: `_motor_steer` и `_reach_canary_cmd` обязаны оказаться в достигающих, `_reach_canary_side` — вне их.
Прибор, у которого наоборот, сломан, и списку ниже верить нельзя.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/reach_act_probe.py
     RA_FULL=1 — печатать все имена
"""
from __future__ import annotations

import ast
import os
import sys
from collections import defaultdict, deque

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

FULL = os.environ.get("RA_FULL", "") == "1"
SKIP = {"__pycache__", "worktrees", ".venv", ".venv-carla10", ".git", "media", "data",
        "metadrive-src", "node_modules", ".claude", "Carla2"}
ORGANISM = ("api", "house", "vision", "hearing", "body", "memory", "chem", "speech", "world")

#: ЧЕМ СУБСТРАТ ДЕЙСТВУЕТ НА МИР. Список объявлен явно — это не «важные имена», а ВЫХОДЫ:
#: за ними мира больше нет, дальше только среда. Слова рта уходят наружу вызовом языка (`_call_api`).
ACT_WRITES = {"_motor_steer", "_motor_throttle"}
ACT_CALLS = {"_record_action", "say", "speak", "_say_text", "draw", "write", "_call_api",
             "push_command", "apply_control"}
#: ⊙ Взгляд — тоже акт (саккада есть действие), но ОТДЕЛЬНЫЙ: орган, доходящий только до взгляда,
#: участвует в восприятии, а не в поведении. Печатается отдельной строкой, а не смешивается.
#: ⊗ ИМЕНА ВЫХОДА ПРОВЕРЯЮТСЯ ПО ДЕРЕВУ, А НЕ БЕРУТСЯ ИЗ ПАМЯТИ: первая редакция взяла
#: `_look_target`/`_gaze`/`_fixation` из хэндоффа, и ни одного из них в коде НЕТ — секция «доходят
#: до взгляда» печатала ноль не потому, что таких органов нет, а потому что список был выдуман.
GAZE_WRITES = {"_gaze"}


#: ⊙⊙ У ПРОЕКТА УЖЕ ЕСТЬ КОНВЕНЦИЯ ДЛЯ ЭТОГО СЛУЧАЯ: `⊙окно` в строке присваивания значит
#: «публикация СДЕЛАНА ДЛЯ ПРИБОРА» — величина действует локальной переменной, а имя выставлено
#: наружу, чтобы проба могла посмотреть. Проверено на `_last_body_pe`: невязка возвращается в
#: `_appraise` (NE/ACh), то есть механизм ЖИВ, а публикация — окно. Прибор, не знающий конвенции,
#: объявлял такие имена потерянными проводами.
WINDOW_MARK = "⊙окно"


def declared_windows() -> set[str]:
    """Имена, чья публикация ПОМЕЧЕНА как окно для прибора."""
    import re as _re
    out: set[str] = set()
    for p in walk_files():
        try:
            for ln in open(p, encoding="utf-8"):
                if WINDOW_MARK in ln:
                    m = _re.search(r"self\.([A-Za-z_][A-Za-z_0-9]*)\s*=", ln)
                    if m:
                        out.add(m.group(1))
        except OSError:
            continue
    return out


def walk_files():
    for root in ORGANISM:
        base = os.path.join(_ROOT, root)
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, names in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in SKIP]
            for n in names:
                if n.endswith(".py"):
                    yield os.path.join(dirpath, n)


#: ⊙ КАНАРЕЙКА «НЕ ДОХОДИТ» — синтетический модуль, разобранный ТЕМ ЖЕ проходом, что и организм (`sources`). Его акт
#: пишет команду мотора из `_reach_canary_cmd` и тут же пишет `_reach_canary_side`, которую читает только показ —
#: форма вигора: записано внутри мотора, мотором не прочитано. Мера обязана поставить `_reach_canary_cmd` в
#: достигающие, а `_reach_canary_side` — вне их; имена канарейки не судятся (`CANARY_PREFIX`).
_CANARY_SRC = '''
class _ReachCanary:
    def _reach_canary_act(self):
        self._motor_steer = self._reach_canary_cmd
        self._reach_canary_side = self._reach_canary_cmd

    def _reach_canary_show(self):
        return {"side": self._reach_canary_side}
'''
CANARY_PREFIX = "_reach_canary"


def sources():
    """(путь, дерево) — файлы организма, за ними канарейка тем же разбором."""
    for p in walk_files():
        try:
            tree = ast.parse(open(p, encoding="utf-8").read())
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        yield os.path.relpath(p, _ROOT).replace(os.sep, "/"), tree
    yield "scripts/reach_act_probe.py#canary", ast.parse(_CANARY_SRC)


def scan():
    """(рёбра X→Y) ⊕ (имена, читаемые действующими функциями) ⊕ (все публикуемые имена)."""
    edges: dict[str, set[str]] = defaultdict(set)
    facts: dict[str, tuple] = {}
    acting: list[str] = []
    gazing: list[str] = []
    telling: list[str] = []          # функции, чей выход уходит ЧЕЛОВЕКУ (роуты)
    reach_seed: set[str] = set()
    gaze_seed: set[str] = set()
    written: dict[str, str] = {}
    read_any: set[str] = set()
    for rel, tree in sources():
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            reads: set[str] = set()
            writes: set[str] = set()
            calls: set[str] = set()
            published: set[str] = set()
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Attribute):
                    (writes if isinstance(sub.ctx, ast.Store) else reads).add(sub.attr)
                    #: ⊗ СУДИМ ПУБЛИКАЦИИ ОРГАНОВ, А НЕ ВСЯКОЕ ИМЯ. Без этого в списке «не доходят»
                    #: оказались `_PROSPECTIVE_MIN_SAMPLES`, `_R`, `_S` — константы модулей и
                    #: локальные поля чужих объектов. Величина органа — это `self.X = …`.
                    if isinstance(sub.ctx, ast.Store) and isinstance(sub.value, ast.Name)                             and sub.value.id == "self":
                        published.add(sub.attr)
                elif isinstance(sub, ast.Call):
                    f = sub.func
                    calls.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))
                    #: ⊗ ИМЯ, ЗАДАННОЕ СТРОКОЙ, НЕВИДИМО ДЛЯ `ast.Attribute` — и первая редакция
                    #: провалила собственную канарейку именно тут: `pedal` доходит до мотора как
                    #: `getattr(_fld3, "pedal", 0.0)`, то есть ЕДИНСТВЕННЫМ живым путём, которого
                    #: прибор не видел. Тот же урок был усвоен утром в `cohesion_probe` и НЕ
                    #: перенесён сюда — правило переносится вместе с мерой, а не остаётся в файле.
                    if isinstance(f, ast.Name) and f.id in ("getattr", "setattr", "hasattr") \
                            and len(sub.args) >= 2 and isinstance(sub.args[1], ast.Constant) \
                            and isinstance(sub.args[1].value, str):
                        (writes if f.id == "setattr" else reads).add(sub.args[1].value)
            read_any |= reads
            for w in published:
                written.setdefault(w, f"{rel}:{fn.lineno}")
            #: ⊗ ОДНО ИМЯ — ОДИН УЗЕЛ, И ЭТО ОБЪЕДИНЕНИЕ, А НЕ ПОСЛЕДНИЙ. Вызовы разбираются голым
            #: именем (`self.x.step(…)` → `step`), а `step` в дереве несколько (поле · файлы вещей ·
            #: часы); присваивание оставляло факты ПОСЛЕДНЕГО, и цепочка через любой другой рвалась
            #: молча. Поймано сносом скана: телесный угол клетки (`InnerEye._area`) доходил до акта
            #: через `percept`, а после сноса — только через `InnerEye.step`, чьи факты затёр чужой
            #: `step`. Мера и без того ЗАВЫШАЕТ связность — объединение честнее потери ребра.
            r0, w0, c0 = facts.get(fn.name, (set(), set(), set()))
            facts[fn.name] = (r0 | reads, w0 | writes, c0 | calls)
            #: ⊗ В SEED ИДУТ ТОЛЬКО ЧТЕНИЯ. Первая редакция сыпала туда и `writes`, и вторая
            #: канарейка сразу поймала: вигор (`_pace_floor`) ЗАПИСЫВАЕТСЯ внутри мотора, но
            #: мотором не читается («его читают пробы» — сказано прямо в коде), а прибор объявил
            #: его достигающим акта. Записанное функцией ей ПОБОЧНО; влияет на акт лишь то, ЧЕМ
            #: она пользуется.
            if (writes & ACT_WRITES) or (calls & ACT_CALLS):
                acting.append(fn.name)
            if writes & GAZE_WRITES:
                gazing.append(fn.name)
            #: ⊙ ТРЕТИЙ ВЫХОД — ЧЕЛОВЕК. Проверено на живом примере: `_axis_drift_stats`
            #: (наблюдатель длинных периодов) доходит до `recent_observations` → UI-роутов и
            #: НЕ доходит до команды. Это законная категория, а не потерянный провод: величина
            #: для отчёта. Без неё список «не доходят» смешивал бы «показано человеку» с «никуда».
            if rel.startswith("api/routes/"):
                telling.append(fn.name)

    #: ⊗⊗⊗ ВЛИЯНИЕ ЧЕРЕЗ ВОЗВРАТ И ВЫЗОВ БЫЛО НЕВИДИМО — самый крупный дефект этой меры. Функция
    #: читает величину и ВОЗВРАЩАЕТ результат, а вызывающий им действует; граф же связывал только
    #: «прочёл ⊕ записал атрибут» ⇒ все пороги и гейты (`if len(...) < self._MIN_SAMPLES`) выходили
    #: «не доходящими». ⇒ чтения ПОДНИМАЮТСЯ вверх по графу вызовов до неподвижной точки.
    eff = {n: set(r) for n, (r, _w, _c) in facts.items()}
    for _ in range(6):                       # глубина цепочки вызовов; сходится обычно за 3-4
        grew = False
        for n, (_r, _w, cs) in facts.items():
            for c in cs:
                if c in eff and not eff[c] <= eff[n]:
                    eff[n] |= eff[c]
                    grew = True
        if not grew:
            break
    for n, (_r, w, _c) in facts.items():
        for r in eff.get(n, ()):
            edges[r] |= w
    for n in acting:
        reach_seed |= eff.get(n, set())
    for n in gazing:
        gaze_seed |= eff.get(n, set())
    tell_seed: set[str] = set()
    for n in telling:
        tell_seed |= eff.get(n, set())
    return edges, reach_seed, gaze_seed, tell_seed, written, read_any


def closure(edges: dict[str, set[str]], seed: set[str]) -> set[str]:
    """Всё, что влияет на seed — обход НАЗАД по рёбрам."""
    back: dict[str, set[str]] = defaultdict(set)
    for x, ys in edges.items():
        for y in ys:
            back[y].add(x)
    seen, q = set(seed), deque(seed)
    while q:
        cur = q.popleft()
        for prev in back.get(cur, ()):
            if prev not in seen:
                seen.add(prev)
                q.append(prev)
    return seen


def main() -> int:
    edges, act_seed, gaze_seed, tell_seed, written, read_any = scan()
    if len(written) < 200:
        print(f"⚠ ПРИБОР ПУСТ: публикуемых имён {len(written)} — отказ разбора")
        return 1

    reaches_act = closure(edges, act_seed)
    reaches_gaze = closure(edges, gaze_seed)
    reaches_tell = closure(edges, tell_seed)

    #: ⊙ КАНАРЕЙКИ — живая нога организма и синтетический акт (`_CANARY_SRC`): его запись разобрана (иначе «не
    #: доходит» было бы пустой правдой), его чтение доходит до акта, его побочная запись внутри акта — нет
    ok_pedal = "_motor_steer" in reaches_act
    ok_parsed = "_reach_canary_side" in written and "_reach_canary_cmd" in reaches_act
    ok_vigor = "_reach_canary_side" not in reaches_act
    print(f"имён публикуется {len(written)} · рёбер влияния {sum(len(v) for v in edges.values())}")
    print(f"канарейки: _motor_steer ДОХОДИТ = {ok_pedal} · синтетический акт разобран = {ok_parsed} · "
          f"его побочная запись НЕ доходит = {ok_vigor}")
    if not (ok_pedal and ok_parsed and ok_vigor):
        print("⚠ МЕРА СЛОМАНА: канарейка легла не туда — списку верить нельзя")
        return 1

    #: судим ТОЛЬКО собственные величины субстрата (`_`-имена): у чужих библиотек свои акты, у прибора — своя канарейка
    own = {n for n in written if n.startswith("_") and not n.startswith("__") and not n.startswith(CANARY_PREFIX)}
    windows = declared_windows()
    own -= windows                       # объявленное окно — не потерянный провод
    cut = sorted(n for n in own if n not in reaches_act)
    gaze_only = sorted(n for n in cut if n in reaches_gaze)
    tell_only = sorted(n for n in cut if n not in reaches_gaze and n in reaches_tell)
    nowhere = sorted(n for n in cut if n not in reaches_gaze and n not in reaches_tell)

    print(f"\n⊗ НЕ ДОХОДЯТ ДО АКТА — {len(cut)} из {len(own)} собственных величин")
    print(f"   из них: до взгляда {len(gaze_only)} · ЧЕЛОВЕКУ (UI/отчёт) {len(tell_only)} · "
          f"НИКУДА {len(nowhere)}")

    def show(tag, names):
        print(f"\n{tag}")
        for n in (names if FULL else names[:22]):
            print(f"    {n:<34} ← {written[n]}")
        if len(names) > 22 and not FULL:
            print(f"    … ещё {len(names) - 22} (RA_FULL=1)")

    if gaze_only:
        show("⊙ ДОХОДЯТ ДО ВЗГЛЯДА, НО НЕ ДО КОМАНДЫ (восприятие, не поведение)", gaze_only)
    else:
        print("\n⊙ Секция «только до взгляда» ПУСТА, и это не ошибка: взгляд и мотор живут в ОДНОМ"
              "\n  тракте (`feed_video_frame`) ⇒ всё, что читает саккада, читает и команда.")
    show("⊙ ДОХОДЯТ ДО ЧЕЛОВЕКА, НО НЕ ДО АКТА — величины отчёта, законная категория", tell_only)
    show("⊗⊗ НЕ ДОХОДЯТ НИКУДА — ни в поведение, ни в отчёт", nowhere)
    print("\n⊙ Мера ЗАВЫШАЕТ связность (функция — чёрный ящик) ⇒ «не доходит» надёжно, «доходит» нет.")
    print("⊙ Вопрос по каждому имени: ЧЕЙ ПОТРЕБИТЕЛЬ УМЕР — или его не было никогда?")

    #: ⊙⊙ ХРАПОВИК — тот же, что у `wiring_probe`: планка опускается ТЕМ ЖЕ коммитом, что опустил
    #: число, и НЕ РАСТЁТ никогда. Без него прибор остался бы разовой пробой среди трёхсот, то есть
    #: следующая сессия его НЕ НАШЛА БЫ — а прибор, о котором не знают, равен отсутствующему.
    #: ⚠ Планка держит ДОЛГ, а не здоровье: в 127 сидят место (B1) · вигор (B2) · перегоны (B7)
    #: вместе с расписанием, миром-стороной и кэшами. Она обязана ПАДАТЬ, когда органу находят
    #: адресата, и рост означает ровно одно: построен ещё один орган ВПЕРЁД потребителя.
    BAR = 14                         # ⊙ одно вместилище: 15 → 14 — чтение склада одним произведением, и последний
                                     #   питоновский цикл по снимкам ушёл вместе со своей величиной
                                     # ⊙ одно зрение: 42 → 15 — ПОЧИНЕН ПРИБОР, а не субстрат. Снос скана оставил телесный
                                     #   угол клетки (`InnerEye._area`) «не доходящим»: к акту он шёл через `percept`, а
                                     #   после сноса — через `InnerEye.step`, чьи факты затирал одноимённый чужой `step`
                                     #   (узлы графа — голые имена). Факты одного имени теперь объединяются; 44 → 15, и
                                     #   планка встаёт на новое число тем же коммитом. Канарейки все три в силе.
                                     # ⊙ физиология (снос по потребителю): 43 → 42 — рот говорит вызовом языка `_call_api`, это
    #                                   его акт (раньше рот «доходил до акта» лишь списанием энергии, которую читало блуждание
    #                                   педали); ушли `_last_llm_params` · `_evidence_count`
    #                                ⊙ 09-16 (UI без метрик): 44 → 43 — ушли `_moment_history` · `_thought_trail` (их читал только показ),
    #                                   `_last_frame_arr` (картинка поля), `_thin_gap_max` (телеметрия прогона): −4; счёт снят на дереве, где
    #                                   параллельная правка ядра добавила `_cont` · `_cont_ver` · `_src_ver` (+3)
    #                                ⊙ 09-16 (одно вместилище · бой мысли · ночь от давления): 50 → 44 — ушли внутренности детектора
    #                                   «придумал» (`_coh_*`, `_settle_cooldown`, `_thought_armed/_rate`), стяжки тела (`_last_converge_ts`,
    #                                   `converge_*`), диалоговой ошибки (`_last_response_*`, `dialog_rpe_*`), самоподписи и спуска (`mind`,
    #                                   `_base_sym`); пришли `_bout`, `_held_seen`, `_mass_waking`, `_pressure`, `_surprise_lived` — бой доходит
    #                                   до рта той же лямбдой `speech.inner_voice.voice`, давление — до шага мысли
    #                                ⊙ 09-16 (унификация): 49 → 50 — `_projector` (один проектор дома в ядре, `house.laws.Projector`):
    #                                   его выход уходит ВОЗВРАТОМ в `plant_node`, а граф прибора возвратов не видит; на месте `_proj_key`/`_proj_val`
    #                                   стоят `_key`/`_val` того же проектора (счёт тот же). Долг по существу не вырос — вырос счёт имён у слепого места.
    #                                ⊙ 09-15 (белиф одним классом, ⑤): 52 → 49 — с корой ушли её внутренности (`Z`, `W_in`, `_sign`, базовая
    #                                   активация), реле точности и окно присутствия; вернулись под своими именами три величины детектора оседания
    #                                   (`_coh_smooth`/`_coh_baseline`/`_coh_spread` вместо `_coupling_*`): до рта они доходят ЧЕРЕЗ лямбду
    #                                   `speech.inner_voice.voice`, которой граф прибора не видит — то же слепое место, что и у прежней тройки
    #                                ⊙ 09-15 (42): 51 → 52 — `_last_fovea` (взгляд для показа: UI, альбом) к акту не ведёт по замыслу; до него
    #                                   считался дошедшим через мёртвый ключ следа `object_fovea`, который снят. ⊙ 09-14: 62 → 51 после второго сноса (канарейки `_motor_steer` / `_tick_history`); 29 «никуда» — потоки, часы, буферы,
    #                                   счётчики Уэлфорда — оснастка, не органы вперёд потребителя
    ok = len(cut) <= BAR
    print(f"\n{'PASS' if ok else '**FAIL**'} — не доходят до акта {len(cut)} при планке {BAR}"
          f"{'' if ok else ' ⇒ ДОЛГ ВЫРОС: орган построен вперёд потребителя'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
