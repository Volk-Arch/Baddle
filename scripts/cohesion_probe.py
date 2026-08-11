"""СЦЕПЛЕНИЕ ЧЕРЕЗ `self` — чем органы держатся друг за друга ВНУТРИ одного класса.

⊗⊗ ПОВОД. `wiring_probe` спрашивает «есть ли у публикации хоть ОДИН читатель» и собирает чтения ПО
ИМЕНИ по всему дереву (его же признанная граница: «`.road` где угодно засчитывает `self.road`
живым»). Вопрос «КТО ЧЕЙ `self.*` читает» он не задаёт ВООБЩЕ. А это единственный вид связи,
которым органы держатся друг за друга внутри одного класса — и ровно там он не виден.
Тот же класс, что «мёртвый провод» и «потребитель без производителя», только на уровне СОСТОЯНИЯ,
а не вызова.

## ⊙⊙⊙⊙ ВЕЛИЧИНА, КОТОРОЙ ЖИВЁТ ПОТРЕБИТЕЛЬ (названа ДО замера)

Потребитель — решение «раскалывать ли». Он живёт НЕ числом строк и НЕ модулярностью графа, а
вопросом **«сколько проводов придётся протянуть через разрез и какого они РОДА»**. Роды разные по
цене, и смешивать их нельзя:

  · **ЛОКАЛЬНОЕ**     — все касания в одной группе. Не провод вовсе; после раскола просто уезжает.
  · **ПУБЛИКАЦИЯ**    — пишет РОВНО ОДНА группа, читают другие. ДЕШЁВЫЙ провод: после раскола
                        становится readonly-свойством или аргументом. Именно так живут 8 миксинов.
  · **РАЗДЕЛЯЕМАЯ ЗАПИСЬ** — пишут ДВЕ И БОЛЬШЕ групп. ДОРОГОЙ: раскол его не разрывает, а ПРЯЧЕТ.
                        Это и есть «скрытая связь органов». ← ГЛАВНАЯ ВЕЛИЧИНА
  · **СИРОТА**        — читают, не пишет НИКТО в рассмотренном пространстве `self`. Это класс
                        «потребитель без производителя» (найден 08-10 на `_ground_firm`), которого
                        `wiring_probe` не ищет по построению.

## ⊙ СУДЬЯ — ПРЕЦЕДЕНТ В ТОМ ЖЕ КОДЕ, А НЕ ВЫДУМАННЫЙ БАР

`Runtime(ReportsMixin, PersistenceMixin, CognitionMixin, TasksMixin, SensorsMixin, AffectMixin,
RecallMixin, DraftsMixin)` — восемь миксинов делят ОДИН `self`. Этот раскол СОСТОЯЛСЯ и живёт в
проде ⇒ его сцепление есть ИЗМЕРЕННАЯ ЦЕНА состоявшегося раскола, а не гипотеза о допустимой.
Мерим ту же величину на готовых границах — получаем масштаб, в котором читается всё остальное.

## ПРЕ-РЕГИСТРАЦИЯ — как читать прогон (⚠ бар задом наперёд проговорён)

Гипотеза: «органы внутри `SensorsMixin` держатся скрытой связью через общее состояние».
**Если она ВЕРНА — число разделяемых записей БОЛЬШОЕ** (кластеры не отделяются, состояние размазано
поперёк). Если НЕВЕРНА — малое, и раскол механический.

  ① ЭТАЛОН      — сцепление ГОТОВЫХ границ (8 миксинов + `Runtime`). Даёт масштаб.
  ② ПРЕДЛОЖЕНИЕ — те же числа для кластеров, найденных ВНУТРИ одного класса по общему состоянию.
  ③ ВЕРДИКТ     — предложенные границы сцеплены НЕ СИЛЬНЕЕ эталона ⇒ раскол механический,
                  прецедент есть. СИЛЬНЕЕ ⇒ находка важнее раскола: печатаются ИМЕНА мостов.
  ⊙ УСТОЙЧИВОСТЬ — кластеризация гоняется на нескольких порогах; граница, которая живёт только при
                  одном пороге, не граница. Печатается разброс, а не одно число.

## ЧЕСТНЫЕ ГРАНИЦЫ ПРИБОРА (объявлены ДО прогона)

  · динамика невидима: `getattr(self, name)`, `setattr`, `**kwargs`. Прибор даёт НИЖНЮЮ границу;
  · `self.f()`, где `f` — метод класса, считается ВЫЗОВОМ, а не состоянием: вызов разрывается
    аргументом, состояние — нет. Оба графа строятся, но судится СОСТОЯНИЕ;
  · `@property` считается вызовом (это код), хотя читается синтаксисом состояния — их число
    печатается отдельно, чтобы решение не пряталось;
  · `self.x += 1` есть И чтение, И запись;
  · пространство `self` берётся ЦЕЛИКОМ (все миксины + `Runtime`), иначе «сирота» была бы артефактом
    выбора файлов.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/cohesion_probe.py
     CP_SPACE=runtime|video   — какое пространство `self` (по умолчанию runtime)
     CP_FULL=1                — печатать все имена, а не первые N
"""
from __future__ import annotations

import ast
import os
import sys
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

FULL = os.environ.get("CP_FULL", "") == "1"
SPACE = os.environ.get("CP_SPACE", "runtime")

#: одно пространство `self` = файлы, чьи классы делят ОДИН объект (+ отбор классов, если в файле
#: живут чужие друг другу `self`: у `VideoStream` и `ObjectTracker` имя `_x` — РАЗНЫЕ вещи)
SPACES = {
    "runtime": ([
        "api/runtime.py", "api/runtime_sensors.py", "api/runtime_tasks.py",
        "api/runtime_persistence.py", "api/runtime_affect.py", "api/runtime_cognition.py",
        "api/runtime_reports.py", "api/runtime_drafts.py", "api/runtime_recall.py",
    ], None),
    "video": (["process/video.py"], {"VideoStream"}),
}


class Facts:
    """Что один метод делает со своим `self`."""

    __slots__ = ("cls", "name", "lineno", "reads", "writes", "calls", "lines")

    def __init__(self, cls: str, name: str, lineno: int, lines: int):
        self.cls, self.name, self.lineno, self.lines = cls, name, lineno, lines
        self.reads: set[str] = set()
        self.writes: set[str] = set()
        self.calls: set[str] = set()

    @property
    def key(self) -> str:
        return f"{self.cls}.{self.name}"

    @property
    def state(self) -> set[str]:
        return self.reads | self.writes


def _is_self(node) -> bool:
    return isinstance(node, ast.Name) and node.id == "self"


def collect(space) -> tuple[list[Facts], set[str], set[str]]:
    """Факты по каждому методу + имена методов и property во всём пространстве."""
    paths, only = space if isinstance(space, tuple) else (space, None)
    trees: list[tuple[str, ast.Module]] = []
    for rel in paths:
        p = os.path.join(_ROOT, rel)
        with open(p, encoding="utf-8") as fh:
            trees.append((rel, ast.parse(fh.read())))

    #: сперва — все имена методов пространства: `self.f()` есть ВЫЗОВ, только если `f` метод
    methods: set[str] = set()
    props: set[str] = set()
    for _rel, tree in trees:
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef) or (only and node.name not in only):
                continue
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    methods.add(item.name)
                    for dec in item.decorator_list:
                        nm = dec.attr if isinstance(dec, ast.Attribute) else getattr(dec, "id", "")
                        if nm in ("property", "cached_property"):
                            props.add(item.name)

    facts: list[Facts] = []
    for _rel, tree in trees:
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef) or (only and node.name not in only):
                continue
            #: ⊗ ОБЪЯВЛЕНИЯ УРОВНЯ КЛАССА — прибор их не видел, и шесть констант печатались
            #: «сиротами». Класс-атрибут есть ЗАВОД: имя существует до всякого метода.
            decl = Facts(node.name, "«класс»", node.lineno, 0)
            for item in node.body:
                if isinstance(item, ast.Assign):
                    for t in item.targets:
                        if isinstance(t, ast.Name):
                            decl.writes.add(t.id)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    decl.writes.add(item.target.id)
                #: @property объявляет ВЫЧИСЛЯЕМОЕ состояние — тоже производитель, а не сирота
                elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name in props:
                    decl.writes.add(item.name)
            if decl.writes:
                facts.append(decl)

            for item in node.body:
                if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                span = (item.end_lineno or item.lineno) - item.lineno + 1
                f = Facts(node.name, item.name, item.lineno, span)
                for sub in ast.walk(item):
                    if isinstance(sub, ast.Attribute) and _is_self(sub.value):
                        if sub.attr in methods and sub.attr not in props:
                            f.calls.add(sub.attr)
                        elif isinstance(sub.ctx, (ast.Store, ast.Del)):
                            f.writes.add(sub.attr)
                        else:
                            f.reads.add(sub.attr)
                    #: `self.x += 1` — И чтение, И запись
                    elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Attribute) \
                            and _is_self(sub.target.value):
                        f.reads.add(sub.target.attr)
                    #: ⊙ `getattr(self, "имя", …)` — БЫЛА объявленная слепота, и она сняла бы
                    #: настоящего читателя (`_last_question_ts` читается ТОЛЬКО так). Тем же `ast`.
                    elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) \
                            and sub.func.id in ("getattr", "setattr", "hasattr") \
                            and len(sub.args) >= 2 and _is_self(sub.args[0]) \
                            and isinstance(sub.args[1], ast.Constant) and isinstance(sub.args[1].value, str):
                        nm = sub.args[1].value
                        (f.writes if sub.func.id == "setattr" else f.reads).add(nm)
                facts.append(f)
    return facts, methods, props


#: ⊗ ВТОРАЯ САМО-ПОЙМКА. Шесть «сирот» оказались с писателем СНАРУЖИ пространства (`rt._word_next =`
#: из `process/role_topology.py` и т.п.) — законный паттерн, а прибор печатал их дефектами.
#: ⊙ Различение «организм против пробы» уже введено `wiring_probe` для ЧТЕНИЙ; здесь оно зеркально:
#: если имя пишет ТОЛЬКО `scripts/`, производителя в организме НЕТ.
_ORGANISM = ("api", "core", "process", "memory", "utils", "sensors", "adapters", "radio")


def external_writers() -> tuple[set[str], set[str]]:
    """Имена, которым кто-то присваивает через ЛЮБОЙ объект: (организм, только-пробы)."""
    def scan(roots: list[str]) -> set[str]:
        out: set[str] = set()
        for root in roots:
            base = os.path.join(_ROOT, root)
            if not os.path.isdir(base):
                continue
            for dirpath, dirnames, names in os.walk(base):
                dirnames[:] = [d for d in dirnames if d not in ("__pycache__", "worktrees")]
                for n in names:
                    if not n.endswith(".py"):
                        continue
                    try:
                        with open(os.path.join(dirpath, n), encoding="utf-8") as fh:
                            tree = ast.parse(fh.read())
                    except (SyntaxError, UnicodeDecodeError, OSError):
                        continue
                    for sub in ast.walk(tree):
                        if isinstance(sub, ast.Attribute) and isinstance(sub.ctx, ast.Store):
                            out.add(sub.attr)
                        elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) \
                                and sub.func.id == "setattr" and len(sub.args) >= 2 \
                                and isinstance(sub.args[1], ast.Constant):
                            out.add(str(sub.args[1].value))
        return out

    organism = scan(list(_ORGANISM))
    return organism, scan(["scripts"]) - organism


# ─────────────────────────────────────────────────────────────────────────────
#  МЕРА: сколько проводов через разрез и какого рода
# ─────────────────────────────────────────────────────────────────────────────

#: ⊗ ПОЙМАНО ПЕРВЫМ ЖЕ ПРОГОНОМ. `_route_places` имел ТРИ писателя — и это оказались
#: `Runtime.__init__` · `SensorsMixin._route_step` · `PersistenceMixin._load_from_file`, то есть
#: ЗАВОД ⊕ ОРГАН ⊕ СНИМОК: три ЗАКОННЫЕ роли над одним именем, а не связь органов. Прибор, не
#: отличающий законное различие от дефекта, ПРОИЗВОДИТ дефект ⇒ роли различаются, и состав каждой
#: ПЕЧАТАЕТСЯ (ярлык по имени обязан быть проверяемым, иначе «имя опережает механизм»).
_SNAPSHOT = ("bundle", "load", "save", "persist", "_to_dict", "_from_dict", "restore", "snapshot")


def role_of(f: "Facts") -> str:
    """ЗАВОД (язык гарантирует) · СНИМОК (сериализация) · ОРГАН (живая работа)."""
    if f.name in ("__init__", "__post_init__", "«класс»", "reset"):
        return "завод"
    low = f.name.lower()
    if any(k in low for k in _SNAPSHOT):
        return "снимок"
    return "орган"


def measure(facts: list[Facts], group_of: dict[str, str]) -> dict:
    """Разложить состояние по родам для ДАННОГО разбиения методов на группы.

    Считается ДВЕ величины: сырая (все писатели) и ОРГАННАЯ (писатели-органы). Судится вторая —
    первая держится в печати, чтобы поправка не прятала масштаба."""
    writers: dict[str, set[str]] = defaultdict(set)
    organ_w: dict[str, set[str]] = defaultdict(set)
    readers: dict[str, set[str]] = defaultdict(set)
    who: dict[str, set[str]] = defaultdict(set)
    for f in facts:
        g = group_of.get(f.key)
        if g is None:
            continue
        organ = role_of(f) == "орган"
        for a in f.writes:
            writers[a].add(g)
            if organ:
                organ_w[a].add(g)
                who[a].add(f.key)
        for a in f.reads:
            readers[a].add(g)

    local, publish, shared, orphan = [], [], [], []
    raw_shared = 0
    for a in set(writers) | set(readers):
        w, ow, r = writers.get(a, set()), organ_w.get(a, set()), readers.get(a, set())
        if len(w) >= 2:
            raw_shared += 1
        if not w:
            orphan.append((a, len(r)))
        elif len(ow) >= 2:
            shared.append((a, len(ow), len(r), sorted(who[a])))
        elif (r - ow if ow else r - w):
            publish.append((a, len(r - w)))
        else:
            local.append(a)
    pairs: dict[tuple[str, str], int] = defaultdict(int)
    for a, _w, _r, _who in shared:
        gs = sorted(organ_w[a])
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                pairs[(gs[i], gs[j])] += 1
    return {
        "names": len(set(writers) | set(readers)),
        "local": sorted(local),
        "publish": sorted(publish, key=lambda t: -t[1]),
        "shared": sorted(shared, key=lambda t: (-t[1], -t[2])),
        "orphan": sorted(orphan, key=lambda t: -t[1]),
        "raw_shared": raw_shared,
        "pairs": sorted(pairs.items(), key=lambda kv: -kv[1]),
        "groups": len(set(group_of.values())),
    }


def report(tag: str, m: dict, limit: int = 12) -> None:
    n = max(1, m["names"])
    print(f"\n{tag}  ({m['groups']} групп, {m['names']} имён состояния)")
    print(f"  локальных          {len(m['local']):4d}  {100*len(m['local'])/n:5.1f}%")
    print(f"  ПУБЛИКАЦИЙ         {len(m['publish']):4d}  {100*len(m['publish'])/n:5.1f}%   (1 писатель → k читателей)")
    print(f"  РАЗДЕЛЯЕМЫХ ЗАПИСЕЙ{len(m['shared']):4d}  {100*len(m['shared'])/n:5.1f}%   ← ЦЕНА РАЗРЕЗА (органных писателей ≥2)")
    print(f"     сырых (с заводом и снимком) {m['raw_shared']:3d}  {100*m['raw_shared']/n:5.1f}%   — поправка на роли, не пряча масштаб")
    print(f"  сирот              {len(m['orphan']):4d}  {100*len(m['orphan'])/n:5.1f}%   (читают, не пишет НИКТО)")
    top = m["shared"] if FULL else m["shared"][:limit]
    if top:
        print("  ↳ мосты (имя · органных писателей · читателей · КЕМ):")
        for a, w, r, who in top:
            print(f"      {a:<30} {w}w {r}r  {' · '.join(x.split('.')[-1] for x in who)[:70]}")
        if len(m["shared"]) > len(top):
            print(f"      … ещё {len(m['shared']) - len(top)} (CP_FULL=1)")
    if m["pairs"]:
        print("  ↳ СЦЕПЛЕННЫЕ ПАРЫ ГРУПП (сколько имён пишут обе):")
        for (a, b), k in (m["pairs"] if FULL else m["pairs"][:10]):
            print(f"      {a} ↔ {b}: {k}")


# ─────────────────────────────────────────────────────────────────────────────
#  ② КЛАСТЕРЫ ПО ОБЩЕМУ СОСТОЯНИЮ — границы органов ищутся, а не назначаются
# ─────────────────────────────────────────────────────────────────────────────

def clusters(facts: list[Facts], cls: str, hub_bar: int, seed: int) -> "list[list[str]]":
    """Методы класса → группы по ОБЩЕМУ СОСТОЯНИЮ (не по вызовам: вызов рвётся аргументом).

    ⚠ Хабы (имя трогают ≥ hub_bar методов) исключаются из рёбер: `loop`/`substrate` — ссылки на
    подсистемы, а не состояние органа, и склеили бы всё в один ком. Порог НЕ выбирается тайно —
    прогон идёт по нескольким, и разброс печатается."""
    import networkx as nx

    fs = [f for f in facts if f.cls == cls and role_of(f) == "орган"]
    touch: dict[str, set[str]] = defaultdict(set)
    for f in fs:
        for a in f.state:
            touch[a].add(f.key)

    G = nx.Graph()
    G.add_nodes_from(f.key for f in fs)
    for a, ms in touch.items():
        if len(ms) >= hub_bar:
            continue
        ms_l = sorted(ms)
        for i in range(len(ms_l)):
            for j in range(i + 1, len(ms_l)):
                w = G.get_edge_data(ms_l[i], ms_l[j], {}).get("weight", 0)
                G.add_edge(ms_l[i], ms_l[j], weight=w + 1)
    comms = nx.community.louvain_communities(G, weight="weight", seed=seed)
    return [sorted(c) for c in sorted(comms, key=len, reverse=True)]


def step_two(facts: list[Facts], cls: str) -> None:
    """⊙ КОНСЕНСУС, А НЕ ОДИН ПРОГОН. Louvain шумит там, где связи слабые: снятие ОДНОГО метода
    (`feed_video_frame`) перетасовало моторную область целиком, а место/объекты/слух устояли.
    Одно разбиение выдало бы шум за границу органа ⇒ судится то, что вместе во ВСЕХ прогонах."""
    import itertools
    import networkx as nx

    fs = [f for f in facts if f.cls == cls and role_of(f) == "орган"]
    touch: dict[str, set[str]] = defaultdict(set)
    for f in fs:
        for a in f.state:
            touch[a].add(f.key)

    print("\n" + "=" * 78)
    print(f"② ЯДРА ВНУТРИ {cls} — границы ищутся по общему состоянию, не назначаются")
    print("=" * 78)
    hubs = sorted(((a, len(m)) for a, m in touch.items() if len(m) >= 8), key=lambda t: -t[1])
    print(f"  хабы (≥8 методов, исключены из рёбер): {' · '.join(f'{a}({k})' for a, k in hubs)}")

    together: dict[tuple[str, str], int] = defaultdict(int)
    runs = 0
    for hub_bar in (8, 10, 12, 16, 20):
        for seed in range(5):
            runs += 1
            for c in clusters(facts, cls, hub_bar, seed):
                for a, b in itertools.combinations(sorted(c), 2):
                    together[(a, b)] += 1

    G = nx.Graph()
    G.add_nodes_from(f.key for f in fs)
    for (a, b), k in together.items():
        if k == runs:
            G.add_edge(a, b)
    cores = sorted((sorted(c) for c in nx.connected_components(G)), key=len, reverse=True)
    best = [c for c in cores if len(c) > 1]
    alone = [c[0] for c in cores if len(c) == 1]
    print(f"\n  ЯДРА (вместе во ВСЕХ {runs} прогонах: 5 порогов × 5 сидов) — {len(best)} групп, "
          f"{len(alone)} одиночек")
    for i, c in enumerate(best):
        print(f"    #{i} ({len(c):>2}) {' · '.join(k.split('.')[-1] for k in c)[:140]}")
    print(f"    ⊙ без сцепления по состоянию: {' · '.join(k.split('.')[-1] for k in alone)[:200]}")
    best = best + [[k] for k in alone]

    #: ③ ВЕРДИКТ — та же мера, что на эталоне
    group_of = {}
    for f in facts:
        group_of[f.key] = f.cls
    for i, c in enumerate(best):
        for k in c:
            group_of[k] = f"{cls}#{i}"
    m = measure(facts, group_of)
    report(f"③ ПРЕДЛОЖЕННЫЕ ГРАНИЦЫ ({len(best)} кластеров вместо одного {cls})", m)


# ─────────────────────────────────────────────────────────────────────────────
#  ④ КАНДИДАТЫ В ДУБЛИ — методы, делающие ОДНО И ТО ЖЕ
# ─────────────────────────────────────────────────────────────────────────────

def twins(facts: list[Facts], cls: str, bar: float = 0.6) -> None:
    """Пары методов с высоким пересечением по СОСТОЯНИЮ ⊕ ВЫЗОВАМ.

    ⊙ Повод — `video.py` (08-11): четыре копии одного фронт-энда чтения жили порознь и разошлись
    СОСТАВОМ (одна не ставила `_read_labels`), а нашлись бы сразу: копии трогают одни имена и зовут
    одни функции. Мера — Жаккар по объединению (состояние ∪ вызовы); имена-хабы не исключаются,
    потому что для КОПИИ важно именно совпадение всего набора.
    ⚠ Это КАНДИДАТЫ: одинаковый набор бывает у двух честных стадий одного тракта. Судит чтение."""
    fs = [f for f in facts if f.cls == cls and role_of(f) == "орган" and (f.state or f.calls)]
    rows = []
    for i in range(len(fs)):
        for j in range(i + 1, len(fs)):
            a, b = fs[i], fs[j]
            sa, sb = a.state | a.calls, b.state | b.calls
            if len(sa) < 3 or len(sb) < 3:
                continue
            inter = len(sa & sb)
            jac = inter / len(sa | sb)
            if jac >= bar:
                rows.append((jac, inter, a, b))
    rows.sort(key=lambda r: -r[0])
    print("\n" + "=" * 78)
    print(f"④ КАНДИДАТЫ В ДУБЛИ внутри {cls} (Жаккар ≥ {bar} по состоянию ⊕ вызовам)")
    print("=" * 78)
    if not rows:
        print("  — ни одной пары")
        return
    for jac, inter, a, b in (rows if FULL else rows[:14]):
        print(f"  {jac:.2f}  {a.name} ({a.lines}) ↔ {b.name} ({b.lines})   общих имён {inter}")
    if len(rows) > 14 and not FULL:
        print(f"  … ещё {len(rows) - 14} (CP_FULL=1)")


def main() -> int:
    facts, methods, props = collect(SPACES[SPACE])

    #: ⊙ ГЕЙТ НА СОДЕРЖАНИЕ — пустой тракт читается как здоровье (урок 08-10)
    n_state = len({a for f in facts for a in f.state})
    if len(facts) < 50 or n_state < 50:
        print(f"⚠ ПРИБОР ПУСТ: методов {len(facts)}, имён состояния {n_state}. Это отказ разбора, а не чистый код.")
        return 1

    print("=" * 78)
    print(f"СЦЕПЛЕНИЕ ЧЕРЕЗ `self` — пространство «{SPACE}»")
    print("=" * 78)
    by_cls: dict[str, list[Facts]] = defaultdict(list)
    for f in facts:
        by_cls[f.cls].append(f)
    print(f"\nметодов {len(facts)} · имён состояния {n_state} · property {len(props)}")
    print(f"{'класс':<22}{'методов':>9}{'строк':>8}{'своего состояния':>19}")
    for cls, fs in sorted(by_cls.items(), key=lambda kv: -sum(f.lines for f in kv[1])):
        own = len({a for f in fs for a in f.state})
        print(f"{cls:<22}{len(fs):>9}{sum(f.lines for f in fs):>8}{own:>19}")

    #: ⊙ ЯРЛЫК РОЛИ ОБЯЗАН БЫТЬ ПРОВЕРЯЕМЫМ — печатается состав, а не только вердикт
    by_role: dict[str, list[str]] = defaultdict(list)
    for f in facts:
        by_role[role_of(f)].append(f.key)
    print(f"\nроли методов: орган {len(by_role['орган'])} · снимок {len(by_role['снимок'])} · завод {len(by_role['завод'])}")
    print(f"  СНИМОК = {' · '.join(sorted(x.split('.')[-1] for x in by_role['снимок']))[:400]}")

    # ① ЭТАЛОН — готовые границы: класс = группа
    group_of = {f.key: f.cls for f in facts}
    m = measure(facts, group_of)
    report("① ЭТАЛОН — ГОТОВЫЕ ГРАНИЦЫ (раскол состоялся и живёт в проде)", m)

    if m["orphan"]:
        organism, probe_only = external_writers()
        true_orphans = [(a, r) for a, r in m["orphan"] if a not in organism]
        print("\n⊗ СИРОТЫ — читают, не пишет никто через `self`")
        print(f"  из них с внешним писателем в ОРГАНИЗМЕ (`rt.X =`) — законны: "
              f"{len(m['orphan']) - len(true_orphans)}")
        print("  ⇒ ПОТРЕБИТЕЛЬ БЕЗ ПРОИЗВОДИТЕЛЯ (класс 08-10; `wiring_probe` его не ищет "
              "по построению — он смотрит публикации без читателей):")
        for a, r in true_orphans:
            src = sorted({f.key for f in facts if a in f.reads})
            tail = "  ⚠ пишет ТОЛЬКО проба" if a in probe_only else ""
            print(f"      {a:<30} {r}r  ← {' · '.join(x.split('.')[-1] for x in src)[:56]}{tail}")
        if not true_orphans:
            print("      — ни одной")

    cls = "SensorsMixin" if SPACE == "runtime" else "VideoStream"
    step_two(facts, cls)
    twins(facts, cls)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
