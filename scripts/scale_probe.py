"""scale_probe — ГДЕ БАР СТОИТ ВНЕ РАЗМАХА ТОГО, ЧТО С НИМ СРАВНИВАЮТ.

## ⊙⊙⊙⊙ ОДИН ВОПРОС ВМЕСТО ДВУХ

Проект дважды формулировал болезнь по-разному — «абсолютная шкала вместо СВОЕЙ» и «относительный бар
всё равно зажат», — а ломаются они ОДИНАКОВО и лечатся одной проверкой:

    БАР ЧЕСТЕН ⇔ ОН ЛЕЖИТ ВНУТРИ РАЗМАХА, КОТОРЫЙ ВЕЛИЧИНА РЕАЛЬНО ПРОЖИВАЕТ.

Вне размаха сверху — не срабатывает никогда; вне снизу — срабатывает всегда. И то и другое есть
КОНСТАНТА, переодетая в решение. Прожитые случаи, из которых собрано правило:

  · `_ROUTE_TURN_PRIOR = 0.32` при максимуме |accum| 0.255 — места 467 → 0, карта умерла молча (07-27);
  · `_DURABLE_OUTLIER_K = 5.0` → бар 1.019 ВЫШЕ максимума косинуса — клапан недостижим (07-25);
  · `mean + 2σ` сюрприза места — 0 срабатываний из 337: распределение ВЫРОЖДЕНО, форма была «своя»,
    а бар всё равно недостижим ⇒ **своя шкала САМА ПО СЕБЕ не спасает** (07-20);
  · `1 − q_factor`: q против ЕДИНИЦЫ, а живёт в 0.03 — речь стояла на temp 0.96-0.99 (08-11);
  · `cap = 2·v_open − 1` — закон педали песочницы, переживший свой мир (08-05).

## ⊙⊙ ЧТО ДЕЛАЕТ БАР НА СВОЕЙ ШКАЛЕ ЧЕСТНЫМ — четыре условия, все оплачены

  ① окно набирается В СВОЁМ ТАКТЕ (каждый тик жизни), а не при ОПРОСЕ и не при СРАБАТЫВАНИИ —
     иначе шкала отражает частоту вызова (конус 08-11) или только те кадры, что уже прошли (07-27);
  ② распределение НЕ ВЫРОЖДЕНО: у однородного хвоста выше `mean+σ` нет никого, и идеальный кластер
     отвергается ЗА ИДЕАЛЬНОСТЬ;
  ③ бар не САМОИСПОЛНЯЮЩИЙСЯ — то, что его опускает, не должно им же блокироваться (ширина базена
     рождалась из джиттера и опускалась только принятием, которое сама блокировала);
  ④ в окно не мешаются величины ДРУГОГО РОДА (вырожденные контрактные `agree = −1.0` рядом с честными).
  ⊕ бимодальное распределение — `median + K·MAD`, а не `mean + K·σ`.
  ⊙ Канонический примитив всего этого — `core/phase_memory.adaptive_resonance_threshold`.

## ЧТО МЕРИТ ЭТОТ ПРИБОР

СТАТИКА даёт КАНДИДАТОВ (не вердикт): голая константа в сравнении с величиной субстрата · нормировка
на константу · и рядом — ЗДОРОВАЯ форма, чтобы было видно знаменатель.
ЖИВОЙ ЗАМЕР даёт ВЕРДИКТ там, где сравниваемое — публикуемая величина: бар против её прожитого размаха.

⚠ Мера ЗАНИЖАЕТ: сравнение через локальную переменную или через возврат функции не видно ⇒
«найдено» надёжно, «не найдено» — нет. Прибор честен в ту сторону, ради которой построен.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/scale_probe.py
     SC_LIVE=0 — только статика (без заезда) · SC_FRAMES — кадров живого замера
"""
from __future__ import annotations

import ast
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

LIVE = os.environ.get("SC_LIVE", "1") == "1"
FRAMES = int(os.environ.get("SC_FRAMES", "900"))
SKIP = {"__pycache__", "worktrees", ".venv", ".venv-carla10", ".git", "media", "data",
        "metadrive-src", "node_modules", ".claude", "Carla2", "tests", "scripts"}
ORGANISM = ("api", "core", "process", "memory", "utils", "sensors", "adapters", "radio")

#: ⊙ СТРУКТУРНЫЕ ЛИТЕРАЛЫ — не шкалы. Ноль и единица суть границы вероятности и знака, а не бары;
#: `1e-9` — защита деления. Их исключение не «подкрутка»: сравнение с ними ничего не КАЛИБРУЕТ.
_STRUCTURAL = {0.0, 1.0, -1.0}
#: ⊙ ЗДОРОВАЯ ФОРМА — по этим именам узнаётся бар на собственном распределении.
_HEALTHY_CALL = {"adaptive_resonance_threshold"}
_HEALTHY_STAT = {"mean", "median", "std", "var", "percentile", "quantile"}


def _files():
    for top in ORGANISM:
        d = os.path.join(_ROOT, top)
        if not os.path.isdir(d):
            continue
        for root, dirs, names in os.walk(d):
            dirs[:] = [x for x in dirs if x not in SKIP]
            for n in names:
                if n.endswith(".py"):
                    yield os.path.join(root, n)


def _self_attrs(node):
    """Имена вида `self.X` внутри выражения — величины, у которых есть ИМЯ."""
    out = []
    for w in ast.walk(node):
        if isinstance(w, ast.Attribute) and isinstance(w.value, ast.Name) and w.value.id == "self":
            out.append(w.attr)
    return out


def _has_call(node, names):
    for w in ast.walk(node):
        if isinstance(w, ast.Call):
            f = w.func
            nm = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
            if nm in names:
                return True
    return False


def _num(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _num(node.operand)
        return None if v is None else -v
    return None


#: ⊙ Имя, которым константа СЕБЯ ОБЪЯВЛЯЕТ баром. Не эвристика вкуса: за этими корнями стоит
#: решение «сработало / не сработало», а не единица измерения и не размер буфера.
_BAR_ROOTS = ("THRESH", "_K", "_MIN", "_MAX", "BAR", "PRIOR", "FLOOR", "CEIL", "GATE",
              "CUT", "LIMIT", "SIGMA", "TOL", "EPS_")


def _finite(x):
    return x == x and abs(x) != float("inf")


def _const_kind(name, v):
    """⊗⊗ ТРИ РОДА ПОД ОДНИМ ИМЕНЕМ, И ТОЛЬКО ОДИН ЕСТЬ ШКАЛА.

    Первая редакция звала «абсолютной шкалой» всё, чьё имя похоже на бар, — и в список попали
    `_MIN_RISING = 2` (счёт событий), `_RIDE_MAX_S = 900` (секунды) и `SPONTANEOUS_Z_THRESHOLD = 2`,
    которая есть K В ЗДОРОВОЙ ФОРМЕ `mean + K·σ`, то есть ровно лекарство, записанное в болезнь.
    ⇒ шкалой считается только БЕЗРАЗМЕРНЫЙ бар: дробное число внутри (0,1), сравниваемое с
    величиной, у которой нет единиц (сходство, доля, уверенность). Счёт и длительность имеют
    ЕДИНИЦУ, и константа в них — не калибровка, а условие задачи.
    """
    u = name.upper()
    if "SIGMA" in u or u.endswith("_K") or "_K_" in u:
        return "K"                       # параметр здоровой формы — НЕ шкала
    if float(v).is_integer() or u.endswith("_S") or "SAMPLE" in u or "COUNT" in u or "NODES" in u:
        return "unit"                    # счёт · длительность · размер выборки — есть ЕДИНИЦА
    if 0.0 < abs(v) < 1.0:
        return "scale"                   # ⊗ БЕЗРАЗМЕРНЫЙ БАР — вот это и есть абсолютная шкала
    return "unit"


def scan():
    bare, named, norm, healthy, consts = [], [], [], [], []
    for path in _files():
        rel = os.path.relpath(path, _ROOT).replace("\\", "/")
        try:
            src = open(path, encoding="utf-8").read()
            tree = ast.parse(src)
        except Exception:
            continue
        # ── ПЕРЕПИСЬ ОБЪЯВЛЕННЫХ КОНСТАНТ-БАРОВ (модульный уровень). Это и есть прямой ответ на
        # «найти все абсолютные шкалы»: голый литерал в сравнении — лишь та их часть, что даже не
        # получила ИМЕНИ. ⊙ Величина без имени не судится (правило 08-10), значит именованная
        # константа СТРОГО ЛУЧШЕ голой — но обе абсолютны, пока не проверены размахом.
        for node in tree.body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            t = node.targets[0]
            if not isinstance(t, ast.Name) or not t.id.isupper() and not t.id.upper() == t.id:
                continue
            v = _num(node.value)
            if v is None or abs(v) < 1e-3 or v in _STRUCTURAL:
                continue
            if any(r in t.id.upper() for r in _BAR_ROOTS):
                consts.append((rel, node.lineno, t.id, v, _const_kind(t.id, v)))
        for node in ast.walk(tree):
            # ── ЗДОРОВАЯ ФОРМА: бар из собственного распределения
            if isinstance(node, ast.Compare) or isinstance(node, ast.Assign):
                if _has_call(node, _HEALTHY_CALL) or (
                        _has_call(node, {"std", "mad"}) and _has_call(node, {"mean", "median"})):
                    healthy.append((rel, node.lineno))
                    continue
            # ── ГОЛАЯ КОНСТАНТА В СРАВНЕНИИ с величиной, у которой есть имя
            if isinstance(node, ast.Compare) and len(node.comparators) == 1:
                left, right = node.left, node.comparators[0]
                for lit_side, val_side in ((right, left), (left, right)):
                    c = _num(lit_side)
                    if c is None or abs(c) < 1e-3 or c in _STRUCTURAL:
                        continue
                    if _has_call(val_side, {"len", "int", "size"}):
                        continue          # счёт выборки — не шкала
                    names = _self_attrs(val_side)
                    if names:
                        bare.append((rel, node.lineno, names[0], c))
                    break
                else:
                    # ⊙ Ни одна сторона не литерал: возможно, бар пришёл ИМЕНЕМ — это уже судимая
                    # форма, но шкала всё та же абсолютная, пока не проверена размахом.
                    for a, b in ((left, right), (right, left)):
                        if isinstance(a, ast.Name) and a.id.upper() == a.id and len(a.id) > 3:
                            nm = _self_attrs(b)
                            named.append((rel, node.lineno, nm[0] if nm else "?", a.id))
                            break
            # ── НОРМИРОВКА величины НА КОНСТАНТУ
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                c = _num(node.right)
                if c is not None and abs(c) > 1e-3 and c not in _STRUCTURAL:
                    names = _self_attrs(node.left)
                    if names:
                        norm.append((rel, node.lineno, names[0], c))
    return bare, named, norm, healthy, consts


def live_ranges(frames):
    """Прожитый размах ПУБЛИКУЕМЫХ величин на честном харнессе эталона."""
    import inspect
    from collections import defaultdict

    from utils.determinism import pin
    pin()
    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    # ⚠⚠ ХАРНЕСС ЭТАЛОНА: глубину субстрат ЗАРАБАТЫВАЕТ (`depth=None` ⊕ правый глаз). На даровой
    # глубине весь закон темпа читает подсказку мира, и размахи были бы не те (08-12, вердикт
    # переворачивался). Имена проверяются вслух — сигнатура фильтрует kwargs МОЛЧА.
    need = {"frame_right", "offroad", "depth_law", "thin"}
    if not need <= accepts:
        raise SystemExit(f"ХАРНЕСС РАЗОШЁЛСЯ С ЭТАЛОНОМ: нет {sorted(need - accepts)}")
    world = MetaDriveWorld(lights=[], city=True, seed=2)
    seen = defaultdict(list)
    steer = throttle = 0.0
    for i in range(frames):
        world.step(0.06, steer=steer, throttle=throttle)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        thin = (i % 3 != 0)
        kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()))
        if not thin:
            kw["frame_right"] = world.render_right()
        kw.update(depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  offroad=bool(getattr(world, "offroad", False)),
                  skip_recall=True, dt=0.06, thin=thin)
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        for host in (rt, getattr(rt, "_video_stream", None),
                     getattr(getattr(rt, "_video_stream", None), "_last_field", None)):
            if host is None:
                continue
            for k, v in list(vars(host).items()):
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    seen[k].append(float(v))
    return {k: (min(v), max(v), len(v)) for k, v in seen.items() if len(v) >= 30}


def main():
    bare, named, norm, healthy, consts = scan()
    print("=" * 92)
    print("СТАТИКА — КАНДИДАТЫ, а не вердикт (сравнение через локальную величину прибору невидимо)")
    print("=" * 92)
    print(f"  ① голая константа в сравнении с `self.X`     : {len(bare):>4}   ← даже имени не получила")
    print(f"  ①bis ИМЕНОВАННАЯ константа в сравнении       : {len(named):>4}   ← судима, но шкала та же")
    print(f"  ② нормировка `self.X / КОНСТАНТА`            : {len(norm):>4}")
    print(f"  ③ бар из СОБСТВЕННОГО распределения          : {len(healthy):>4}   ← ЗНАМЕНАТЕЛЬ, здоровая форма")
    scales = [c for c in consts if c[4] == "scale"]
    units = [c for c in consts if c[4] == "unit"]
    ks = [c for c in consts if c[4] == "K"]
    print(f"  ④ БЕЗРАЗМЕРНЫЙ БАР-КОНСТАНТА (модульный)     : {len(scales):>4}   ← ЭТО и есть абсолютная шкала")
    print(f"     ⊙ рядом, и это НЕ шкалы: счёт/длительность {len(units)} · K здоровой формы {len(ks)}")
    tot = len(bare) + len(named) + len(norm)
    print(f"\n  доля здоровой формы среди решающих мест: {len(healthy) / max(len(healthy) + tot, 1):.0%}"
          f"  ({len(healthy)} против {tot})")
    print("\n  ④ БЕЗРАЗМЕРНЫЕ БАРЫ — каждый есть абсолютная шкала, пока не проверен размахом:")
    for f, ln, nm, v, _k in sorted(scales, key=lambda r: r[0]):
        print(f"    {nm:<30} = {v:<8.4g}  {f}:{ln}")

    # ⊗⊗⊗⊗ КАНАРЕЙКА: прибор, который зовёт канонический примитив проекта больной формой, СЛОМАН,
    # и списку выше верить нельзя. `adaptive_resonance_threshold` ОБЯЗАН найтись здоровым.
    h_files = {f for f, _ in healthy}
    canary = any("phase_memory" in f or "belief_core" in f or "action_log" in f for f in h_files)
    print(f"\n  канарейка: канонический бар на своей шкале найден ЗДОРОВЫМ = {canary}")
    if not canary:
        raise SystemExit("КАНАРЕЙКА УПАЛА — прибор не узнаёт здоровую форму, вердиктам верить нельзя")

    by_attr = {}
    for f, ln, attr, c in bare:
        by_attr.setdefault(attr, []).append((f, ln, c))

    if not LIVE:
        print("\n  (SC_LIVE=0 — живого замера нет, вердиктов нет)")
        return 0

    print(f"\n  живой замер: {FRAMES} кадров, харнесс ЭТАЛОНА (глубина заработана)…", flush=True)
    rng = live_ranges(FRAMES)
    print(f"  публикуемых числовых величин с историей ≥30: {len(rng)}\n")

    print("=" * 92)
    print("ВЕРДИКТ — бар против ПРОЖИТОГО размаха своей величины")
    print("=" * 92)
    dead_hi, dead_lo, live_ok, frozen, unseen = [], [], [], [], 0
    for attr, sites in sorted(by_attr.items()):
        if attr not in rng:
            unseen += len(sites)
            continue
        lo, hi, n = rng[attr]
        for f, ln, c in sites:
            row = (attr, c, lo, hi, f, ln)
            # ⊗⊗⊗⊗ ВЕЛИЧИНА, НЕ СДВИНУВШАЯСЯ НА ЭТОМ ТРАКТЕ, НЕ СУДИТСЯ. Первая редакция объявила
            # мёртвыми `_chip_n` и `_form_typ_n`, прожившие ровно `[0..0]`: они живут в ЧАТЕ, а
            # гонялась ЕЗДА. Это «ноль — три диагноза» вывернутое наизнанку — НЕРАЗМЯТЫЙ ТРАКТ
            # ЧИТАЛСЯ КАК ДЕФЕКТ. ⊕ и `_fpx` = 128 есть фокус в пикселях, устройство глаза, а не бар.
            if not (lo < hi) or not all(map(_finite, (lo, hi))):
                frozen.append(row)
            elif c > hi:
                dead_hi.append(row)
            elif c < lo:
                dead_lo.append(row)
            else:
                live_ok.append(row)

    def _dump(title, rows):
        print(f"\n  {title}  —  {len(rows)}")
        for attr, c, lo, hi, f, ln in rows[:24]:
            print(f"    {attr:<26} бар {c:>9.3g}   прожито [{lo:>9.3g} .. {hi:>9.3g}]   {f}:{ln}")
        if len(rows) > 24:
            print(f"    … ещё {len(rows) - 24}")

    _dump("⊗ БАР ВЫШЕ ВСЕГО ПРОЖИТОГО — не сработает НИКОГДА", dead_hi)
    _dump("⊗ БАР НИЖЕ ВСЕГО ПРОЖИТОГО — сработает ВСЕГДА", dead_lo)
    print(f"\n  ✔ бар ВНУТРИ размаха (решение живое): {len(live_ok)}")
    print(f"  ⊙ величина НЕ СДВИНУЛАСЬ на этом тракте — вердикт НЕВОЗМОЖЕН, а не отрицателен: {len(frozen)}")
    print(f"  ⊙ величина не публикуется числом на этом тракте: {unseen}")
    print(f"\n  ⊙⊙ ПОКРЫТИЕ И ЕСТЬ ГЛАВНОЕ ЧИСЛО: судимо {len(dead_hi) + len(dead_lo) + len(live_ok)}"
          f" из {len(dead_hi) + len(dead_lo) + len(live_ok) + len(frozen) + unseen}. Езда разминает малую\n"
          f"     долю баров субстрата; остальные ждут СВОЕГО тракта (чат · книга · ночь · задачи).")
    print(f"\n  ГЕЙТ: мёртвых баров на езде {len(dead_hi) + len(dead_lo)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
