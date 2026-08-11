"""split_pressure_probe — ВЫНУЖДЕНО ЛИ РАСЩЕПЛЕНИЕ, и знает ли об этом само вместилище.

⊙ НАУКА — `docs/differentiation.ru.md`. Там сказано главное и там же назван предел: правило
«упало в аттрактор или родилось новое» работает у нас как КРИТЕРИЙ, по которому органы
РАЗМЕЩАЕМ, а не как процесс, который отпочковал бы новый орган сам. Субстрат не умеет сказать
«мне здесь тесно, разделите меня». Этот прибор спрашивает, ЧЕМ он мог бы это сказать.

⊙⊙ ЧТО ИМЕННО МЕРИТСЯ — величина ПОТРЕБИТЕЛЯ, а не «похожесть входов». Потребитель здесь —
решение «расщепить вместилище», и живёт оно РАЗНОСТЬЮ качества считывания между тремя исходами,
которые `differentiation` §6 называет единственными: ВЫРАСТИ · ДЕКОРРЕЛИРОВАТЬ · РАСЩЕПИТЬСЯ.
Мерить «насколько коррелированы входы» бессмысленно: корреляция сама по себе лечится ростом.

⊙⊙⊙ ГИПОТЕЗА, КОТОРУЮ ПРИБОР ПРОВЕРЯЕТ (пре-регистрация — как читать прогон, до прогона):

    ДАВЛЕНИЕ не вынуждает расщепления — оно лечится РОСТОМ вместилища.
    Расщепление вынуждает НЕСОВМЕСТИМОСТЬ, и у неё есть вычислимая подпись:
    **argmax по преобразованию представления РАЗЛИЧАЕТСЯ у двух считываний одного вместилища.**

Это обобщение единственного случая, который у нас измерен поимённо (`dentate_probe`: kWTA даёт
+16 п.п. узнаванию-оседанием и утраивает ошибку места у сравнения-по-градации). Там пара путей
была вшита руками; здесь тот же вопрос задаётся ЛЮБОЙ паре считываний.

⚠ ЧЕГО ПРИБОР НЕ ДЕЛАЕТ. Он не расщепляет и ничего не правит в субстрате — он отвечает, ЕСТЬ ЛИ
величина, на которой оператор расщепления вообще можно построить. Отрицательный ответ так же
ценен: тогда линия закрыта числом, а не отложена.

⚠⚠ ЛОВУШКА ЭТОГО МЕСТА, названная вперёд: семейство бывает плохо УЗНАВАЕМО САМО ПО СЕБЕ (его
члены правда почти одинаковы), и это ЗАКОННОЕ различие, а не теснота. Прибор, не отличающий его
от дефекта, ПРОИЗВОДИТ дефект. Поэтому у каждого замера стоит контроль «то же семейство ОДНО во
вместилище»: не выросло в одиночестве — значит теснота ни при чём.

⊗⊗⊗ И ПРИБОР УЖЕ ПОЙМАЛ СЕБЯ ТРИЖДЫ — первая редакция давала FAIL по трём вопросам из четырёх,
и все три были ЕГО дефектами, а не ответом мира:
  · **бар ① стоял ЗАДОМ НАПЕРЁД** — требовал, чтобы давление было БОЛЬШИМ («иначе мерить нечего»),
    тогда как проверяемое утверждение ровно обратное: давление не вынуждает расщепления. Малое
    давление есть ПОДТВЕРЖДЕНИЕ гипотезы, а гейт читал его как провал;
  · **считывание-градация было подстроено под ТОЖДЕСТВО**: оно спрашивало, сохраняет ли код
    порядок исходных сходств, а «без преобразования» сохраняет его ТОЧНО по построению (+1.000).
    Соперник, который не может выиграть, — не соперник. Заменено на потребительскую величину:
    ОЦЕНИТЬ НЕПРЕРЫВНУЮ КООРДИНАТУ по градации резонанса (то самое «где я» в метрах, на котором
    kWTA и погорел в `dentate_probe`);
  · **вычитание среднего несло ОБЩЕЕ состояние** через `_state={}` в умолчании — бегущее среднее
    текло между семействами, вместилищами и сидами. Декоррелятор теперь настраивается НА НАБОРЕ
    и применяется к члену, как он и устроен на самом деле.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/split_pressure_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core.belief_core import BeliefCore  # noqa: E402
from core.dentate import DentateGyrus  # noqa: E402

SEEDS = (0, 1, 2)
N_MEMBERS = 12          # членов в семействе
N_TEST = 4              # предъявлений на члена
FEAT = 64               # ширина признака (до проекции в фазы)
SIGHT_COS = 0.90        # СХОДСТВО предъявления с прототипом — «то же, увиденное иначе»


def _u(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / (n + 1e-9)


# ── МАТЕРИАЛ: два семейства с ЗАЛОЖЕННОЙ структурой ──────────────────────────
def make_family(rng, kind: str, n=N_MEMBERS, d=FEAT):
    """kind='распахнутое' — члены независимы (уже разведены).
       kind='слипшееся'  — ОБЩАЯ компонента плюс плавный ход вдоль одной оси: так устроены виды
                           вдоль маршрута (каждый кадр похож на все, и порядок в них есть).
    Возвращает (прототипы, координата члена t ∈ [0,1] — та НЕПРЕРЫВНАЯ величина, которую
    считывание-сравнение обязано восстановить)."""
    t = np.linspace(0.0, 1.0, n)
    if kind == "распахнутое":
        proto = rng.normal(size=(n, d))
    else:
        base = rng.normal(size=d)
        drift = rng.normal(size=d)
        # ⊗ РАЗМАХ ПЕРЕ-КАЛИБРОВАН 08-10 вместе с материалом предъявлений: при прежних 2.2
        # члены расходились так широко, что «слипшееся» семейство переставало быть трудным —
        # самопроверка мерила различие, которого нет. Здесь ход вдоль оси МАЛЫЙ (0.45), то
        # есть соседи по маршруту правда почти одинаковы, и узнавание обязано просесть.
        proto = base[None, :] + 0.45 * t[:, None] * drift[None, :] + 0.06 * rng.normal(size=(n, d))
    return _u(proto), t


def at_cos(rng, a, target: float):
    """Вектор с ЗАДАННЫМ косинусом к `a`. ⊗⊗⊗ ЗДЕСЬ БЫЛ ГЛАВНЫЙ ДЕФЕКТ ПРИБОРА (найден 08-10):
    предъявления делались как `a + 0.35·normal(d)`, и «0.35» читалось как «слегка». На деле у
    `normal(64)` норма ≈ 8, то есть шум входил с весом 2.8 против 1 у сигнала — предъявление
    выходило ПОЧТИ ЧУЖИМ (cos ≈ 0.3), а не «тем же, увиденным иначе». Все числа узнавания
    (40-50%) были числами на чужом материале.
    ⊙ Единица дрожи не была НАЗВАНА — та же болезнь, что «величина считается в одном, а живёт в
    другом», только в материале прибора. Здесь она названа прямо: СХОДСТВО."""
    z = rng.normal(size=a.shape)
    z = z - (z @ a) * a
    z = _u(z)
    return _u(target * a + np.sqrt(max(0.0, 1.0 - target * target)) * z)


def sightings(rng, proto, k=N_TEST, target=SIGHT_COS):
    """Предъявления члена — тот же прототип при ОБЪЯВЛЕННОМ сходстве `target`."""
    return [np.stack([at_cos(rng, proto[i], target) for _ in range(k)])
            for i in range(proto.shape[0])]


# ── ПРЕОБРАЗОВАНИЯ ПРЕДСТАВЛЕНИЯ (декорреляторы) ─────────────────────────────
# ⚠ Все стоят ДО проекции в фазы, и это не деталь реализации: у единичной фазы нет амплитуды,
# на которую делить, поэтому декорреляция фаз может быть только МЕТРИКОЙ, не преобразованием
# (`wave-operations.ru.md`, границы честности). После проекции делить уже нечего.
# ⚠ Декоррелятор НАСТРАИВАЕТСЯ на наборе и ПРИМЕНЯЕТСЯ к члену — иначе он несёт состояние
# между наборами и меряет порядок вызовов вместо себя.
class TNone:
    name = "без преобразования"

    def fit(self, _proto, _dg):
        return self

    def __call__(self, v):
        return v


class TKwta:
    name = "разреживание kWTA"

    def fit(self, _proto, dg):
        self._dg = dg
        return self

    def __call__(self, v):
        return self._dg(v)


class TDemean:
    name = "вычитание среднего"

    def fit(self, proto, _dg):
        self._m = np.asarray(proto, dtype=float).mean(0)
        return self

    def __call__(self, v):
        return _u(np.asarray(v, dtype=float) - self._m)


TRANSFORMS = (TNone, TKwta, TDemean)


# ── ДВА СЧИТЫВАНИЯ ОДНОГО ВМЕСТИЛИЩА ─────────────────────────────────────────
def readout_settle(bc, keys, tests, tf):
    """① УЗНАВАНИЕ ОСЕДАНИЕМ — «ЧТО это». Живёт ОРТОГОНАЛЬНОСТЬЮ: сливающиеся бассейны сажают
    поле в смесь. → (доля верных · средний overlap · доля оседаний, где кто-то ВЫИГРАЛ поле)."""
    hit = tot = won = 0
    ov = []
    for k, key in enumerate(keys):
        for v in tests[k]:
            got, score = bc.recognize(bc._project(tf(v)))
            hit += int(got == key)
            won += int(bool(getattr(bc, "_settled_won", True)))
            tot += 1
            ov.append(float(score))
    return hit / max(1, tot), float(np.mean(ov)) if ov else 0.0, won / max(1, tot)


def readout_gradation(proto, t, sight, tf):
    """② СРАВНЕНИЕ ПО ГРАДАЦИИ — «ГДЕ на шкале». Потребительская величина: восстановить
    непрерывную координату по градации резонанса (ровно «где я» из `dentate_probe`, где kWTA
    утроил ошибку). Живёт ГРАДАЦИЯМИ: нужен ЗАПАС между «похоже» и «очень похоже».
    → 1 − нормированная ошибка ∈ (−∞..1], больше лучше; тождество здесь НЕ оптимально."""
    codes = _u(np.stack([np.asarray(tf(p), dtype=float).ravel() for p in proto]))
    err = []
    for i in range(proto.shape[0]):
        for v in sight[i]:
            q = _u(np.asarray(tf(v), dtype=float).ravel())
            r = np.clip(codes @ q, 0.0, None)
            if r.sum() <= 1e-9:
                err.append(1.0)
                continue
            w = r / r.sum()
            err.append(abs(float(w @ t) - float(t[i])))
    # нормировка на разброс СЛУЧАЙНОЙ догадки — бар не с потолка, а из самой шкалы
    chance = float(np.mean([abs(a - b) for a in t for b in t]))
    return 1.0 - float(np.mean(err)) / max(1e-9, chance)


def vessel(seed, n_units, families, tcls, dg):
    """Посадить перечисленные семейства в ОДНО вместилище и считать оба считывания."""
    bc = BeliefCore(n_units=n_units, seed=seed)
    keys, tests = [], []
    grads = []
    for tag, proto, t, sight in families:
        tf = tcls().fit(proto, dg)
        for i in range(proto.shape[0]):
            key = f"{tag}:{i}"
            bc.plant_belief(key, tf(proto[i]))
            keys.append(key)
            tests.append([tf(v) for v in sight[i]])
        grads.append(readout_gradation(proto, t, sight, tf))
    hit = tot = 0
    ov, ev = [], []
    for k, key in enumerate(keys):
        for v in tests[k]:
            got, score = bc.recognize(bc._project(v))
            hit += int(got == key)
            tot += 1
            ov.append(float(score))
            # ⚠ БЕЗ умолчания: `getattr(..., 0.0)` здесь был бы ровно тем стыком, что отдаёт ЧИСЛО
            # вместо поломки — и прибор молча мерил бы константу (класс E).
            ev.append(float(bc._settled_ev))
    return (hit / max(1, tot), float(np.mean(ov)), float(np.mean(grads)), float(np.mean(ev)))


ACC, OV, GRAD, EV = 0, 1, 2, 3


# ── ЖИВОЙ МАТЕРИАЛ: сверка на том же органе и той же семье, что у `dentate_probe` ────
# ⊙⊙ ЗАЧЕМ ОН ЗДЕСЬ. Синтетика доказывает свойство СВОЕЙ МОДЕЛИ. Вопрос ② («расходятся ли
# аргмаксы») обязан быть задан там, где ответ НЕ ЗАЛОЖЕН, и на том органе, у которого известный
# ответ есть: `dentate_probe` мерил kWTA перед `vision_concepts` (оседание) и перед сравнением
# рабочей памяти, и получил +16 п.п. на одном пути против ×3 ошибки места на другом. Здесь тот же
# материал, тот же орган — и вопрос задаётся ОДНИМ прибором обоим считываниям.
def _live_families(root, n_frames=8):
    import glob as _glob
    import tempfile
    import subprocess
    from PIL import Image
    from adapters.phase_visual import RetinalPhaseAdapter
    from adapters.phase_chromatic import ChromaticPhaseAdapter
    ret, chrom = RetinalPhaseAdapter(), ChromaticPhaseAdapter()

    def look(im):
        g = _u(np.abs(np.asarray(ret.encode_complex(im))))
        c = np.asarray(chrom.encode_complex(im))
        return np.concatenate([g, _u(np.concatenate([c.real, c.imag]))])

    out = []
    for p in sorted(_glob.glob(os.path.join(root, "media", "*.mp4"))):
        name = os.path.splitext(os.path.basename(p))[0]
        if name in ("text1", "text2"):
            continue
        d = tempfile.mkdtemp(prefix="split_")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "0.2", "-i", p, "-t", "8.0",
                        "-vf", "scale=256:144", "-r", "1", os.path.join(d, "%03d.png")],
                       capture_output=True)
        fs = sorted(_glob.glob(os.path.join(d, "*.png")))[:n_frames]
        if len(fs) < 6:
            continue
        feats = np.stack([look(np.asarray(Image.open(f).convert("RGB"), float)) for f in fs])
        out.append((name, feats, np.linspace(0.0, 1.0, len(fs))))
    return out


def live_stage(root):
    from core.vision_concepts import VisionConcepts
    fams = _live_families(root)
    if len(fams) < 3:
        print("   [SKIP] нужно ≥3 годных клипа в media/")
        return None
    print(f"   {len(fams)} живых семей (виды одной сцены), кадров на семью "
          f"{fams[0][1].shape[0]} · чётные учат, нечётные спрашивают")
    dg = DentateGyrus(seed=5)

    def run(tag):
        vc = VisionConcepts()
        pre = (lambda X: X)
        if tag == "вычитание среднего":
            allf = np.concatenate([f for _, f, _ in fams])
            m = allf.mean(0)
            pre = lambda X: _u(np.asarray(X, dtype=float) - m)   # noqa: E731
        for name, feats, _ in fams:
            for i in range(0, feats.shape[0], 2):
                vc.learn(pre(feats[i]), name)
        vc._separate = (tag == "разреживание kWTA")
        # ① ЧТО ЭТО — узнавание оседанием, тот же орган и тот же вопрос, что у `dentate_probe`
        hit = tot = 0
        for name, feats, _ in fams:
            for i in range(1, feats.shape[0], 2):
                got, _s = vc.recognize(pre(feats[i]))
                hit += int(got == name)
                tot += 1
        # ② ГДЕ НА ШКАЛЕ — восстановить МОМЕНТ внутри своей сцены по градации резонанса
        err, chance = [], []
        for _name, feats, t in fams:
            tr = list(range(0, feats.shape[0], 2))
            code = _u(np.stack([np.asarray(vc._dg(pre(feats[i])) if vc._separate
                                           else pre(feats[i]), dtype=float).ravel() for i in tr]))
            tt = t[tr]
            for i in range(1, feats.shape[0], 2):
                q = _u(np.asarray(vc._dg(pre(feats[i])) if vc._separate
                                  else pre(feats[i]), dtype=float).ravel())
                r = np.clip(code @ q, 0.0, None)
                w = r / r.sum() if r.sum() > 1e-9 else np.ones_like(r) / len(r)
                err.append(abs(float(w @ tt) - float(t[i])))
            chance.append(float(np.mean([abs(a - b) for a in tt for b in t[1::2]])))
        return hit / max(1, tot), 1.0 - float(np.mean(err)) / max(1e-9, float(np.mean(chance)))

    res = {}
    print(f"   {'преобразование':>20}   {'① какая это сцена':>20}   {'② момент в сцене':>20}")
    for tag in ("без преобразования", "разреживание kWTA", "вычитание среднего"):
        a, g = run(tag)
        res[tag] = (a, g)
        print(f"   {tag:>20}   {100*a:>19.1f}%   {g:>+20.3f}")
    a_s = max(res, key=lambda k: res[k][0])
    a_g = max(res, key=lambda k: res[k][1])
    print(f"   argmax ① : {a_s}\n   argmax ② : {a_g}")
    ok = a_s != a_g
    print(f"   {'PASS' if ok else 'FAIL'} — на ЖИВОМ материале аргмаксы "
          f"{'РАСХОДЯТСЯ' if ok else 'совпали'}")
    print("   ⚠ ② считается КОСИНУСОМ по кодам, а не органом сравнения рабочей памяти — стенд,")
    print("     не режим потребителя. Число со стенда в режим потребителя не переносится.")
    return ok


# ── ЖИВЫЕ СЧИТЫВАНИЯ ОДНОГО ВМЕСТИЛИЩА ──────────────────────────────────────
# ⊗⊗⊗⊗ ПОЧЕМУ ЭТА СТАДИЯ ЗАМЕНИЛА ТУ, ЧТО СТОЯЛА В ПЛАНЕ. Роадмап требовал «дать вопросу „где на
# шкале“ НАСТОЯЩЕГО потребителя» — и это упирается в тупик, который надо назвать: известный случай
# (`dentate_probe`) сравнивал `vision_concepts` с чанкером МЕСТА, а это ДВА РАЗНЫХ ВМЕСТИЛИЩА.
# Расщепление там уже произошло, и «аргмаксы разошлись» доказывало бы его задним числом.
# ⇒ Оператору нужен случай, где ОДНО вместилище служит ДВУМ считываниям. Он найден переписью
# читателей: у `VisionConcepts` второе считывание (`prediction_error`) не читает НИКТО — значит
# считывание у него одно и вопрос не возникает; а у `belief_core` живых читателей несколько:
# `familiarity` (5), `related`, `theme_fit`, `field_resonance` — при `recognize`/`track` рядом.
#
# И требования у пары ПРОТИВОПОЛОЖНЫ по построению, а не по вкусу:
#   · `recognize` — ОСЕДАНИЕ: живёт ортогональностью, сливающиеся бассейны сажают поле в смесь;
#   · `familiarity` — ВЫСОТА ПИКА над фоном: живёт ГРАДАЦИЯМИ, ей нужен запас между «похоже» и
#     «очень похоже», который разреживание как раз и выбрасывает.
# ⇒ если их аргмаксы по преобразованию разойдутся, у оператора расщепления впервые есть ЖИВОЙ
# подсудимый; если совпадут — линия закрыта на своём лучшем кандидате, и это тоже ответ.
def live_readouts(seed: int = 0, n=10):
    from core.belief_core import BeliefCore
    import numpy as _np

    rng = _np.random.default_rng(seed)
    dg = DentateGyrus(seed=seed + 5)
    D = 96
    base = rng.normal(size=D)
    known = _u(base[None, :] + 1.4 * rng.normal(size=(n, D)))        # выученные — вокруг СВОЕЙ основы
    # ⊗ ПЕРВАЯ РЕДАКЦИЯ БРАЛА ЧУЖИХ ИЗ ТОГО ЖЕ РАСПРЕДЕЛЕНИЯ (`base + шум`), и «запас» выходил
    # ОТРИЦАТЕЛЬНЫМ: незнакомое оказывалось знакомее знакомого. Это не дефект `familiarity`, а
    # различие, которого НЕТ ПО ПОСТРОЕНИЮ — родня «соперника, который не может выиграть».
    # Чужие обязаны лежать в ДРУГОЙ области, иначе «встречал ли я это» нечего спрашивать.
    alien = _u(rng.normal(size=(n, D)))                              # НЕ выученные — своей основы нет
    tests = [np.stack([at_cos(rng, known[i], SIGHT_COS) for _ in range(4)]) for i in range(n)]

    def run(tag):
        tf = {"без преобразования": lambda X: X,
              "разреживание kWTA": lambda X: dg(X),
              "вычитание среднего": lambda X: _u(_np.asarray(X, float) - known.mean(0))}[tag]
        bc = BeliefCore(n_units=256, seed=seed)
        for i in range(n):
            bc.plant_belief(f"k{i}", tf(known[i]))
        # ① УЗНАВАНИЕ ОСЕДАНИЕМ — «что это»
        hit = tot = 0
        for i in range(n):
            for v in tests[i]:
                got, _s = bc.recognize(bc._project(tf(v)))
                hit += int(got == f"k{i}")
                tot += 1
        # ② FAMILIARITY — «встречал ли я это». Величина ГРАДУАЛЬНА, и судится она РАЗДЕЛЕНИЕМ
        #    выученного от чужого, нормированным на собственный разброс: то же «зажать и посмотреть
        #    на потребителя», только потребитель здесь — сам показатель.
        fk = [float(bc.familiarity(tf(v))) for i in range(n) for v in tests[i]]
        fa = [float(bc.familiarity(tf(a))) for a in alien]
        sd = float(_np.std(fk + fa))
        sep = (float(_np.mean(fk)) - float(_np.mean(fa))) / sd if sd > 1e-9 else 0.0
        return hit / max(1, tot), sep

    res = {}
    print(f"   {'преобразование':>20}   {'① recognize (что это)':>22}   {'② familiarity (запас, σ)':>26}")
    for tag in ("без преобразования", "разреживание kWTA", "вычитание среднего"):
        a, s = run(tag)
        res[tag] = (a, s)
        print(f"   {tag:>20}   {100*a:>21.1f}%   {s:>+26.3f}")
    a_r = max(res, key=lambda k: res[k][0])
    a_f = max(res, key=lambda k: res[k][1])
    print(f"   argmax ① recognize   : {a_r}\n   argmax ② familiarity : {a_f}")
    ok = a_r != a_f
    print(f"   {'PASS' if ok else 'FAIL'} — на ОДНОМ живом вместилище аргмаксы "
          f"{'РАСХОДЯТСЯ ⇒ у оператора есть подсудимый' if ok else 'совпали ⇒ расщеплять нечего'}")
    return ok, res


def main():
    print("split_pressure_probe — вынуждено ли расщепление, и знает ли об этом само вместилище")
    print(f"\n{N_MEMBERS} членов на семейство · {N_TEST} предъявления на члена · "
          f"признак {FEAT} · сиды {list(SEEDS)}\n")

    rows = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        dg = DentateGyrus(seed=seed + 5)
        A, tA = make_family(rng, "распахнутое")
        B, tB = make_family(rng, "слипшееся")
        fam_A = ("распахн", A, tA, sightings(rng, A))
        fam_B = ("слипш", B, tB, sightings(rng, B))
        r = {}
        r["вместе"] = vessel(seed, 256, [fam_A, fam_B], TNone, dg)
        r["вырасти"] = vessel(seed, 512, [fam_A, fam_B], TNone, dg)
        r["A одно"] = vessel(seed, 256, [fam_A], TNone, dg)
        r["B одно"] = vessel(seed, 256, [fam_B], TNone, dg)
        for tcls in TRANSFORMS:
            r["T:" + tcls.name] = vessel(seed, 256, [fam_B], tcls, dg)
        rows[seed] = r

    def col(key, idx):
        return [rows[s][key][idx] for s in SEEDS]

    def fmt(vals, pct=False):
        return " / ".join(f"{100*v:.1f}%" if pct else f"{v:+.3f}" for v in vals)

    # ── 0 · САМОПРОВЕРКА ────────────────────────────────────────────────────────
    print("=== 0 · САМОПРОВЕРКА — видит ли прибор ЗАЛОЖЕННОЕ различие ===")
    print("   узнавание, семейство ОДНО во вместилище:")
    print(f"     распахнутое (члены независимы)   {fmt(col('A одно', ACC), True)}")
    print(f"     слипшееся   (общая компонента)   {fmt(col('B одно', ACC), True)}")
    s0 = np.mean(col("A одно", ACC)) - np.mean(col("B одно", ACC)) > 0.15
    print(f"   {'PASS' if s0 else 'FAIL'} — прибор различает заложенное; "
          f"ноль без этого не значил бы ничего")

    # ── 1 · ДАВЛЕНИЕ и лечится ли оно РОСТОМ ────────────────────────────────────
    print("\n=== 1 · ДАВЛЕНИЕ — вынуждает ли соседство, или лечится РОСТОМ ===")
    print(f"   оба семейства ВМЕСТЕ, n=256      {fmt(col('вместе', ACC), True)}")
    print(f"   оба ВМЕСТЕ, вместилище ВДВОЕ     {fmt(col('вырасти', ACC), True)}")
    print(f"   каждое ОТДЕЛЬНО (среднее двух)   "
          f"{fmt([0.5*(rows[s]['A одно'][ACC] + rows[s]['B одно'][ACC]) for s in SEEDS], True)}")
    together = np.mean(col("вместе", ACC))
    grown = np.mean(col("вырасти", ACC))
    apart = np.mean([0.5 * (rows[s]["A одно"][ACC] + rows[s]["B одно"][ACC]) for s in SEEDS])
    loss = apart - together
    print(f"   цена СОСЕДСТВА (отдельно − вместе) {100*loss:+.1f} п.п. · "
          f"РОСТ даёт {100*(grown-together):+.1f} п.п.")
    # ⊙ Бар выведен из проверяемого утверждения, а не из размера эффекта: давление не вынуждает
    #   расщепления РОВНО ТОГДА, когда рост возвращает не меньше, чем стоило соседство.
    s1 = (grown - together) >= max(0.0, loss)
    print(f"   {'PASS' if s1 else 'FAIL'} — {'давление НЕ вынуждает: рост покрывает соседство целиком'
                                            if s1 else 'рост НЕ покрывает — соседство вынуждает само'}")

    # ── 2 · НЕСОВМЕСТИМОСТЬ — расходятся ли аргмаксы ────────────────────────────
    print("\n=== 2 · НЕСОВМЕСТИМОСТЬ — у двух считываний РАЗНЫЙ argmax по преобразованию? ===")
    print(f"   {'преобразование':>20}   {'① узнавание (что)':>20}   {'② координата (где)':>20}")
    best = {}
    for tcls in TRANSFORMS:
        a = np.mean(col("T:" + tcls.name, ACC))
        g = np.mean(col("T:" + tcls.name, GRAD))
        best[tcls.name] = (a, g)
        print(f"   {tcls.name:>20}   {100*a:>19.1f}%   {g:>+20.3f}")
    arg_settle = max(best, key=lambda k: best[k][0])
    arg_grad = max(best, key=lambda k: best[k][1])
    spread_s = max(v[0] for v in best.values()) - min(v[0] for v in best.values())
    spread_g = max(v[1] for v in best.values()) - min(v[1] for v in best.values())
    print(f"   argmax ① узнавания : {arg_settle}")
    print(f"   argmax ② координаты: {arg_grad}")
    s2 = arg_settle != arg_grad and spread_s > 0.05 and spread_g > 0.05
    print(f"   {'PASS' if s2 else 'FAIL'} — аргмаксы "
          f"{'РАСХОДЯТСЯ' if arg_settle != arg_grad else 'совпали'}, "
          f"размах {100*spread_s:.1f} п.п. · {spread_g:.3f}")
    print("   ⊙ ЗАКОН, если PASS: тесно — расти · коррелировано — декоррелировать ·")
    print("     АРГМАКСЫ РАЗОШЛИСЬ — расщеплять, и только тогда. Одно вместилище не может нести")
    print("     двух преобразований, потому что преобразование у него ОДНО по построению.")

    # ── 3 · ОНЛАЙНОВЫЙ СИГНАЛ — знает ли вместилище о перекосе БЕЗ учителя ──────
    print("\n=== 3 · ОНЛАЙНОВЫЙ СИГНАЛ — виден ли перекос БЕЗ разметки? ===")
    print(f"   {'':>18} {'overlap':>10} {'запас победителя':>18} {'верность (учитель)':>20}")
    for k in ("A одно", "B одно", "вместе", "вырасти"):
        print(f"   {k:>18} {np.mean(col(k, OV)):>+10.3f} {np.mean(col(k, EV)):>+18.3f} "
              f"{100*np.mean(col(k, ACC)):>19.1f}%")
    out = {}
    for tag, idx in (("overlap", OV), ("запас победителя", EV)):
        xs, ys = [], []
        for s in SEEDS:
            for k in ("A одно", "B одно", "вместе", "вырасти"):
                xs.append(rows[s][k][idx])
                ys.append(rows[s][k][ACC])
        xs, ys = np.asarray(xs), np.asarray(ys)
        xa, ya = xs - xs.mean(), ys - ys.mean()
        den = float(np.sqrt((xa * xa).sum() * (ya * ya).sum()))
        out[tag] = float((xa * ya).sum() / den) if den > 1e-9 else 0.0
        # ⚠ ПОТОЛОК ПРИБОРА: корреляция против почти неподвижной величины вырождается.
        print(f"   corr({tag} БЕЗ учителя, верность ПО учителю) = {out[tag]:+.3f}"
              f"   [собственный разброс {tag}: σ {np.std(xs):.4f}]")
    s3 = max(out.values()) > 0.5
    print(f"   {'PASS' if s3 else 'FAIL'} — "
          f"{'сигнал есть: вместилище может судить о себе САМО'
             if s3 else 'без учителя перекос НЕ виден ни одной из двух величин'}")

    # ── 4 · ЖИВОЙ МАТЕРИАЛ — тот же вопрос ② там, где ответ НЕ заложен ──────────
    print("\n=== 4 · ЖИВЫЕ СЕМЬИ — расходятся ли аргмаксы на настоящем входе? ===")
    s4 = live_stage(_ROOT)

    # ── 5 · ОДНО ВМЕСТИЛИЩЕ, ДВА ЖИВЫХ СЧИТЫВАНИЯ ──
    print("\n=== 5 · ОДНО ВМЕСТИЛИЩЕ, ДВА ЧИТАЕМЫХ СЧИТЫВАНИЯ (`belief_core`) ===")
    print("   ⊙ `recognize` живёт ОРТОГОНАЛЬНОСТЬЮ · `familiarity` (5 читателей) — ГРАДАЦИЯМИ")
    # ⊙ СИДЫ СМЕТАЮТСЯ: один сид остаётся одним сидом, а расхождение аргмаксов обязано
    #   держаться, иначе это рябь материала, а не требование считывания.
    _v = []
    for _sd in SEEDS:
        print(f"   ── сид {_sd} ──")
        _ok, _r = live_readouts(seed=_sd)
        _v.append(_ok)
    s5 = all(_v)
    print(f"   {'PASS' if s5 else 'FAIL'} — аргмаксы расходятся на {sum(_v)}/{len(_v)} сидах")
    print("\n=== verdict ===")
    ok = s0 and s1 and s2 and s3 and bool(s4) and bool(s5)
    print(f"  {'PASS' if ok else 'FAIL'} — расщепление имеет вычислимую подпись, "
          f"и она отличима от давления")
    print("  ⚠ Материал СИНТЕТИЧЕСКИЙ, с известным ответом — это самопроверка МЕХАНИЗМА, а не")
    print("    замер субстрата: синтетическая проба доказывает свойство своей модели. Следующий")
    print("    шаг — те же четыре вопроса на ЖИВЫХ семьях (виды сцен ⊥ буквы), где ответ неизвестен.")
    print("  ⚠⚠ ГРАНИЦЫ, БЕЗ КОТОРЫХ ЧИСЛА ЧИТАЮТСЯ ШИРЕ, ЧЕМ ОНИ ЕСТЬ:")
    print("    · СВЕРКА ЗАКРЫТА НАПОЛОВИНУ. Считывание ① на живом материале ВОСПРОИЗВЕЛО известный")
    print("      случай и сильнее его (`dentate_probe` 40%→56%, здесь 5.0%→80.0% при случайном 20%)")
    print("      — на СИНТЕТИКЕ же kWTA проигрывает, и это разница РЕЖИМА, а не спор о факте:")
    print("      там фазовый Хопфилд напрямую и дрожь предъявления сравнима с шагом между членами.")
    print("      ⇒ синтетику читать как самопроверку механизма, живое — как замер органа;")
    print("    · ② НА ЖИВОМ НЕ РАЗДЕЛЯЕТ (размах 0.015 при уровне 0.28), и это дефект ПОСТАНОВКИ,")
    print("      а не ответ: второй потребитель взят СТЕНДОМ (косинус по четырём якорям), тогда как")
    print("      у известного случая им был чанкер рабочей памяти на маршруте, в МЕТРАХ. ⇒ пока")
    print("      второе считывание не станет настоящим потребителем, «аргмаксы совпали» не значит")
    print("      «несовместимости нет»;")
    print("    · corr ③ снята ПО УСЛОВИЯМ (4 условия × 3 сида = 12 точек), а условия различаются")
    print("      теснотой ПО ПОСТРОЕНИЮ. Это ответ на «есть ли онлайновый заместитель», а не")
    print("      корреляция ВНУТРИ условия. Внутри-условную мерить на живом потоке.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
