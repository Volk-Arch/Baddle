"""medium — СРЕДА КАК ФИЗИЧЕСКАЯ СИСТЕМА (Игорь 10-27: «как бы строил физик; мышление — это волны»): не поведение дома, а
свойства его среды — где её рабочая точка, как она отвечает на толчок, сколько держит и как это зависит от размера.
  КРИТИЧНОСТЬ — дом прожил разговор (12 реплик), 60 с тишины: зажигания по окнам шириной в средний промежуток между ними
       (Beggs & Plenz 2003; окно в одно зерно дробит распространение — σ 0.17 там, где на своём окне 0.72) → ветвление σ —
       потомков на предка в соседних окнах (σ = 1 — критическая точка, < 1 — гаснет, > 1 — разгорается); лавины — подряд
       непустые окна: сколько, крупнейшая, наклон распределения размеров (у критической −3/2);
  ОТКЛИК — тот же дом в тишине слышит одно слово: присутствие среды Σx по зёрнам, время спада до 1/e пика, сколько сборок
       зажглось за 5 с (восприимчивость);
  ЁМКОСТЬ — голая среда n осцилляторов (256 · 1024) запоминает P слов (каждое звучит дважды) случайными кодами и кодами с
       общей долей ½ (коды мира не случайны), потом каждое звучит с шумом фаз (σ 0.5 рад): узнано своим законом тождества
       среды — доля по P/n;
  МАСШТАБ — мир имён (`checks.names`, сид 1, круг 0 → ночь → круг 1) при n 256 и 1024: своё, ложные, место.
Печать без баров: рабочая точка среды ещё не мерена, бары — после первого замера.
"""
from __future__ import annotations

import gc

import numpy as np

from checks import Bar, mouth, pin, runtime

GRAIN = 0.03


def _ignitions(rt, seconds: float) -> np.ndarray:
    """Зажигания среды по зёрнам за `seconds` тишины: прибор слушает поток среды (`live_to`), органы — как живут."""
    bc = rt.substrate.belief_core
    counts, orig = [], bc.live_to

    def listen(t, pressure=0.0, **kwargs):
        out = orig(t, pressure, **kwargs)
        counts.extend(sum(c > 0 for _, c in keys) for _t, keys in out)
        return out
    bc.live_to = listen
    try:
        for _ in range(int(round(seconds / 0.2))):
            rt.live(0.2)
    finally:
        bc.live_to = orig
    return np.asarray(counts, dtype=float)


def _avalanches(n: np.ndarray) -> list:
    """Лавины — подряд непустые зёрна → их размеры (сумма зажиганий)."""
    out, s = [], 0.0
    for v in n:
        if v > 0:
            s += v
        elif s > 0:
            out.append(s)
            s = 0.0
    if s > 0:
        out.append(s)
    return out


def _slope(sizes) -> float:
    """Наклон распределения размеров лавин в логарифмических корзинах (nan — мало лавин)."""
    s = np.asarray(sizes, dtype=float)
    if s.size < 20 or s.max() <= s.min():
        return float("nan")
    edges = np.unique(np.logspace(0, np.log10(s.max() + 1), 10).round())
    h, e = np.histogram(s, bins=edges)
    w = np.diff(e)
    mid = np.sqrt(e[:-1] * e[1:])
    ok = h > 0
    if ok.sum() < 3:
        return float("nan")
    return float(np.polyfit(np.log(mid[ok]), np.log(h[ok] / w[ok]), 1)[0])


def _criticality_and_response(seed: int) -> dict:
    from _tracts import LIFE
    from speech.conversation import read_into_field
    pin()
    rt = runtime(seed)
    for s in LIFE:
        read_into_field(rt, s, "user_message")
    rt.hear_out()
    g = _ignitions(rt, 60.0)
    b = max(1, int(round(g.size / max(g.sum(), 1.0))))           # окно — средний промежуток между зажиганиями
    n = g[: g.size // b * b].reshape(-1, b).sum(1)
    anc, des = n[:-1], n[1:]
    sigma = float(des[anc > 0].sum() / max(anc[anc > 0].sum(), 1.0))
    av = _avalanches(n)
    bc = rt.substrate.belief_core
    rt.live(5.0)
    before = []
    for _ in range(int(2.0 / GRAIN)):
        rt.live(GRAIN)
        before.append(float(bc.x.sum()))
    lit_keys, xs = set(), []
    orig = bc.live_to

    def listen(t, pressure=0.0, **kwargs):
        out = orig(t, pressure, **kwargs)
        for _t, keys in out:
            lit_keys.update(k for k, c in keys if c > 0)
        return out
    read_into_field(rt, "кот", "book")
    bc.live_to = listen
    try:
        for _ in range(int(9.0 / GRAIN)):
            rt.live(GRAIN)
            xs.append(float(bc.x.sum()))
    finally:
        bc.live_to = orig
    xs = np.asarray(xs)
    base = float(np.median(before))
    peak = int(np.argmax(xs))
    over = xs - base
    after = np.flatnonzero(over[peak:] < over[peak] / np.e)
    decay = float(after[0] * GRAIN) if after.size else float("inf")
    return {"sigma": sigma, "grains": g.size, "bin": b, "events": float(g.sum()), "aval": len(av),
            "largest": max(av) if av else 0.0, "slope": _slope(av), "base": base, "peak": float(xs[peak]),
            "peak_at": peak * GRAIN, "decay": decay, "lit": len(lit_keys)}


def _codes(P: int, n_in: int, share: float, rng) -> np.ndarray:
    """P входов ширины `n_in`: случайные, с общей долей `share` (единичные)."""
    common = rng.standard_normal(n_in)
    X = rng.standard_normal((P, n_in))
    X = np.sqrt(share) * common[None, :] / np.linalg.norm(common) * np.sqrt(n_in) + np.sqrt(1 - share) * X
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def _capacity(n_units: int, P: int, share: float) -> float:
    """Голая среда `n_units` осцилляторов: P слов звучат дважды, потом каждое — с шумом фаз; доля узнанных своими."""
    from memory.field import WORD, BeliefCore
    pin()
    bc = BeliefCore(n_units=n_units, seed=1)
    rng = np.random.default_rng(7)
    X = _codes(P, 128, share, rng)
    ph = [bc.project(x) for x in X]
    keys, t = [], 0.0
    for p in range(P):
        for _rep in (0, 1):                                        # дважды подряд: второе звучание захватывает первое
            k = bc.input(WORD, ph[p], t, t + 0.3)
            bc.live_to(t + 0.45)
            t += 0.45
        keys.append(k)
    ok = 0
    for p in range(P):
        noisy = (ph[p] + rng.normal(0.0, 0.5, ph[p].shape)) % (2 * np.pi)
        lead, _e, same = bc.explain(WORD, noisy, 0)
        ok += int(same and lead == keys[p])
    return ok / P


def _names_at(n_units: int) -> dict:
    """Мир имён (`checks.names._life`, сид 1, с ночью) домом из `n_units` осцилляторов."""
    import checks.names as cn
    from house.substrate import Substrate
    from memory.field import BeliefCore
    from memory.hippocampus import Hippocampus
    born = Substrate.__dict__["fresh"]
    Substrate.fresh = classmethod(lambda cls, seed=42: cls(hippocampus=Hippocampus(),
                                                           belief_core=BeliefCore(n_units=n_units, seed=int(seed))))
    try:
        return cn._life(1, True)
    finally:
        Substrate.fresh = born


def run(ctx) -> list:
    if not mouth():
        return [Bar("среда как физическая система", "рта нет — пропущено", "", None)]
    bars = []
    for seed in (42, 1):
        r = _criticality_and_response(seed)
        bars += [Bar(f"критичность · особь {seed}: ветвление σ · лавин · крупнейшая · наклон",
                     f"σ {r['sigma']:.2f} (окно {r['bin']} зёрен) · зажиганий {r['events']:.0f} за {r['grains']} зёрен · лавин {r['aval']} · "
                     f"крупнейшая {r['largest']:.0f} · наклон {r['slope']:.2f}", "", None),
                 Bar(f"отклик · особь {seed}: Σx фон → пик (через) · спад до 1/e · зажглось сборок за 9 с",
                     f"{r['base']:.2f} → {r['peak']:.2f} ({r['peak_at']:.2f} с) · {r['decay']:.2f} с · {r['lit']}", "", None)]
        gc.collect()
    for share in (0.0, 0.5):
        row = []
        for n_units in (256, 1024):
            row.append(" ".join(f"{P}:{_capacity(n_units, P, share):.2f}" for P in (32, 128, 512)))
            gc.collect()
        bars.append(Bar(f"ёмкость, общая доля кодов {share:.1f}: P:узнано при n 256 | 1024", " | ".join(row), "", None))
    for n_units in (256, 1024):
        r = _names_at(n_units)
        bars.append(Bar(f"масштаб · мир имён при n {n_units}: своё · чужое · ложных · место",
                        f"{r['own']}/{r['named_enc']} · {r['foreign_enc']} · {r['false']}/{r['looks_unnamed']} · "
                        f"{r['place_ok']}/{r['visits']}", "", None))
        gc.collect()
    return bars
