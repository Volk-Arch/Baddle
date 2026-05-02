"""8-region РГК-карта состояний по химическому профилю.

Каждый регион — целевой профиль (DA, 5HT, NE, ACh, GABA) ∈ [0,1]⁵. Nearest
по L2-расстоянию в 5D пространстве.

Использование:
    from .user_state_map import nearest_named_state
    state = nearest_named_state(da=0.7, s=0.5, ne=0.4, ach=0.8, gaba=0.5)
    # → {"key": "explore", "label": "Исследование", "emoji": "🟡", ...}

Это **состояние юзера как такового** (не sync_regime FLOW/REST/PROTECT/CONFESS,
который про синхронизацию с системой). Profile notation: ↑↑↑=1.0, ↑↑=0.85,
↑=0.7, ↗=0.6, ↔=0.5, ↘=0.4, ↓=0.3, ↓↓=0.15, ↓↓↓=0.0.

См. [docs/neurochem-design.md § Пары-регуляторы](../docs/neurochem-design.md)
для физической интерпретации каждого региона через chem-профиль.
"""

# (key, da, 5ht, ne, ach, gaba, emoji, label_ru, advice)
# 8-region map:
#   🔵 ПОТОК       | DA↑, ACh↑, NE↗, 5-HT↗               | Фокус + гибкость
#   🟢 УСТОЙЧИВОСТЬ| 5-HT↑, GABA↑                        | Спокойствие, рутина
#   🟠 ФОКУС/ТРЕВОГА| NE↑↑, 5-HT↓, GABA↓                 | Туннельное внимание
#   🟡 ИССЛЕДОВАНИЕ| ACh↑, DA↗, NE↓                      | Любопытство, аналогии
#   🔴 ПЕРЕГРУЗ    | NE↑↑↑, GABA↓↓                       | Хаос, скачки
#   ⚫ ЗАСТОЙ      | DA↓↓                                | Вязкость, повторение
#   ⚪ ВЫГОРАНИЕ   | DA↓, NE↑(хрон), ACh↓                | Цинизм, автоматизм
#   ✨ ИНСАЙТ      | ACh↑↑, DA(пик)                      | Новый аттрактор
_STATES = [
    # key,        da,   5ht,  ne,   ach,  gaba, emoji, label,             advice
    ("flow",      0.70, 0.60, 0.60, 0.70, 0.50, "🔵", "Поток",          "Оптимальная вовлечённость. Сложные задачи сейчас."),
    ("stable",    0.50, 0.85, 0.40, 0.50, 0.85, "🟢", "Устойчивость",   "Спокойствие, терпение. Рутина — ОК."),
    ("focus",     0.60, 0.30, 0.90, 0.40, 0.30, "🟠", "Фокус-Тревога",  "Туннельное внимание. Выдох 8 сек, расфокусировка взгляда."),
    ("explore",   0.60, 0.50, 0.30, 0.90, 0.50, "🟡", "Исследование",   "Любопытство, аналогии. Сузить конус если распыляешься."),
    ("overload",  0.50, 0.20, 1.00, 0.50, 0.15, "🔴", "Перегруз",       "Хаос, скачки. STOP: заземление + 4-7-8 дыхание ×3."),
    ("apathy",    0.15, 0.50, 0.30, 0.40, 0.60, "⚫", "Застой",         "Вязкость, повторение. Сдвиг фазы: холод + 5 движений."),
    ("burnout",   0.30, 0.40, 0.70, 0.30, 0.50, "⚪", "Выгорание",      "Цинизм, автоматизм. Восстановление: 10 мин тишины."),
    ("insight",   0.85, 0.50, 0.40, 0.95, 0.50, "✨", "Инсайт",         "Запиши/озвучь сразу. Зафиксируй аттрактор."),
]


def _clamp_target(da: float, s: float, ne: float,
                   ach: float, gaba: float) -> tuple:
    """Clamp neurochem axes в [0, 1]^5 — общий вход для _compute_distances."""
    return (
        max(0.0, min(1.0, float(da))),
        max(0.0, min(1.0, float(s))),
        max(0.0, min(1.0, float(ne))),
        max(0.0, min(1.0, float(ach))),
        max(0.0, min(1.0, float(gaba))),
    )


def _compute_distances(target: tuple) -> list[tuple]:
    """Single-source compute (Slice 3 collapse 2026-05-02): L2 distances
    target → каждому из 8 anchors. Используется обе публичные функции —
    nearest (argmin) и proximities (softmax). Returns list of
    (key, distance, coord, emoji, label, advice).
    """
    out: list[tuple] = []
    for entry in _STATES:
        key, td, ts, tn, ta, tg, emoji, label, advice = entry
        candidate = (td, ts, tn, ta, tg)
        d = sum((target[i] - candidate[i]) ** 2 for i in range(5)) ** 0.5
        out.append((key, d, candidate, emoji, label, advice))
    return out


def nearest_named_state(da: float, s: float, ne: float,
                         ach: float, gaba: float) -> dict:
    """Ближайший регион РГК-карты к (da, 5ht, ne, ach, gaba) по L2-дистанции.

    Returns {key, label, advice, emoji, distance, coord} где coord — целевой
    профиль ближайшего региона в порядке (da, 5ht, ne, ach, gaba).

    Single-source через `_compute_distances` (общий с `named_state_proximities`).
    """
    target = _clamp_target(da, s, ne, ach, gaba)
    distances = _compute_distances(target)
    key, dist, coord, emoji, label, advice = min(distances, key=lambda x: x[1])
    return {
        "key": key,
        "label": label,
        "advice": advice,
        "emoji": emoji,
        "distance": round(dist, 3),
        "coord": list(coord),
    }


def list_named_states() -> list[dict]:
    """UI может читать полный список для рендера карты."""
    return [
        {"key": k, "da": d, "serotonin": h, "ne": n, "ach": a, "gaba": g,
         "emoji": emoji, "label": label, "advice": advice}
        for k, d, h, n, a, g, emoji, label, advice in _STATES
    ]


def named_state_proximities(da: float, s: float, ne: float,
                              ach: float, gaba: float,
                              scale: float = 0.3) -> dict:
    """Slice 3 (Rule 8): continuous proximity vector к каждому из 8 anchors.

    softmax(−d / scale) — close anchors получают высокую proximity, далёкие
    близко к 0. Sum proximities = 1.0 (probability distribution).

    `scale` controls how «sharp» blending: малый scale → almost one-hot
    (ближе к argmax); большой scale → uniform-ish blend. Default 0.3
    выбран эмпирически — typical L2 в 5D ∈ [0.3, 1.5], scale 0.3 даёт
    dominant 0.5-0.8 при clear winner и более равномерную dist при
    border-state.

    Returns: `dict[key → proximity ∈ [0, 1]]`. Используется decision layer
    (LLM hint blending, tone selection) вместо `if ns_key == "X"` branching.

    Single-source через `_compute_distances` (общий с `nearest_named_state`).
    """
    import math as _m
    target = _clamp_target(da, s, ne, ach, gaba)
    distances = _compute_distances(target)
    weights = [(key, _m.exp(-d / max(scale, 1e-6)))
               for key, d, _coord, _emoji, _label, _advice in distances]
    total = sum(w for _, w in weights)
    if total <= 0:
        # Degenerate: uniform fallback
        n = len(weights)
        return {k: 1.0 / n for k, _ in weights}
    return {k: w / total for k, w in weights}
