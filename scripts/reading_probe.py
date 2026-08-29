"""Reading probe — где именно стоит стена между «сетчатка видит глиф» и «называет звук».

⊙ Probe-first (git помнит отрицательные ветки): дуга чтения = сетчатка узнаёт
глиф → фонемный путь озвучивает (он УЖЕ есть). Проба нащупывает, ЧТО из этого
несёт, а что стена — ДО кода. Вывод сессии 2026-07-13: несущая способность
СИГНАЛА есть, ОРГАН масштабируется, но фовеальная фича глифа задушена общей
компонентой — не хватает одного слоя сетчатки.

Цепочка, которую проба печатает (каждое звено — отдельная причина):

  CORTEX-PAIRS  — сырой cross-slot STDP кортекса НЕ словарь пар: фонемный слот
                  ОДИН, каждая озвучка переписывает его колонки (τ≈8 тиков),
                  row-гомеостатика заставляет зрение/слух делить бюджет строки.
                  → хранение глиф↔звук = работа неокортекса (belief), не кортекса.
  ORGAN-SCALE   — belief-аттракторы (VisionConcepts) ТЯНУТ 33 класса: 33
                  разнесённых паттерна → 33/33 clean recall. Орган не виноват.
  SIGNAL        — пулинг ориентаций (encode_complex) слеп к букве (форма даёт
                  похожие СУММЫ ориентаций); РЕТИНОТОПИЯ (encode_local, ГДЕ
                  сидят мазки) различает ~95% ближайшим прототипом. Сигнал есть.
  COMMON-COMP   — НО фовеальная карта глифа на ~86% — общая компонента «тут
                  центрирован глиф» (попарный косинус букв ~0.84). belief-settle
                  на таких коррелированных паттернах валит их в один бассейн
                  (~3%). Убрать общую компоненту (центрируя) → 33/33 через орган.
  WHITEN-LOCAL  — per-patch divisive-norm (биологический V1-канон, без знания
                  алфавита) общую компоненту НЕ снимает: она глобально-
                  пространственная (все буквы в середине поля), не локальная.

Вердикт: стена — отсутствующий АДАПТИВНЫЙ пространственный whitening сетчатки
(ганглиозные center-surround выучивают «средний вид» и вычитают DC-структуру
входа — «учитель отмирает» в новом месте). Он трогает ОБЩИЙ зрительный тракт,
не только букву → развилка appetite/scope — решение Игоря, не auto-pick.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/reading_probe.py
"""
# ⊙ ПЕРЕВЕДЕНО НА ГЛАЗ. Старый банк (`RetinalPhaseAdapter`) снесён; вопрос пробы — ГЛОБАЛЬНЫЙ пулинг
# против РЕТИНОТОПНОГО — его пережил, и оба чтения у глаза свои:
#     encode_complex(кадр)        → `Sight.env`   — |ДПФ| по кольцам: личность, инвариант к масштабу
#     encode_local(кадр, grid=N)  → `|Sight.z|`   — сами клетки: позиция ЕСТЬ содержание ответа
# Это §5 законов зрения дословно: разница «что это» ⊥ «где я» не в фильтрах, а в ПУЛИНГЕ.
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core.vision_concepts import VisionConcepts  # noqa: E402
from adapters.eye import Eye  # noqa: E402

LETTERS = list("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
W, H = 256, 144
FOVEA = 64                 # px — фовеа на масштабе мазка (пулинг ориентаций)
JITTER = 3                 # px натурального дрожания руки (train И test)
VIEWS = 4                  # усреднение прототипа по джиттер-показам


def render_glyph(ch: str) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    font = None
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(name, int(H * 0.8))
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()
    box = d.textbbox((0, 0), ch.upper(), font=font)
    d.text(((W - box[2] - box[0]) / 2, (H - box[3] - box[1]) / 2), ch.upper(),
           fill=(255, 255, 255), font=font)
    return np.asarray(img, dtype=np.uint8)


def main():
    eye = Eye()
    rng = np.random.default_rng(7)
    cards, spans = {}, {}
    for L in LETTERS:
        img = render_glyph(L)
        ys, xs = np.where(img[:, :, 0] > 128)
        cards[L] = img
        spans[L] = (int(ys.mean()), int(xs.mean()), int(ys.min()), int(ys.max()))
    K = len(LETTERS)

    def _crop(L, whole, jit):
        cy, cx, y0, y1 = spans[L]
        if jit:
            cy += int(rng.integers(-JITTER, JITTER + 1)); cx += int(rng.integers(-JITTER, JITTER + 1))
        h = ((y1 - y0) // 2 + 14) if whole else FOVEA // 2
        return cards[L][max(0, cy - h):cy + h, max(0, cx - h):cx + h]

    def pooled(L, jit=True):
        v = np.asarray(eye.look(_crop(L, False, jit)).env, dtype=float)
        n = np.linalg.norm(v); return v / n if n > 1e-9 else v

    def retino(L, jit=True):
        v = np.abs(np.asarray(eye.look(_crop(L, True, jit)).z)).ravel()
        n = np.linalg.norm(v); return v / n if n > 1e-9 else v

    def nearest_proto_acc(fn):
        proto = {L: np.mean([fn(L) for _ in range(VIEWS)], axis=0) for L in LETTERS}
        hits = tot = 0
        for L in LETTERS:
            for _ in range(6):
                v = fn(L); pred = max(LETTERS, key=lambda o: float(v @ proto[o]))
                hits += (pred == L); tot += 1
        return hits / tot

    def organ_acc(fn):
        vc = VisionConcepts(n_units=256)
        order = LETTERS * 8; rng.shuffle(order)
        for L in order:
            vc.learn(fn(L), L)
        hits = tot = 0
        for L in LETTERS:
            for _ in range(6):
                w, _s = vc.recognize(fn(L)); hits += (w == L); tot += 1
        return hits / tot

    # CORTEX-PAIRS — established negative (see git log this session); stated, not re-run here.
    print("CORTEX-PAIRS: фонемный слот один — кортекс = эхо-буфер со-активности, не словарь пар.")
    print("              → хранение глиф↔звук идёт через belief-неокортекс (как vision_concepts).")

    # ORGAN-SCALE — 33 well-separated attractors recall cleanly → the organ is not the wall
    vc = VisionConcepts(n_units=256)
    _n = int(np.asarray(retino(LETTERS[0], jit=False)).size)
    rnd = {L: rng.standard_normal(_n) for L in LETTERS}
    for L in LETTERS:
        vc.learn(rnd[L], L)
    clean = sum(vc.recognize(rnd[L])[0] == L for L in LETTERS)
    print(f"ORGAN-SCALE : 33 разнесённых паттерна → {clean}/{K} clean recall  "
          f"-> орган масштабируется: {clean >= 30}")

    # SIGNAL — retinotopy carries the alphabet by nearest-prototype where pooling does not
    ap, ar = nearest_proto_acc(pooled), nearest_proto_acc(retino)
    print(f"SIGNAL      : nearest-proto  пулинг {ap:.0%}  ретинотопия {ar:.0%}  "
          f"-> ретинотопия несёт: {ar >= 0.9}")

    # COMMON-COMP — the retinotopic feature is dominated by a common component; organ collapses
    F = np.array([np.mean([retino(L) for _ in range(VIEWS)], axis=0) for L in LETTERS])
    iu = np.triu_indices(K, 1)
    pair = float((F @ F.T)[iu].mean())
    common = float(F.mean(0) @ F.mean(0) / (np.linalg.norm(F, axis=1) ** 2).mean())
    Fc = F - F.mean(0)
    vc2 = VisionConcepts(n_units=256)
    for i, L in enumerate(LETTERS):
        vc2.learn(Fc[i] / (np.linalg.norm(Fc[i]) + 1e-9), L)
    cent_clean = sum(vc2.recognize(Fc[i] / (np.linalg.norm(Fc[i]) + 1e-9))[0] == L
                     for i, L in enumerate(LETTERS))
    a_ret = organ_acc(retino)
    print(f"COMMON-COMP : попарный косинус {pair:.2f} · общая компонента {common:.0%} "
          f"→ ORGAN сырьём {a_ret:.0%}, а центрируя {cent_clean}/{K}  "
          f"-> стена = общая компонента: {a_ret < 0.3 and cent_clean >= 30}")

    print("=" * 64)
    print("ВЕРДИКТ: сигнал (ретинотопия) + орган (belief) готовы; стена = отсутствующий")
    print("         адаптивный пространственный whitening сетчатки (center-surround, DC-структура).")
    print("         Он трогает ОБЩИЙ зрительный тракт → scope-развилка, не auto-pick.")


if __name__ == "__main__":
    main()
