"""Вестибулярный вход: где низ, как тянет и как крутит. encode(...) → (phases, gains) длины VESTIBULAR_DIM.

Отолиты меряют удельную силу одним вектором `g − a` (гравитацию от своего ускорения орган не отличает);
поперечная часть кладётся фазором с тем же углом `α`, которым сетчатка размечает спицы (`adapters/eye`), —
«низ» и смотрящие вниз клетки в одном алфавите. Каналы дают скорость поворота (`turn`) отдельно от направления.
"""
from __future__ import annotations

import numpy as np

TWO_PI = 2.0 * np.pi
G = 9.81                     # м/с²

# Каналы органа; ширина слота берётся отсюда.
VESTIBULAR_CHANNELS = ("down", "surge", "load", "turn")
VESTIBULAR_DIM = len(VESTIBULAR_CHANNELS)

# Каждый канал обезразмерен своим физическим пределом:
TURN_REF = np.pi             # рад/с — пол-оборота в секунду, предел головы и кузова
LOAD_REF = 1.0               # g отклонения от веса покоя: 0 g — падение, 2 g — вдавило


def felt_down(pitch: float = 0.0, roll: float = 0.0, elev: float = 0.0,
              accel_fwd: float = 0.0, accel_lat: float = 0.0,
              accel_up: float = 0.0) -> tuple:
    """Ощущаемый низ в координатах глаза (x вправо, y вверх, z по взгляду), в единицах g.

    `pitch` — наклон тела носом вниз (рад), `roll` — крен вправо (рад), `elev` — подъём взгляда над
    горизонтом тела (рад, `gaze_y` глаза); ускорения — м/с². Рыскания нет: оно не меняет, где низ.
    → (поперечная часть комплексом, часть вдоль взгляда, модуль).
    """
    e = float(elev) - float(pitch)          # подъём линии взгляда над горизонтом мира
    r = float(roll)
    ce, se, cr, sr = np.cos(e), np.sin(e), np.cos(r), np.sin(r)
    # Гравитация единичной длины в системе глаза: смотрю прямо → (0,−1,0); смотрю в зенит → (0,0,−1).
    gx, gy, gz = -ce * sr, -ce * cr, -se
    # собственное ускорение вычитается тем же вектором: орган меряет `g − a`
    ax, ay, az = float(accel_lat) / G, float(accel_up) / G, float(accel_fwd) / G
    fx, fy, fz = gx - ax, gy - ay, gz - az
    return complex(fx, fy), float(fz), float(np.sqrt(fx * fx + fy * fy + fz * fz))


def encode(pitch: float = 0.0, roll: float = 0.0, elev: float = 0.0,
           accel_fwd: float = 0.0, accel_lat: float = 0.0, accel_up: float = 0.0,
           turn: float = 0.0) -> tuple:
    """(VESTIBULAR_DIM,) фазы ⊕ усиления; `turn` — рад/с. Без входа орган отдаёт вес покоя."""
    tr, fwd, mag = felt_down(pitch, roll, elev, accel_fwd, accel_lat, accel_up)

    def _val(v: float) -> float:
        """Значение ∈ [−1,1] → фаза, как во всём субстрате: нейтраль — π."""
        return float((np.clip(v, -1.0, 1.0) + 1.0) * np.pi) % TWO_PI
    phases = np.array([
        float(np.angle(tr) % TWO_PI),                       # меридиан, по которому тянет
        _val(fwd),                                          # тяга вдоль взгляда
        _val((mag - 1.0) / LOAD_REF),                       # подъём · спуск · кочка
        _val(float(turn) / TURN_REF),                       # скорость поворота (каналы)
    ], dtype=float)
    gains = np.array([min(1.0, abs(tr)), 1.0, 1.0, 1.0], dtype=float)
    return phases, gains
