"""Может ли стоячее поле объяснить смену вида собственным движением?"""
import gc
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vision.eye import default_eye
from vision.look import Vision


def scene(seed):
    """Две независимые фактуры на сфере. При повороте меняется луч камеры."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[-120:120, -160:160] / 160
    azimuth, height = np.arctan(x), np.arctan(y / np.sqrt(1+x*x))
    patterns = rng.normal(size=(2, 18, 3)) * [42, 42, 3]

    def frame(yaw, mix):
        a = azimuth + yaw
        left, right = [sum(np.sin(k*a + l*height + p) for k, l, p in waves) for waves in patterns]
        # Заменяется только участок в центре, поворот камеры остаётся тем же.
        w = mix * np.exp(-((a*a + height*height) / .08)**2)
        gray = 128 + 100*np.tanh((left + w*(right-left))/4)
        return np.repeat(gray[..., None], 3, axis=-1).astype(np.uint8)
    return frame


def look(frame, sign, replace):
    gc.collect()  # Предыдущая запись CUDA должна освободиться до захвата следующей.
    eye = Vision()
    result = []
    for i in range(-6, 7):
        step = np.radians(.6)
        mix = np.clip((i+2)/4, 0, 1) if replace else 0
        own = dict(turn=(step*sign, 0), step_s=.06)
        m = eye.see(frame(i*step, mix), None, (0., 0.), (0., 0.), i == -6,
                    own, {"fov_deg": 90.}, lambda *_: (None, None))
        field = m["field"]
        shift = field.shift_at([[0., 0.]])[0]
        correction = np.linalg.norm(shift + own["turn"]) / step
        center = field.ecc <= default_eye().thf
        local = field.unexplained[center].mean()
        rim = field.unexplained[~center].mean()
        result.append([correction, m["surprise"], field.unabsorbed, local, local-rim])
    return np.array(result)


def experiment(seed):
    frame = scene(seed)
    # После начала смены фактуры. Датчик и кадры можно менять независимо.
    return np.stack([look(frame, sign, change)[5:].mean(0)
                     for sign, change in [(1, False), (-1, False), (1, True), (-1, True)]])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    scores = np.stack([experiment(i) for i in range(args.start, args.start + args.count)])
    print("Поправка хода / шаг, неожиданность, холст, фовея, разность с периферией")
    labels = ("Поворот", "Обратная копия", "Подмена", "Оба")
    for label, row in zip(labels, scores.mean(0)):
        print(label, row.round(4))
    for i, j in ((1, 0), (2, 0), (3, 2), (3, 1)):
        print(labels[i], ">", labels[j], (scores[:, i] > scores[:, j]).sum(0), "из", len(scores))
