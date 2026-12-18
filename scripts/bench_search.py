"""Две фотографии, два голоса, две расстановки. Взгляд читает только поле глаза."""
import gc
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hearing.stream import SoundStream
from house.device import host_threads
from memory.field import BeliefCore, GRAIN_S
from memory.things import ThingFloor
from scripts.bench_animals import FILES, ROOT
from vision.colliculus import Gaze
from vision.eye import default_eye, view_at, VIEW_PARTS
from vision.look import Vision

DT = 3 * GRAIN_S
FOV = 30
OFFSET = 5.5
OWN = dict(turn=(0., 0.), neck=None, ahead=0., step_s=DT)


def scene(images):
    frame = np.full((240, 320, 3), 128, np.uint8)
    for picture, angle in images:
        x = 160 + round(160 * np.tan(np.radians(angle)) / np.tan(np.radians(FOV/2)))
        frame[94:146, x-26:x+26] = picture
    return frame


def look(frame, count):
    gc.collect()
    vision, gaze = Vision(), Gaze()
    gaze.eye = (0., 0.)
    # Сначала заполняем стоячее поле. Движение и вход в память разрешены с шестого кадра.
    for j in range(5 + count):
        g, shift, saccade = gaze.now(OWN["turn"], False)
        m = vision.see(frame, None, g, shift, saccade, OWN, dict(fov_deg=FOV), lambda *_: (None, None))
        if j >= 5:
            yield gaze, m, np.degrees(g)


def floor(bc):
    return ThingFloor(SimpleNamespace(substrate=SimpleNamespace(belief_core=bc),
                                     _core=threading.RLock(), _frame_dt=DT, _clock=0.))


def hear(bc, signal):
    for wave, level in signal:
        bc.incident(wave, level)
        bc.live_to(bc.lived_to + GRAIN_S)


def voice(bc, stem):
    sr, pcm = wavfile.read(ROOT / "scratchpad" / (stem + ".wav"))
    return SoundStream(bc, sr).feed(pcm / 32768.)


def learn(files):
    bc = BeliefCore(2048, k_bonds=32)
    bc._use_labels = False
    things = floor(bc)
    photos, views, signals = [], [], []
    for stem, name in files:
        image = cv2.imread(str(ROOT / "scratchpad" / name))
        if image is None:
            raise FileNotFoundError(name)
        photos.append(cv2.resize(image, (52, 52), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        _, m, _ = next(look(scene([(photos[-1], 0)]), 1))
        views.append(m["view"])
        signals.append(voice(bc, stem))
        bc.wake_at(0)
        things.rt._frame_dt = len(signals[-1]) * GRAIN_S
        things.moment(m["view"], m["at"], True, m["field"].shift_at)
        hear(bc, signals[-1])
    bc.wake_at(0)
    return bc.to_dict(), things.to_dict(), photos, views, signals


def explained(z, y, sound, prediction):
    """Энергия, снятая прямым прогнозом из смеси вида и звука, в среднем за время звучания."""
    def dot(u, v):
        return (u.conj() * v).real.sum(-1)

    def total(a, b, c, d):
        # Re <a+b, c+d> по всем парам, без тензора клетки × время × узлы.
        return dot(a, c)[:, None] + dot(b, d)[None, :] + (a @ d.mH + c @ b.mH).real

    xy = total(z, sound, y, prediction)
    xx = total(z, sound, z, sound)
    yy = total(y, prediction, y, prediction)
    g = (xy / yy.clamp_min(1e-30)).clamp(0, 1)
    return ((2*xy - g*yy) * g / xx.clamp_min(1e-30)).mean(1)


def field(bc, things, signal):
    """Проба на замороженной MA. Ухо уже слышало signal, клетка предлагает только свой вид."""
    import torch

    def predict(z):
        return bc._residual(z, bc._bond_read(bc._MA_tot, z))

    waves = [(z.sgn(), a) for z, a in signal if a > 0]
    if not waves:
        return lambda views: np.zeros(len(views))
    sound = torch.stack([z*a for z, a in waves])
    p = torch.stack([predict(z)*a for z, a in waves])

    def energy(views):
        z = (1j * bc.project_rows(things.cortex.codes(views))).exp().to(p.dtype)
        y = torch.stack([predict(v) for v in z])
        return explained(z, y, sound, p).cpu().numpy()

    return energy


def jump(m, energy):
    # Та же карта, тот же диапазон усиления. Нулевой отклик оставляет поле без смещения.
    def template(views):
        power = energy(views)
        return power / power.max() if power.max() > 0 else np.ones(len(views))

    gaze = Gaze()
    gaze.eye = (0., 0.)
    gaze.next(m, None, template, None, None, None, None, OWN, DT)
    g, _, _ = gaze.now(OWN["turn"], False)
    return np.degrees([g])


def search(state, cortex, frame, views, signal, blind=False):
    bc = BeliefCore.from_dict(state)
    things = floor(bc)
    things.wake(cortex)
    start = len(signal)//2
    hear(bc, signal[:start])
    path, weights = [], [things.template(views)]
    for gaze, m, position in look(frame, 12):
        things.rt._clock = bc.lived_to
        things.moment(m["view"], m["at"], m["saccade"], m["field"].shift_at)
        template = things.template if not blind and things.minded() else None
        gaze.next(m, None, template, None, None, None, None, OWN, DT)
        path.append(position)
        hear(bc, signal[start:start+3])
        start += 3
        weights.append(things.template(views))
    return np.array(path), np.array(weights)


def contact(path, angles):
    return np.hypot(path[:, :1] - angles, path[:, 1:]) <= np.degrees(default_eye().thf)


def first(hits, i):
    return bool(hits.any() and hits[hits.any(axis=1)][0, i])


def main():
    host_threads()
    for swap in (0, 1):
        totals, scores, gaps = np.zeros(5, int), np.zeros(3, int), []
        change = [[], []]
        for k in range(0, len(FILES), 2):
            # Перестановка меняет совместный опыт, фотографии всегда в одном порядке.
            pair = [(FILES[k+(i ^ swap)][0], FILES[k+i][1]) for i in range(2)]
            state, cortex, photos, views, signals = learn(pair)
            bc = BeliefCore.from_dict(state)
            things = floor(bc)
            things.wake(cortex)
            known, novel, whole = [], [], []
            for i, signal in enumerate(signals):
                other = voice(bc, FILES[(k+2+(i ^ swap)) % len(FILES)][0])
                known.append(field(bc, things, signal[:len(signal)//2]))
                novel.append(field(bc, things, other[:len(other)//2]))
                whole.append(field(bc, things, signal))
                e = whole[i](views)
                gaps.append(e[i] - e[1-i])
            for flip in (0, 1):
                angles = np.array([-OFFSET, OFFSET]) * (-1 if flip else 1)
                frame = scene(zip(photos, angles))
                _, m, _ = next(look(frame, 1))
                # Координаты объектов нужны только для измерения качества периферических видов.
                loci = np.radians(np.column_stack([angles, np.zeros(2)]))
                side = view_at(m["sight"], loci, None, m["field"], VIEW_PARTS)
                if not swap:
                    plain, _ = search(state, cortex, frame, views, signals[0], True)
                for i, signal in enumerate(signals):
                    e = whole[i](side)
                    known_hit = contact(jump(m, known[i]), angles)[0, i]
                    novel_hit = contact(jump(m, novel[i]), angles)[0, i]
                    scores += [e[i] > e[1-i], known_hit, novel_hit]
                    if swap:
                        continue
                    path, w = search(state, cortex, frame, views, signal)
                    hits = contact(path, angles)
                    totals += [w[0, i] > w[0, 1-i], first(contact(plain, angles), i), first(hits, i),
                               hits[:, i].any(), hits[-1, i]]
                    if hits.any():
                        t = hits.any(axis=1).argmax()
                        preference = w[:, i] - w[:, 1-i]
                        change[int(hits[t, i])].append(preference[t+1] - preference[t])
            print("swap", swap, "pair", k//2, "cumulative peripheral, known, novel", scores, flush=True)
        print("less residual on match", sum(d > 0 for d in gaps), "of", len(gaps), "mean gap", np.mean(gaps))
        if not swap:
            print("template, blind first, first, ever, last", totals, "of", 2*len(FILES))
            for name, delta in zip(("miss", "hit"), change):
                print(name, "preference change on first contact", np.round(delta, 5))


if __name__ == "__main__":
    main()
