"""Piper + два тона + два узора. Каждый взгляд заново кодируется без ключа объекта."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hearing.ear import Ear
from house.device import host_threads
from memory.field import BeliefCore, GRAIN_S, THING, WORD
from memory.perirhinal import Familiarity


def main():
    host_threads()
    bc = BeliefCore(n_units=2048, k_bonds=32)
    bc._use_labels = False
    ear, eye = Ear(), Familiarity()
    ear.read("собака кошка")
    names = [bc.project(ear.code(w)) for w in ("собака", "кошка")]
    sounds = []
    t = np.arange(8500) / 22050
    for f in (320, 1800):
        wav = np.sin(2*np.pi*f*t) * np.hanning(t.size)
        event, = ear.hear_audio_events(np.pad(wav, (2500, 2500)))
        sounds.append(bc.project(event["code"]))
    views = np.stack([np.eye(16), np.fliplr(np.eye(16))])

    def live(view, sound, spoken=False):
        start = bc.lived_to
        end = start + 9 * GRAIN_S
        if view is not None:
            bc.input(THING, bc.project(eye.code(views[view])), start, end)
        bc.input(WORD, sounds[sound], start, end, stream="mic")
        if spoken:
            bc.input(WORD, names[sound], start, end, stream="voice")
        bc.live_to(end)

    def gaze(title):
        cues = bc.project_rows(eye.codes(views.reshape(2, -1)))
        weights = bc.tuned(THING, cues)
        print(title, weights.round(3))
        return weights[0] - weights[1]

    for _ in range(6):
        live(0, 0, True)
        live(1, 1, True)
    cues = bc.project_rows(eye.codes(views.reshape(2, -1)))
    for i, name in enumerate(names):
        prediction = bc._bond_read(bc._MA_tot, bc._z(name))
        response = ((cues.mul(1j).exp() @ prediction.conj()).real / bc.n).cpu().numpy()
        print("имя", i, response.round(3))
        assert response[i] > response[1-i]
    live(0, 0)
    known = gaze("знакомая пара")
    live(1, 0)
    assert gaze("подмена") > abs(known)
    live(None, 0)
    assert gaze("тон после подмены") > 0
    for _ in range(10):
        live(1, 0)
    live(None, 0)
    assert gaze("тон после серии") < 0
    assert not bc._labels


if __name__ == "__main__":
    main()
