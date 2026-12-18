"""Сравнение старого звукового события с полным потоком ESC-50. Метки видит только проверка."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
from urllib.request import urlretrieve

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hearing.ear import Ear
from hearing.stream import SoundStream
from house.device import host_threads, torch_device
from memory.field import BeliefCore, THING, GRAIN_S
from memory.perirhinal import Familiarity
from scripts.bench_animals import FILES, ROOT, WAV, stimuli

# Fold 5, одна запись на исходный файл, чередуем собаку и кошку.
CHECK = [
    "5-203128-A-0", "5-169983-A-5",
    "5-208030-A-0", "5-172299-A-5",
    "5-212454-A-0", "5-172639-A-5",
    "5-213855-A-0", "5-177614-A-5",
    "5-217158-A-0", "5-214759-A-5",
    "5-231762-A-0", "5-256452-A-5",
    "5-9032-A-0", "5-259169-A-5",
]


class Instant(SoundStream):
    """То же пространственное ребро без задержки и без пути через предыдущие такты."""

    def interfere(self, j):
        return j * self.core._lat.front(j).conj()


class UnitDelay(SoundStream):
    """Контроль с одним тактом на каждом ребре."""

    def interfere(self, j):
        past = self.core._lat.front(self.history[0])
        self.history[0] = j + past
        return j * past.conj()


def gaze(folder, download):
    """Две очередности каждого показа. После обучения остаются связи, быстрое поле гасим."""
    torch, _ = torch_device()
    photos = stimuli(folder, download)[0]
    for first in (0, 1):
        correct = np.zeros(2, dtype=int)
        for k in range(0, len(FILES), 2):
            bc, eye = BeliefCore(n_units=2048, k_bonds=32), Familiarity()
            signals = []
            for stem, _ in FILES[k:k+2]:
                sr, pcm = wavfile.read(folder / (stem + ".wav"))
                signals.append(SoundStream(bc, sr).feed(pcm / 32768.))
            for teach in (True, False):
                for i in (first, 1-first):
                    bc.wake_at(0)
                    if teach:
                        ph = bc.project(eye.code(photos[k+i]))
                        bc.input(THING, ph, 0, len(signals[i])*GRAIN_S, key=f"вещь:{i}")
                    cues = bc.project_rows(eye.codes(photos[k:k+2]))
                    response, attention = [], []
                    for wave, level in signals[i]:
                        bc.incident(wave, level)
                        bc.live_to(bc.lived_to + GRAIN_S)
                        if not teach:
                            y = bc._bond_read(bc._MA_tot, wave.sgn())
                            response.append((bc.Z[:2] @ y.conj()).real / bc.n)
                            attention.append(bc.tuned(THING, cues))
                    if not teach:
                        z = torch.stack(response).mean(0).cpu().numpy()
                        w = np.mean(attention, axis=0)
                        correct += [z[i ^ first] > z[1-(i ^ first)], w[i] > w[1-i]]
                        print(k//2, i, "MA (presentation order)", z, "gaze (dog, cat)", w, flush=True)
        print("first", first, "MA, gaze", correct, "of", len(FILES), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "scratchpad")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--gaze", action="store_true")
    args = parser.parse_args()
    host_threads()
    if args.gaze:
        return gaze(args.folder, args.download)
    torch, _ = torch_device()
    bc = BeliefCore(n_units=2048, k_bonds=32)
    ear = Ear()
    ear.read("собака кошка")
    ref = [stem for stem, _ in FILES]
    readings = []
    for stem in ref + CHECK:
        path = args.folder / (stem + ".wav")
        if args.download and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urlretrieve(WAV + path.name, path)
        sr, x = wavfile.read(path)
        x = x / 32768.
        events = deepcopy(ear).hear_audio_events(x, sr)
        peak = max(events, key=lambda e: np.mean(e["wav"]**2))
        row = {"peak": bc._z(bc.project(peak["code"]))}
        for cls in (Instant, UnitDelay, SoundStream):
            stream = cls(bc, sr)
            row[cls.__name__] = sum(z for z, _ in stream.feed(x))
        row["end"] = stream.trace
        readings.append(row)

    for name in readings[0]:
        x = torch.stack([r[name] for r in readings])
        x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-20)
        sim = (x @ x.conj().T).real.cpu().numpy()
        for part, group in [("dev", range(len(ref))), ("fold5", range(len(ref), len(x)))]:
            margins = np.array([[sim[i, j] - sim[i, j ^ 1]
                                 for j in range(i % 2, len(ref), 2) if i != j] for i in group])
            hits = np.count_nonzero(margins > 0)
            votes = np.count_nonzero(margins.mean(1) > 0)
            print(f"{part} {name}: {hits}/{margins.size}, mean per recording {votes}/{len(group)}")


if __name__ == "__main__":
    main()
