"""Один обратный и один прямой ход по MA. Метки доступны только проверке."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from house.device import host_threads, torch_device
from memory.field import BeliefCore, GRAIN_S, THING, WORD
from memory.perirhinal import Familiarity


def power(x):
    return x.abs().square().sum()


def teach(seed, pairs):
    bc = BeliefCore(2048, k_bonds=32)
    rng = np.random.default_rng(seed)
    views, voices = rng.uniform(0, 2*np.pi, (2, pairs+1, bc.n))
    for _ in range(3):
        for j in range(pairs):
            t = bc.lived_to
            bc.input(THING, views[j], t, t+.24, key=f"вещь:{j}")
            bc.input(WORD, voices[j], t, t+.24)
            bc.live_to(t+.24)
    bc.wake_at(0)
    return bc, views, voices, rng


def contrast(seed):
    """У одних и тех же активных сборок меняем только прогноз для чтения взгляда."""
    bc, views, voices, rng = teach(seed, 8)
    scores = []
    for cue in np.concatenate([voices[:-1], rng.uniform(0, 2*np.pi, (8, bc.n))]):
        z = bc._z(cue)
        bc.wake_at(0)
        for _ in range(8):
            bc.incident(z, 1.)
            bc.live_to(bc.lived_to + GRAIN_S)
        after = bc.tuned(THING, views[:-1])
        forecast = bc._forecast
        bc._forecast = bc._residual(z, bc._bond_read(bc._MA_tot, z))
        before = bc.tuned(THING, views[:-1])
        bc._forecast = forecast
        winners = [w.argmax() if (w == w.max()).sum() == 1 else -1 for w in (before, after)]
        scores.append([np.ptp(before), np.ptp(after), *winners])
    return np.array(scores)


def synthetic(seed, pairs):
    torch, dev = torch_device()
    bc, views, voices, rng = teach(seed, pairs)
    A = bc._MA_tot
    tags = torch.stack([bc._lat.hop(bc._z(v)) for v in views[:-1]])
    z = bc._z(voices[0])
    foreign = bc._z(voices[-1])
    missing = torch.as_tensor(rng.permutation(bc.n) < bc.n//2, device=dev)

    def recovery(x):
        visible = x.masked_fill(missing, 0)
        r, _, e = bc.counterwave(visible)
        return 1 - power((x-(r-e))[missing]) / power(x[missing])

    def explained(x):
        r, _, e = bc.counterwave(x)
        return 1 - power(e) / power(r)

    def direction(x):
        return (tags @ x.conj()).real / bc.n

    _, alone, _ = bc.counterwave(z)
    r, hidden, e = bc.counterwave(z, bc._bond_read(A, bc._z(views[1])))
    _, met, _ = bc.counterwave(z, bc._bond_read(A, bc._z(views[0])))
    # Эхо без вычитания собственного ребра. На незнакомом тот же пассивный шаг.
    naive = (A * bc._bond_read_back(A, foreign)[bc._lat.nbr]).mean(1)
    alpha = ((foreign.conj() @ naive).real / power(naive).clamp_min(1e-30)).clamp(0, 1)
    fake = 1 - power(foreign-alpha*naive)/power(foreign)
    scores = direction(hidden)
    return torch.stack([recovery(z), recovery(foreign), explained(z), explained(foreign), fake,
                        direction(alone)[0], scores[0], direction(met)[0],
                        (scores[0] > scores[1:].max()).float(), 1-power(e)/power(r)]).cpu().numpy()


def animals(folder):
    from scipy.io import wavfile
    from hearing.stream import SoundStream
    from scripts.bench_animals import FILES, stimuli
    from scripts.bench_stream import CHECK
    torch, _ = torch_device()
    photos = stimuli(folder, False)[0]
    sounds = []
    ear = BeliefCore(2048, k_bonds=32)
    for stem in [k for k, _ in FILES] + CHECK:
        sr, pcm = wavfile.read(folder / (stem + ".wav"))
        waves = SoundStream(ear, sr).feed(pcm / 32768.)
        sounds.append([(z.sgn(), a) for z, a in waves if a and z.any()])

    def read(bc, sig):
        tags = torch.stack([bc._lat.hop(z) for z in bc.Z[:2]])
        scores = []
        for x, weight in sig:
            direct = bc._bond_read(bc._MA_tot, x)
            r, h, e = bc.counterwave(x)
            scores.append(weight * torch.cat([(bc.Z[:2] @ direct.conj()).real / bc.n,
                                               (tags @ h.conj()).real / bc.n,
                                               (power(r)-power(e)).reshape(1)/bc.n]))
        return (torch.stack(scores).sum(0) / sum(a for _, a in sig)).cpu().numpy()

    for swap in (0, 1):
        results = []
        for k in range(0, len(FILES), 2):
            bc, eye = BeliefCore(2048, k_bonds=32), Familiarity()
            for i in (0, 1):
                bc.wake_at(0)
                sig = sounds[k+(i^swap)]
                bc.input(THING, bc.project(eye.code(photos[k+i])), 0, len(sig)*GRAIN_S)
                for wave, level in sig:
                    bc.incident(wave, level)
                    bc.live_to(bc.lived_to+GRAIN_S)
            bc.wake_at(0)
            results.append([read(bc, sig) for sig in sounds[k:k+2] + sounds[len(FILES):]])
        for title, group in (("Показанные", slice(2)), ("Fold 5", slice(2, None))):
            rows = np.array(results)[:, group].reshape(-1, 5)
            winner = np.arange(len(rows)) % 2 ^ swap
            hits = [np.sum(rows[np.arange(len(rows)), j+winner] > rows[np.arange(len(rows)), j+1-winner])
                    for j in (0, 2)]
            print(title, "перестановка", swap, "прямой и обратный", *hits, "из", len(rows),
                  "снятая доля энергии", round(float(rows[:, 4].mean()), 5), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--animals", action="store_true")
    parser.add_argument("--gaze", action="store_true")
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()
    host_threads()
    if args.animals:
        animals(Path(__file__).resolve().parents[1] / "scratchpad")
    elif args.gaze:
        data = np.stack([contrast(i) for i in range(args.start, args.start + args.count)])
        print("Размах весов взгляда, прямой прогноз и встречная волна")
        print("Свои", data[:, :8, :2].mean((0, 1)), "чужие", data[:, 8:, :2].mean((0, 1)))
        print("Верных", (data[:, :8, 2:] == np.arange(8)[None, :, None]).sum((0, 1)), "из", args.count*8)
    else:
        print("Скрытая половина (свой, чужой), снятая энергия (свой, чужой, чужой с самовозвратом),")
        print("отклик (один, подмена, совпадение), доля побед, снятая энергия при подмене")
        for count in (2, 8, 24):
            rows = [synthetic(seed, count) for seed in range(args.start, args.start + args.count)]
            print(count, np.mean(rows, 0).round(6), flush=True)
