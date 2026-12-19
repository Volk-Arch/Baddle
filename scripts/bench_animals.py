"""Фото и голоса. В каждой паре первым идёт пёс. Для ядра это только волны."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
from urllib.request import urlretrieve

import cv2
import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hearing.ear import Ear
from house.device import host_threads
from memory.field import BeliefCore, GRAIN_S, THING, WORD
from memory.perirhinal import Familiarity
from vision.eye import default_eye, view_at, VIEW_PARTS
from vision.optics import frames
from scripts.render import look

WAV = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/"
JPG = "https://raw.githubusercontent.com/DeepuML/Cat-and-Dog-Classification-/c1256f7c5e99ad0f171d1f333da4e38273213a3a/dataset/train/"
FILES = [
    ("1-100032-A-0", "american_bulldog_200_jpg.rf.59376cb47c650dbe72573a44b73ad411.jpg"),
    ("1-34094-A-5", "Abyssinian_167_jpg.rf.1d367cb1cf82c1e5ebda79fda928cee5.jpg"),
    ("2-114280-A-0", "american_pit_bull_terrier_182_jpg.rf.80b6c1327c7e638c1eaec176bdd0f40c.jpg"),
    ("2-110010-A-5", "Bengal_174_jpg.rf.bbac947432fbff310b6be201bd9a3de7.jpg"),
    ("3-136288-A-0", "basset_hound_184_jpg.rf.a14d6070894dfaa9557adf8bfa8e16b9.jpg"),
    ("3-146964-A-5", "Birman_189_jpg.rf.29a9d3b4f764fc9e2cc6b78fbe5d30da.jpg"),
    ("4-182395-A-0", "beagle_180_jpg.rf.af5a3db676f33ab588bd65fd586fadb6.jpg"),
    ("4-120160-A-5", "Bombay_18_jpg.rf.68c07a9d844cc01b8bf5582d7d3c0e01.jpg"),
]


def stimuli(folder, download):
    ear = Ear()
    ear.read("собака кошка")
    names = [ear.code(w) for w in ("собака", "кошка")]
    photos, sounds = [], []
    for i, (stem, jpg) in enumerate(FILES):
        wav = stem + ".wav"
        if download:
            folder.mkdir(parents=True, exist_ok=True)
            for url, file in [(WAV, wav), (JPG + ("dog/", "cat/")[i % 2], jpg)]:
                if not (folder / file).exists():
                    urlretrieve(url + file, folder / file)
        image = cv2.imread(str(folder / jpg))
        if image is None:
            raise ValueError(f"Нет фотографии {jpg}. Для скачивания укажи --download")
        sight = look(default_eye(), frames(image, planes="BGR", fov_deg=10.), (0., 0.))
        photos.append(view_at(sight, [sight.gaze], None, None, VIEW_PARTS)[0])
        sr, data = wavfile.read(folder / wav)
        # Ухо привыкает к потоку. У всех проб одно исходное состояние до записи.
        events = deepcopy(ear).hear_audio_events(data / 32768., sr)
        sounds.append(max(events, key=lambda e: np.mean(e["wav"]**2))["code"])
    return np.stack(photos), sounds, names


def trial(photos, sounds, names, pair, swap=False, holdout=False):
    bc = BeliefCore(n_units=2048, k_bonds=32)
    bc._use_labels = False
    eye = Familiarity()
    a, b = 2*pair, 2*pair + 1
    raw = np.stack(sounds)
    sounds = [bc.project(x) for x in raw]
    names = [bc.project(x) for x in names]

    def live(view, sound, spoken=False):
        t = bc.lived_to
        end = t + 9 * GRAIN_S
        if view is not None:
            bc.input(THING, bc.project(eye.code(photos[view])), t, end)
        bc.input(WORD, sounds[sound], t, end, stream="mic")
        if spoken:
            bc.input(WORD, names[view % 2], t, end, stream="voice")
        bc.live_to(end)

    novel = [i for i in range(len(sounds)) if i not in (a, b)]
    # При исключении пары меняется разнообразие, суммарное время остаётся тем же.
    training = novel if holdout else [a, b]
    for _ in range(12 // len(training)):
        for i in training:
            live(i, i ^ swap, True)
    assert not bc._labels
    # Чтение без шага обучения. Новые фотографии проходят через codes без обновления среднего.
    cues = bc.project_rows(eye.codes(photos))
    z = cues.mul(1j).exp()

    def margin(cue, index):
        y = bc._bond_read(bc._MA_tot, bc._z(cue))
        return float(((z[index] - z[index ^ 1]) @ y.conj()).real / bc.n)

    if holdout:
        return {"multi_word": [margin(names[i % 2], i) for i in (a, b)],
                "multi_sound": [margin(sounds[i], i) for i in (a, b)]}
    known = [margin(sounds[i ^ swap], i) for i in (a, b)]
    if swap:
        return {"swap": known}
    # Те же сравнения до записи в кристалл. Коды уха уже нормированы.
    def acoustic(x, i):
        j = a + i % 2
        return float(np.vdot(x[i], x[j] - x[j ^ 1]).real)

    phases = np.exp(1j * np.stack(sounds)) / np.sqrt(bc.n)
    scores = {"ear": [acoustic(raw, i) for i in novel],
              "phase": [acoustic(phases, i) for i in novel],
              "sound": known, "word": [margin(names[i % 2], i) for i in (a, b)],
              "new_sound": [margin(sounds[i], a + i % 2) for i in novel],
              "new_photo": [margin(names[i % 2], i) for i in novel],
              "both_new": [margin(sounds[i], i) for i in novel]}

    def gaze(view):
        live(view, a)
        weights = bc.tuned(THING, bc.project_rows(eye.codes(photos[[a, b]])))
        return weights[0] - weights[1]

    match = gaze(a)
    scores["mismatch"] = [gaze(b) - abs(match)]
    scores["once"] = [gaze(None)]
    for _ in range(10):
        live(b, a)
    scores["reversal"] = [-gaze(None)]
    return scores


def intervention(folder, sounds=None, delays=(3, 5, 9)):
    """Как меняется отклик при смене команды взгляда или громкости?"""
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree
    from memory.crystal import cut, causal_layers, proper_ticks, encounters

    p, s = cut(2048)
    p -= p.mean(axis=0)
    s -= s.mean(axis=0)

    def pairs(space):
        neighbors = cKDTree(space).query(space, k=33)[1][:, 1:]
        return causal_layers(p, neighbors)[:2]

    # Замыкание только для малого стенда. Считаем каждую достижимую пару один раз.
    i, j = pairs(p)
    step = csr_matrix((np.ones(len(i), bool), (i, j)), shape=(len(p), len(p)))
    paths = front = step
    while front.nnz:
        front = front @ step
        paths = paths + front
    cones = {"direct": (j, proper_ticks(p, i, j))}
    for name, (a, b) in (("shadow", pairs(s)), ("paths", paths.nonzero())):
        ix = np.random.default_rng(77).choice(len(a), len(i), replace=False)
        cones[name] = b[ix], proper_ticks(p, a[ix], b[ix])
    # Контроль без геометрии. Все каналы на всех целых задержках до самой длинной пробы.
    cones["flat"] = np.tile(np.arange(64), max(delays)), np.repeat(np.arange(1, max(delays)+1), 64)

    def compare(command, response, lag, channels, ticks):
        # Две независимые команды. Для контроля переигрываем первый ответ при второй команде.
        u, v = np.sign(np.diff(command[:, lag:, None], axis=1))
        a, b = np.sign(np.diff(response[:, lag:], axis=1))

        def read(x, y):
            z = encounters(x, y, np.zeros_like(channels), channels % y.shape[1], ticks)
            return z / max(np.linalg.norm(z), 1e-15)
        return read(u, a) @ (read(v, b) - read(v, a))

    photos = sorted(folder / photo for _, photo in FILES)
    sounds = sorted(sounds) if sounds is not None else sorted(folder / (stem + ".wav") for stem, _ in FILES)
    scores = {}
    for sensor, files in (("view", photos), ("audio", sounds)):
        for seed, file in enumerate(files, 376):
            cmd = np.random.default_rng(seed).uniform(-1, 1, (2, 240))
            if sensor == "view":
                pic = cv2.resize(cv2.imread(str(file), 0), (80, 80))
                crops = [cv2.resize(pic[8:72, x:x+64], (8, 8), interpolation=cv2.INTER_AREA)
                         for x in np.rint(8 + 6*cmd.ravel()).astype(int)]
                views = np.array(crops, float).reshape(2, 240, 64)
            else:
                samples = wavfile.read(file)[1].astype(float)
                rms = np.array([np.sqrt(np.mean(w*w)) for w in np.array_split(samples, 240)])
            for lag in delays:
                y = (np.roll(views, lag, axis=1) if sensor == "view" else
                     ((1 + .5*np.roll(cmd, lag, axis=1)) * rms)[:, :, None])
                for name, cone in cones.items():
                    scores.setdefault(f"{sensor}_{name}_{lag}", []).append(compare(cmd, y, lag, *cone))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "scratchpad")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    host_threads()
    data = stimuli(args.folder, args.download)
    results = intervention(args.folder)
    for pair in range(len(FILES)//2):
        scores = trial(*data, pair) | trial(*data, pair, swap=True) | trial(*data, pair, holdout=True)
        print(pair + 1, {k: np.round(v, 5).tolist() for k, v in scores.items()}, flush=True)
        for key, values in scores.items():
            results.setdefault(key, []).extend(values)
    for key, values in results.items():
        print(f"{key:12} {np.count_nonzero(np.array(values) > 0)}/{len(values)}")


if __name__ == "__main__":
    main()
