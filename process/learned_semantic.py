"""Learned semantic field — road/verge/red/ped EARNED from the retina (Gabor⊕chroma),
the sim's ground-truth semantic the TEACHER that DIES (docs/vision-channel.md; the same «вес к
S1» pattern as STT for hearing and the LLM for meaning).

Each retinal patch votes its category by the NEAREST learned prototype (resonance), the
teacher only trains the prototypes (a decreasing-rate running mean = an attractor that
settles), and the field reads the LEARNED layer once the prototypes have matured — the
teacher's weight decays. On a real camera (no ground truth) there is no training and the
learned layer carries alone. Prototype-per-category resonance is the SAME organ shape as
core/vision_concepts, applied densely instead of foveally — no new engine.

Probe (2026-07-06, [[project_learned_eye_probe_20260706]]): the retina Gabor⊕chroma carries
the road/verge distinction (nearest-centroid 0.75, learned 0.79); hazards are spatially
sparse so they mature slowly.
"""
from __future__ import annotations

import numpy as np

N_CAT = 4   # 0 other · 1 road · 2 red-wall · 3 ped (the sandbox teacher channel)


class LearnedSemantic:
    def __init__(self, grid: int = 8, target_samples: int = 150):
        self.grid = int(grid)
        self.target = int(target_samples)
        self.proto: dict[int, np.ndarray] = {}     # category → unit feature prototype (the attractor)
        self.count: dict[int, int] = {}            # category → observations (confidence)
        self._retina = None
        self._chroma = None
        self._agree = 0.0                          # running learned-vs-teacher agreement (maturation read)
        self._mu = None                            # running feature mean/std (z-score — different modalities,
        self._var = None                           # different scales; the offline probe needed it, 0.47→0.7)
        self._nz = 0

    # ── retinal features per patch (Gabor Re⊕Im ⊕ opponent chroma), z-scored ──
    def _raw_feats(self, frame) -> np.ndarray:
        # ⊗ ОДИН КАДР — ОДИН ПРОХОД ФРОНТ-ЭНДА. `observe` и `predict` зовутся ДВУМЯ СОСЕДНИМИ
        # СТРОКАМИ с одним и тем же кадром (`video.py`), и каждый гнал по нему заново И банк
        # габоров, И хроматический банк: 47.7 мс тика на два вызова по 23.9. Мерено — буфер кадра
        # повторяется ровно дважды за тик, всегда.
        # ⊙ Ключ — ТОЖДЕСТВО объекта, а не адрес буфера и не хеш содержимого: адрес переиспользуется
        # после сборки мусора, а хеш — эвристика, которая молча вернёт чужой ответ. Ссылка на кадр
        # держится здесь же, поэтому подменить его под тем же `id` нельзя.
        if frame is getattr(self, "_memo_in", None) and getattr(self, "_memo_out", None) is not None:
            return self._memo_out
        if self._retina is None:
            from adapters.phase_visual import default_adapter
            from adapters.phase_chromatic import ChromaticPhaseAdapter
            self._retina = default_adapter()
            self._chroma = ChromaticPhaseAdapter(grid=self.grid)
        # ⊙⊙⊙⊙ ВЕЛИЧИНА ЭТОГО ОРГАНА — СЕТКА grid×grid, то есть 64 голоса, и она не становится
        # вернее от плотности источника: при 1024 патч это 128×72 px вместо 32×18 ради тех же
        # 64 чисел. Мерено (`vision_scaling_probe`): `phase_chromatic._opponent` ×35.8 — самый
        # крутой показатель во всём тике, и всплыл он только когда громкие места замолчали.
        # ⇒ фронт-энду отдаётся ПОЛЕ (`phase_visual.field`) — та самая одна выборка на кадр.
        # ⊙ ТОЖДЕСТВО при этом не теряется, а УКРЕПЛЯЕТСЯ: `field` памятлив по тождеству кадра,
        # значит все потребители получают ОДИН И ТОТ ЖЕ объект поля, и мемо `_prep` попадает.
        # ⚠ Банк габоров уменьшал вход и сам (`_prep_raw` → `zoom`), но БИЛИНЕЙНО, а поле берёт
        # среднее по площади — величина слегка иная, и потому правка идёт под `semantic_teacher`.
        from adapters.phase_visual import field as _field
        fld = _field(frame)
        arr = np.asarray(fld, dtype=float)
        C = self._retina.n_channels
        gab = self._retina.encode_local(fld, grid=self.grid).reshape(C, self.grid, self.grid)
        chr_ = self._chroma.encode_complex(arr).reshape(self.grid, self.grid)
        out = np.concatenate([gab.real.reshape(C, -1), gab.imag.reshape(C, -1),
                              chr_.real.reshape(1, -1), chr_.imag.reshape(1, -1)], axis=0).T  # (grid², 2C+2)
        self._memo_in, self._memo_out = frame, out
        return out

    def _feats(self, frame, update_stats: bool = False) -> np.ndarray:
        raw = self._raw_feats(frame)
        if update_stats:                           # Welford-ish running mean/var over training patches
            m = raw.mean(0)
            self._mu = m if self._mu is None else 0.99 * self._mu + 0.01 * m
            v = raw.var(0)
            self._var = v if self._var is None else 0.99 * self._var + 0.01 * v
            self._nz += 1
        if self._mu is None:
            return raw / (np.linalg.norm(raw, axis=1, keepdims=True) + 1e-9)
        z = (raw - self._mu) / (np.sqrt(self._var) + 1e-6)      # z-score per feature dim
        return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)   # unit → cosine = resonance

    @staticmethod
    def _patch_labels(gt_sem, grid) -> np.ndarray:
        gt = np.asarray(gt_sem)
        h, w = gt.shape
        out = np.zeros((grid, grid), int)
        for i in range(grid):
            for j in range(grid):
                cell = gt[int(i * h / grid):int((i + 1) * h / grid),
                          int(j * w / grid):int((j + 1) * w / grid)]
                out[i, j] = int(np.bincount(cell.ravel(), minlength=N_CAT).argmax())
        return out

    def observe(self, frame, gt_sem) -> None:
        """Train the prototypes from the teacher — a decreasing-rate running mean (settles like an
        attractor). Also updates the running learned-vs-teacher agreement (the maturation metric)."""
        feat = self._feats(frame, update_stats=True)
        lab = self._patch_labels(gt_sem, self.grid).ravel()
        # agreement of the CURRENT prediction with the teacher (before this update) — the death curve
        pred = self._classify(feat)
        if pred is not None:
            a = float((pred == lab).mean())
            self._agree = 0.98 * self._agree + 0.02 * a if self._agree else a
        for k, cat in enumerate(lab):
            f = feat[k]
            if cat not in self.proto:
                self.proto[cat] = f.copy(); self.count[cat] = 1
            else:
                lr = 1.0 / (1.0 + self.count[cat])   # 1/n running mean — converges, no magic rate
                p = (1.0 - lr) * self.proto[cat] + lr * f
                self.proto[cat] = p / (np.linalg.norm(p) + 1e-9)
                self.count[cat] += 1

    def _classify(self, feat) -> "np.ndarray | None":
        if len(self.proto) < 2:
            return None
        cats = sorted(self.proto)
        P = np.stack([self.proto[c] for c in cats])
        return np.array(cats)[(feat @ P.T).argmax(1)]

    def predict(self, frame, out_hw) -> "np.ndarray | None":
        """The LEARNED semantic map (out_hw), from the retina alone — no teacher."""
        lab = self._classify(self._feats(frame))
        if lab is None:
            return None
        lab = lab.reshape(self.grid, self.grid)
        h, w = out_hw
        up = np.repeat(np.repeat(lab, int(np.ceil(h / self.grid)), 0),
                       int(np.ceil(w / self.grid)), 1)
        return up[:h, :w].astype(np.uint8)

    @property
    def maturity(self) -> float:
        """0→1: the least-seen category's samples toward the target (all categories learned enough)
        gated by the running agreement — «the eye can carry the layer itself now»."""
        if len(self.count) < 2:
            return 0.0
        cov = min(1.0, min(self.count.values()) / max(self.target, 1))
        return float(cov * self._agree)

    @property
    def agreement(self) -> float:
        return float(self._agree)
