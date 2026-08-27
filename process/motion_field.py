"""Локальное поле движения: свёртка вместо перебора масштабов.

Габор комплексен, поэтому «задержать ⊕ сравнить» есть ОДНО умножение `z(t)·conj(z(t−1))`, а сдвиг
читается фазой непрерывно. Апертурная задача решается взвешенным МНК по ориентациям.
⚠ Фаза заворачивается за ±π ⇒ измеримо не больше `1/(2f)` пикселей за кадр: быстрое движение берут
каналом НИЖЕ, а не правкой порога. Подробности — `docs/vision-pipeline.ru.md`.
"""
import numpy as np


class MotionField:
    """Комплексный банк на ЛЕСТНИЦЕ несущих ⊕ задержанный отклик. `feed` → (vx, vy, conf)."""

    def __init__(self, n_orient: int = 8, freq: float = 0.12, cycles: float = 2.0,
                 scale: int = 1, octaves: int = 3):
        """`scale` — во сколько раз уменьшается вход у САМОЙ ТОНКОЙ октавы; `octaves` — сколько их."""
        from adapters.phase_visual import _gabor
        self.n_orient = int(n_orient)
        self.freq = float(freq)
        self.cycles = float(cycles)          # циклов под огибающей — ими же задана полоса канала
        self.scale = max(1, int(scale))
        # лестница вниз: каждая следующая октава берёт вдвое более грубый вход ⇒ вдвое больший предел
        self.scales = tuple(self.scale * (2 ** i) for i in range(max(1, int(octaves))))
        # ⊙ ДОБРОТНОСТЬ ТА ЖЕ, ЧТО У ЗРИТЕЛЬНОГО БАНКА: ~2 цикла под огибающей (полоса простой
        sigma = float(cycles) / (2.0 * self.freq) / 2.0
        size = int(2 * round(3.0 * sigma) + 1)
        self._th = np.array([np.pi * i / self.n_orient for i in range(self.n_orient)])
        ker = np.stack([_gabor(t, self.freq, sigma=sigma, size=size) for t in self._th])
        self._kr = np.ascontiguousarray(ker.real, dtype=np.float32)
        self._ki = np.ascontiguousarray(ker.imag, dtype=np.float32)
        self._prev = [None] * len(self.scales)   # задержанная копия НА ОКТАВУ — всё состояние органа

    @property
    def limit(self) -> float:
        """Предел заворачивания в пикселях ВХОДА за кадр — у самой грубой октавы. Величина
        ОБЪЯВЛЕНА, потому что потребитель обязан знать, где орган перестаёт видеть."""
        return 1.0 / (2.0 * self.freq) * max(self.scales)

    def _dev(self):
        """Устройство ⊕ ядра ⊕ синусы ориентаций — ОДИН раз, а не на каждый кадр."""
        t = self.__dict__.get("_dev_cache")
        if t is None:
            import torch
            from utils.device import resolve_device as _resolve_device
            dev = _resolve_device()
            th = torch.as_tensor(self._th, dtype=torch.float32, device=dev)[:, None, None]
            t = self._dev_cache = (
                dev,
                torch.as_tensor(self._kr, device=dev)[:, None],
                torch.as_tensor(self._ki, device=dev)[:, None],
                torch.cos(th), torch.sin(th))
        return t

    def _respond(self, g, sc: int):
        """Комплексный отклик банка на кадр при огрублении входа ×`sc` — один батчевый conv2d."""
        import torch.nn.functional as F
        import torch
        dev, kr, ki, _, _ = self._dev()
        t = torch.as_tensor(np.asarray(g, dtype=np.float32), device=dev)[None, None]
        if sc > 1:                                       # ступенька вниз = «канал ниже», см. __init__
            t = F.avg_pool2d(t, sc)
        pad = self._kr.shape[-1] // 2
        if min(t.shape[-2:]) <= pad:
            return None
        t = F.pad(t, (pad, pad, pad, pad), mode="reflect")
        return F.conv2d(t, kr)[0], F.conv2d(t, ki)[0]

    @staticmethod
    def _up(a, shape):
        """Скорость с грубой сетки на вдвое более тонкую — повтором. Прикидке этого довольно: она
        должна лишь указать, ВОКРУГ КАКОГО периода разворачивать, а не уточнить величину."""
        import torch.nn.functional as F
        b = a.repeat_interleave(2, dim=0).repeat_interleave(2, dim=1)
        h, w = shape
        if b.shape[0] < h or b.shape[1] < w:
            b = F.pad(b[None, None], (0, max(0, w - b.shape[1]), 0, max(0, h - b.shape[0])),
                      mode="replicate")[0, 0]
        return b[:h, :w]

    def feed(self, grey, dt_frames: float = 1.0):
        """Кадр → (vx, vy, conf) в ПИКСЕЛЯХ ЗА КАДР на сетке входа. None, пока нет задержанной
        копии."""
        import torch
        cur = [self._respond(grey, sc) for sc in self.scales]
        if self._prev[0] is None:
            self._prev = cur
            return None
        prev, self._prev = self._prev, cur
        out = None
        for i in range(len(self.scales) - 1, -1, -1):    # грубая → тонкая
            if cur[i] is None or prev[i] is None:
                continue                                 # октава промолчала — см. `_respond`
            sc = self.scales[i]
            re, im = cur[i]
            pr, pi = prev[i]
            prior = None
            if out is not None:
                # прикидка приходит в пикселях ВХОДА ⇒ на этой сетке она в `sc` раз мельче
                prior = (self._up(out[0], re.shape[1:]) / sc, self._up(out[1], re.shape[1:]) / sc)
            vx, vy, sdet, sig2 = self._solve(re, im, pr, pi, dt_frames, prior)
            per = 1.0 / (self.freq * max(dt_frames, 1e-6))
            if prior is None:
                rej = sig2 / (0.5 * per) ** 2
            else:
                dv = torch.hypot(vx - prior[0], vy - prior[1])
                rej = self._up(rej, vx.shape) + (dv / (0.5 * per)) ** 2
            out = (vx * sc, vy * sc, sdet / (1.0 + rej))
        return tuple(t.detach().cpu().numpy() for t in out)

    def _solve(self, re, im, pr, pi, dt_frames, prior):
        """Одна октава: фазовое приращение → скорость на ЕЁ сетке (px за кадр)."""
        import torch
        # d = z(t) · conj(z(t−1)) — ОДНО умножение, и это вся операция
        dr = re * pr + im * pi
        di = im * pr - re * pi
        ph = torch.atan2(di, dr)                         # ∈ (−π, π] — сдвиг вдоль несущей
        w = torch.sqrt((re * re + im * im) * (pr * pr + pi * pi))    # вес = сила отклика, не порог
        gx = torch.atan2(im[:, :, 1:] * re[:, :, :-1] - re[:, :, 1:] * im[:, :, :-1],
                         re[:, :, 1:] * re[:, :, :-1] + im[:, :, 1:] * im[:, :, :-1])
        gy = torch.atan2(im[:, 1:, :] * re[:, :-1, :] - re[:, 1:, :] * im[:, :-1, :],
                         re[:, 1:, :] * re[:, :-1, :] + im[:, 1:, :] * im[:, :-1, :])
        wx, wy = w[:, :, 1:], w[:, 1:, :]
        gxm = (gx * wx).sum((1, 2)) / (wx.sum((1, 2)) + 1e-9)
        gym = (gy * wy).sum((1, 2)) / (wy.sum((1, 2)) + 1e-9)
        _, _, _, c, s = self._dev()                      # cos/sin ориентаций — посчитаны единожды
        f_eff = torch.abs(gxm * c[:, 0, 0] + gym * s[:, 0, 0]) / (2.0 * np.pi)   # цикл/px
        _hb = 1.0 / max(self.cycles, 1e-6)
        f_eff = torch.clamp(f_eff, self.freq * (1.0 - _hb), self.freq * (1.0 + _hb))
        n = ph / (2.0 * np.pi * f_eff[:, None, None] * max(dt_frames, 1e-6))
        if prior is not None:
            period = 1.0 / (f_eff[:, None, None] * max(dt_frames, 1e-6))
            n = n + period * torch.round((prior[0][None] * c + prior[1][None] * s - n) / period)
        # взвешенный МНК по ориентациям: 2×2 система на клетку, векторно
        a11 = (w * c * c).sum(0); a12 = (w * c * s).sum(0); a22 = (w * s * s).sum(0)
        b1 = (w * n * c).sum(0); b2 = (w * n * s).sum(0)
        det = a11 * a22 - a12 * a12
        # ⊙ Вырождение здесь ФИЗИЧНО, а не численно: одна ориентация в клетке = апертурная задача,
        good = det > 1e-12 * (a11 + a22 + 1e-9) ** 2
        det_s = torch.where(good, det, torch.ones_like(det))
        zero = torch.zeros_like(det)
        vx = torch.where(good, (a22 * b1 - a12 * b2) / det_s, zero)
        vy = torch.where(good, (a11 * b2 - a12 * b1) / det_s, zero)
        pred = vx[None] * c + vy[None] * s
        sig2 = (w * (n - pred) ** 2).sum(0) / (w.sum(0) + 1e-12)     # дисперсия невязки, px²
        sdet = torch.sqrt(torch.clamp(det, min=0.0))
        return vx, vy, torch.where(good, sdet, zero), sig2
        return vx, vy, conf

    # ── СЧИТЫВАНИЯ: линейные, с одного поля ──────────────────────────────────
    @staticmethod
    def translation(vx, vy, conf):
        """Своё смещение — взвешенное среднее поля (px/кадр)."""
        s = conf.sum() + 1e-9
        return float((vx * conf).sum() / s), float((vy * conf).sum() / s)

    @staticmethod
    def expansion(vx, vy, conf, foe=None):
        """РАСШИРЕНИЕ вокруг фокуса — та же величина, что мерили и зум, и надвигание, ПОРОЗНЬ."""
        h, w = vx.shape
        cy, cx = ((h - 1) / 2.0, (w - 1) / 2.0) if foe is None else foe
        yy, xx = np.mgrid[0:h, 0:w]
        rx, ry = xx - cx, yy - cy
        num = (conf * (vx * rx + vy * ry)).sum()
        den = (conf * (rx * rx + ry * ry)).sum() + 1e-9
        return float(num / den)

    # ⊗ `row_flow` СНЕСЕНА 08-25 — единственное упоминание было в комментарии выше.

