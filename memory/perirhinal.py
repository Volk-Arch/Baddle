"""ЗНАКОМОСТЬ — клетка-примитив периринальной коры (Игорь 10-15; механизм 09-19, `eef3a1fd`: от него оставалось лишь зернистое
расширение — путь записи вещи). Вид против прожитого среднего вида ДО него (чем он отличается от всего виденного) расходится
РЕДКИМ СЛУЧАЙНЫМ РАСШИРЕНИЕМ — зернистый слой: 20 000 клеток × 6 входов, ON и OFF порознь, активны ~2 % (k сильнейших — общее
торможение, как у клеток Кеньона: Lin et al. 2014); их веса к выходу гасит АНТИ-ХЕББ — пресинапс × выход, а выход и есть
новизна (Bogacz & Brown 2003; Ardin et al. 2016): невиданное гасит свои клетки сразу, знакомое не пишет ничего. Память — веса
ФИКСИРОВАННОГО размера: видов не хранит и с ними не растёт; ёмкость «видел / не видел» на порядки выше припоминания (Standing
1973; Bogacz & Brown 2003). Знакомость ∈ [0, 1] градуирована, без ворот: средний вес клеток вида против среднего веса слоя —
столько дал бы невиданный (делительная норма — Carandini & Heeger 2012; знакомость невиданного мала по абсолюту, судит
отношение — 09-20); забывает интерференцией новых видов в своих весах фиксированного размера (Bogacz & Brown 2003), не часами
масштабирования: повторное подавление периринальной коры держится сутками (Xiang & Brown 1998). Один закон — две коры: периринальная (вид вещи, `memory/things`) и парагиппокампальная (раскладка места,
`memory/places`; Epstein 2008). Знакомость читает один рот — знакомо ли место (`where_am_i`); вещь
берёт у коры лишь код — её узнаёт среда."""
from __future__ import annotations

import numpy as np

from house.laws import stein

#: зернистый слой: клеток, входов на клетку, активных — ~2 %, как у клеток Кеньона (Caron et al. 2013; Ardin et al. 2016);
#:   400 из 20 000 — мерено на карточках 09-20 (50 → 64 %, 400 → 70 %, 2000 → 62 %)
GRANULE, FAN, ACTIVE = 20000, 6, 400


class Familiarity:
    """Знакомость одного входа: код против прожитого среднего, зернистый слой (анатомия — сид 0, связка её не несёт), веса к
    выходу (1 — покой: невиданное)."""

    __slots__ = ("_gran", "_w", "_mean", "_n", "_before", "_elapsed", "_base")

    def __init__(self):
        self._gran = None                  # входы зернистых клеток — строится первым видом своей ширины
        self._w = None                     # веса зернистых клеток к выходу
        self._mean = None                  # прожитый средний вид (единичных) — против него код
        self._n = 0
        self._before = None

    def code(self, view, *, continuing=False, dt=1.0):
        """Код относительно фона до фиксации. Кадры одной фиксации усредняются по длительности."""
        import torch
        from house.device import torch_device
        _t, dev = torch_device()
        v = torch.as_tensor(np.asarray(view, dtype=np.float64), device=dev).reshape(-1)
        v = v / torch.linalg.vector_norm(v).clamp_min(1e-12)
        if self._mean is None or self._mean.numel() != v.numel():
            self._mean, self._n, self._gran, self._w = torch.zeros_like(v), 0, None, None
            self._before = None
        # Одна фиксация даёт одно наблюдение фона. За весь её ход
        # вычитаем только фон, уже известный в начале взгляда.
        if dt <= 0:
            return v - self._background()
        if not continuing or self._before is None:
            self._before = self._background()
            self._n += 1
            self._elapsed = 0.0
            self._base = self._mean.clone()
        self._elapsed += dt
        target = self._base + (v - self._base) / self._n
        self._mean += (target - self._mean) * (dt / self._elapsed)
        return v - self._before

    def codes(self, views):
        """Виды строками → коды без учёбы (чтение кандидатов взгляда коры не меняет), одним проходом — тот же закон, что
        `code`; прожитого той же ширины нет — вид как есть. → (k, D)."""
        import torch
        from house.device import torch_device
        _t, dev = torch_device()
        V = torch.as_tensor(np.asarray(views, dtype=np.float64), device=dev).reshape(len(views), -1)
        V = V / torch.linalg.vector_norm(V, dim=1, keepdim=True).clamp_min(1e-12)
        return V if self._mean is None or self._mean.numel() != V.shape[1] else V - self._background()

    def _background(self):
        """Шум среднего ограничен выборочной дисперсией / N.
        У каждого среднего за фиксацию квадрат нормы не больше единицы."""
        m2 = float(self._mean.pow(2).sum())
        if self._n < 2 or m2 == 0:
            return self._mean * 0
        noise = max(0.0, 1 - m2) / (self._n - 1)
        # Полное вычитание постоянного вида уничтожило бы направление.
        # Оставляем различимый остаток в точности входа проектора.
        share = min(stein(noise, m2), 1.0 - np.finfo(np.float32).eps)
        return float(share) * self._mean

    def live(self, x) -> float:
        """Код `x` прожит: сработавшие зернистые клетки — k сильнейших сумм своих входов; выход — их средний вес против среднего слоя; анти-Хебб гасит их веса
        в меру новизны (невиданное — до нуля, Ardin et al. 2016; знакомое не пишет). → знакомость до учёбы ∈ [0, 1]."""
        import torch
        on = torch.cat([x.clamp(min=0.0), (-x).clamp(min=0.0)])
        if self._gran is None:
            self._gran = torch.as_tensor(np.random.default_rng(0).integers(0, on.numel(), size=(GRANULE, FAN)),
                                         device=on.device)
        if self._w is None:
            self._w = torch.ones(GRANULE, dtype=torch.float32, device=on.device)
        w = self._w
        a = torch.topk(on[self._gran].sum(dim=1), ACTIVE, sorted=False).indices
        fam = (1.0 - w[a].mean() / w.mean().clamp_min(1e-12)).clamp(0.0, 1.0)
        w[a] *= fam
        return float(fam)

    def to_dict(self) -> dict:
        """Прожитое для связки: веса к выходу и средний вид (код вида и суммы вещей стоят на нём: без него после загрузки тот
        же вид был бы другим кодом)."""
        return {"w": None if self._w is None else np.round(self._w.cpu().numpy().astype(float), 4).tolist(),
                "mean": None if self._mean is None else self._mean.cpu().numpy().astype(float).tolist(), "n": int(self._n)}

    def restore(self, d: dict) -> None:
        """Прожитое из связки; анатомия строится первым видом, часы учёбы — заново."""
        import torch
        from house.device import torch_device
        _t, dev = torch_device()
        self._w = None if d["w"] is None else torch.as_tensor(np.asarray(d["w"], dtype=np.float32), device=dev)
        self._mean = None if d["mean"] is None else torch.as_tensor(np.asarray(d["mean"], dtype=np.float64), device=dev)
        self._n, self._gran = int(d["n"]), None
        self._before = None
