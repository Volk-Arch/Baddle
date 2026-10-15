"""ЗНАКОМОСТЬ — клетка-примитив периринальной коры (Игорь 10-15; механизм 09-19, `eef3a1fd`: от него оставалось лишь зернистое
расширение — путь записи вещи). Вид против прожитого среднего вида ДО него (чем он отличается от всего виденного) расходится
РЕДКИМ СЛУЧАЙНЫМ РАСШИРЕНИЕМ — зернистый слой: 20 000 клеток × 6 входов, ON и OFF порознь, активны ~2 % (k сильнейших — общее
торможение, как у клеток Кеньона: Lin et al. 2014); их веса к выходу гасит АНТИ-ХЕББ — пресинапс × выход, а выход и есть
новизна (Bogacz & Brown 2003; Ardin et al. 2016): невиданное гасит свои клетки сразу, знакомое не пишет ничего. Память — веса
ФИКСИРОВАННОГО размера: видов не хранит и с ними не растёт; ёмкость «видел / не видел» на порядки выше припоминания (Standing
1973; Bogacz & Brown 2003). Знакомость ∈ [0, 1] градуирована, без ворот: средний вес клеток вида против среднего веса слоя —
столько дал бы невиданный (делительная норма — Carandini & Heeger 2012; знакомость невиданного мала по абсолюту, судит
отношение — 09-20). Погашенные веса возвращаются к покою масштабированием среды за часы (Turrigiano 2008; `TAU_SCALE_S`) —
слой не насыщается. Один закон — две коры: периринальная (вид вещи, `memory/things`) и парагиппокампальная (раскладка места,
`memory/places`; Epstein 2008). Чтения: место (новизна — бдительность вербовки клетки), вещь («похожее видел» рядом с
припоминанием присутствием), рот (знакомое / впервые)."""
from __future__ import annotations

import numpy as np

#: зернистый слой: клеток, входов на клетку, активных — ~2 %, как у клеток Кеньона (Caron et al. 2013; Ardin et al. 2016);
#:   400 из 20 000 — мерено на карточках 09-20 (50 → 64 %, 400 → 70 %, 2000 → 62 %)
GRANULE, FAN, ACTIVE = 20000, 6, 400


class Familiarity:
    """Знакомость одного входа: код против прожитого среднего, зернистый слой (анатомия — сид 0, связка её не несёт), веса к
    выходу (1 — покой: невиданное)."""

    __slots__ = ("_gran", "_w", "_mean", "_n", "_at")

    def __init__(self):
        self._gran = None                  # входы зернистых клеток — строится первым видом своей ширины
        self._w = None                     # веса зернистых клеток к выходу
        self._mean = None                  # прожитый средний вид (единичных) — против него код
        self._n = 0
        self._at = None                    # час мира последней учёбы; None — в этой жизни не учился (сон не старит)

    def code(self, view, learn: bool = True):
        """Вид → код: единичный вид против прожитого среднего видов ДО него, сжатого к нулю на шум своей выборки (James &
        Stein 1961: у N единичных шум среднего 1/N — у первого вида среднего нет, код — вид как есть); `learn` — вид входит в
        среднее (чтение кандидата взгляда — нет: чтение коры не меняет). Ширина — первого прожитого вида; прожитый вход другой
        ширины — новая кора, прочтённый — как есть. → код (тензор)."""
        import torch
        from house.device import torch_device
        _t, dev = torch_device()
        v = view.reshape(-1) if hasattr(view, "numel") else torch.as_tensor(np.asarray(view, dtype=np.float64))
        v = v.to(dev).double()
        v = v / torch.linalg.vector_norm(v).clamp_min(1e-12)
        if learn and (self._mean is None or self._mean.numel() != v.numel()):
            self._mean, self._n, self._gran, self._w = torch.zeros_like(v), 0, None, None
        if self._mean is None or self._mean.numel() != v.numel():
            return v
        m2 = float(self._mean.pow(2).sum())
        shrink = max(0.0, 1.0 - (1.0 / self._n) / m2) if self._n and m2 > 0.0 else 0.0
        x = v - shrink * self._mean
        if learn:
            self._n += 1
            self._mean += (v - self._mean) / self._n
        return x

    def live(self, x, t: float) -> float:
        """Код `x` прожит в час мира `t`: веса возвращаются к покою за прожитое с прошлой учёбы (масштабирование); сработавшие
        зернистые клетки — k сильнейших сумм своих входов; выход — их средний вес против среднего слоя; анти-Хебб гасит их веса
        в меру новизны (невиданное — до нуля, Ardin et al. 2016; знакомое не пишет). → знакомость до учёбы ∈ [0, 1]."""
        import torch
        on = torch.cat([x.clamp(min=0.0), (-x).clamp(min=0.0)])
        if self._gran is None:
            self._gran = torch.as_tensor(np.random.default_rng(0).integers(0, on.numel(), size=(GRANULE, FAN)),
                                         device=on.device)
        if self._w is None:
            self._w = torch.ones(GRANULE, dtype=torch.float32, device=on.device)
        w = self._w
        if self._at is not None:
            self.rest(float(t) - self._at)
        self._at = float(t)
        a = torch.topk(on[self._gran].sum(dim=1), ACTIVE, sorted=False).indices
        fam = (1.0 - w[a].mean() / w.mean().clamp_min(1e-12)).clamp(0.0, 1.0)
        w[a] *= fam
        return float(fam)

    def rest(self, span: float) -> None:
        """Погашенные веса возвращаются к покою масштабированием за `span` с (Turrigiano 2008; `TAU_SCALE_S`): за прожитое
        между учёбами (`live`) и за ночь, что навязал мир, когда его часы не шли (`Runtime.sleep`) — сон масштабирования
        не останавливает (Tononi & Cirelli 2014)."""
        from memory.field import TAU_SCALE_S
        if self._w is not None:
            self._w.copy_(1.0 - (1.0 - self._w) * float(np.exp(-max(0.0, float(span)) / TAU_SCALE_S)))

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
        self._n, self._gran, self._at = int(d["n"]), None, None
