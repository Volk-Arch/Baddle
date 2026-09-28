"""Чувства тела из взгляда мига — то, что тело держит дольше взгляда (`Vision`): ВИД ЗА МИГ ногам (`View`). Живёт там, где его
читают (на устройстве), одной записью шага (`adapters.device`); глаз отдаёт только входы (`adapters.eye.Form`), стоячее поле —
свои чтения.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np


class View:
    """ВИД ЗА МИГ — что две стороны взгляда говорят порознь (`Form.apart`), удержанное телом: взгляды складываются и стекают
    долей `e^(−step/moment)` за шаг (`moment` — миг, с; закон земли для положения), и тело читает удержанное, а не кадр (Игорь
    09-25: «брать с сырого кадра неправильно»; ⊗ вид кадра как есть: посул ногам мерцал 0.53 м/с² за тик при 0.43 обычных,
    prereg12). Держится там, где его читали (на устройстве), и там же его читают ноги (`muscle.Assoc`: веса связи живут с
    контекстом) — единичный вектор удержанного вида на устройстве (⊗ до 09-27 — на хост каждый миг, 197 тыс. чисел, и в памяти
    пути ног — по такому на каждый шаг охвата). Шаг вида — одна запись устройства на форму взгляда: десятки мелких действий над
    клетками стоили такту 2 мс вызовов. Вид порознь сторон — о сторонах ТЕЛА, а не взгляда: он берётся на КАРТЕ ГОЛОВЫ, зеркало
    держит ось головы, куда бы ни смотрел глаз."""

    def __init__(self):
        self._rec = None           # запись вида за миг — на форму взгляда: сумма взглядов и их вес там же

    def hold(self, form, step: float, moment: float):
        """Взгляд мига `form` (мелкие клетки, `adapters.eye.Form`) — в удержанный вид за шаг `step`, с; → удержанный вид
        единичным вектором на устройстве (ноги держат его дольше мига — путь охвата)."""
        from adapters.device import capture, replay
        from adapters.eye import Form, _torch
        torch, dev = _torch()
        io = self._rec
        key = (tuple(form.z.shape), form.hue is None)
        if io is None or io.key != key:
            cuda = dev.type == "cuda"
            f = Form(form.z.clone(), form.lum.clone(), None if form.hue is None else form.hue.clone(),
                     None if form.hue_read is None else form.hue_read.clone(), form.seen.clone(), form.ecc, form.alpha,
                     (0.0, 0.0), form.geo)
            gm = form.geo
            n = form.z.shape[0]
            io = self._rec = SimpleNamespace(
                key=key, form=f, hx=(gm.ecc[:n, None] * gm.ca).contiguous(), hy=(gm.ecc[:n, None] * gm.sa).contiguous(),
                edge=gm.edge[:n + 1].contiguous(), sum=None, weight=torch.zeros((), dtype=torch.float64, device=dev),
                args=torch.zeros(3, dtype=torch.float64, device=dev),
                host=torch.zeros(3, dtype=torch.float64, pin_memory=cuda), out=None, graph=None, body=View._view_t)
            io.sum = torch.zeros_like(View._head_form(io).apart())
            capture(io, View._view_t, (io.sum, io.weight))
        f = io.form
        f.z.copy_(form.z)
        f.lum.copy_(form.lum)
        f.seen.copy_(form.seen)
        if f.hue is not None:
            f.hue.copy_(form.hue)
            f.hue_read.copy_(form.hue_read)
        io.host.numpy()[:] = (float(np.exp(-float(step) / float(moment))), float(form.gaze[0]), float(form.gaze[1]))
        io.args.copy_(io.host, non_blocking=True)
        return replay(io).clone()                                     # ноги держат его дольше мига (путь охвата)

    @staticmethod
    def _head_form(io):
        """Мелкие клетки взгляда на КАРТЕ ГОЛОВЫ (`io.args[1:3]` — взгляд, рад): клетка головы берёт клетку взгляда, что
        покрывает её направление (кольцо — по краям колец, спица — ближайшая); вне поля взгляда — не видит. Вид порознь сторон —
        о сторонах ТЕЛА, а не взгляда: зеркало держит ось головы, куда бы ни смотрел глаз."""
        from adapters.eye import TWO_PI, Form, _torch
        torch, _dev = _torch()
        f = io.form
        R, S = f.z.shape[0], f.z.shape[1]
        dx, dy = io.hx - io.args[1], io.hy - io.args[2]
        r = torch.searchsorted(io.edge, torch.hypot(dx, dy).contiguous(), right=True) - 1
        ok = (r >= 0) & (r < R)
        sp = torch.remainder(torch.floor(torch.remainder(torch.atan2(dy, dx), float(TWO_PI)) * (S / float(TWO_PI)) + 0.5).long(),
                             S)
        idx = (torch.clamp(r, 0, R - 1) * S + sp).reshape(-1)

        def take(t):
            return t.reshape(R * S, *t.shape[2:])[idx].reshape(t.shape)
        nan = torch.full_like(f.lum, float("nan"))
        return Form(take(f.z), torch.where(ok, take(f.lum), nan), None if f.hue is None else take(f.hue),
                    None if f.hue_read is None else take(f.hue_read) & ok, take(f.seen) & ok, f.ecc, f.alpha, (0.0, 0.0), f.geo)

    @staticmethod
    def _view_t(io):
        """Шаг вида за миг по буферам записи: вид порознь сторон формы на карте головы вливается в удержанное, удержанное
        стекает долей `io.args[0]` → удержанный вид единичным вектором."""
        from adapters.eye import _torch
        torch, _dev = _torch()
        keep = io.args[0]
        io.sum.mul_(keep.float()).add_(View._head_form(io).apart())
        io.weight.mul_(keep).add_(1.0)
        held = io.sum * (1.0 / io.weight).float()                    # деление на число — умножение на его обратное
        n = torch.linalg.vector_norm(held)
        return torch.where(n > 0.0, held / n, held)
