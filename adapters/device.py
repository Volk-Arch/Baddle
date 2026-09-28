"""Устройство: запись шага графом (CUDA graph) — один закон на всех, кто держит своё на видеокарте (сбор клеток, поле, земля
тела, вид ногам). Шаг читает буферы записи и пишет в её выходы; повтор записи — одно обращение к устройству на миг."""
from __future__ import annotations


def capture(io, body, held=()) -> None:
    """Записать `body(io)` графом устройства → `io.graph`, `io.out`: разогрев на боковом потоке (состояние записи `held` он не
    двигает), запись. Без видеокарты — ничего: зовущий делает то же прямо (`io.graph` остаётся None)."""
    from adapters.eye import _torch
    torch, dev = _torch()
    if dev.type != "cuda":
        return
    kept = [t.clone() for t in held]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        body(io)                                                  # разогрев вне записи
    torch.cuda.current_stream().wait_stream(side)
    for t, k in zip(held, kept):
        t.copy_(k)
    io.graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(io.graph, capture_error_mode="thread_local"):
        io.out = body(io)


def replay(io):
    """Шаг записи: повтор графа, а без видеокарты — тот же шаг прямо. → выходы шага."""
    if io.graph is not None:
        io.graph.replay()
    else:
        io.out = io.body(io)
    return io.out
