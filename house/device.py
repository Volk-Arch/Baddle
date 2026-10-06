"""Устройство — один закон всем органам на видеокарте — и запись шага CUDA-графом: шаг читает буферы записи и пишет в её
выходы; повтор — одно обращение к устройству на миг."""
from __future__ import annotations

_T = None


def torch_device() -> tuple:
    """(torch, устройство) — раз на процесс."""
    global _T
    if _T is None:
        import torch
        _T = (torch, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return _T


def wide():
    """Видеокарта для широких матмулов, иначе None (хост, или среда без torch — у движка мира)."""
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        return None
    dev = torch_device()[1]
    return dev if dev.type == "cuda" else None


def capture(io, body, held=()) -> None:
    """`body(io)` графом → `io.graph`, `io.out`; разогрев на боковом потоке не двигает `held`. Без видеокарты — ничего
    (`io.graph` остаётся None, `replay` делает шаг прямо)."""
    torch, dev = torch_device()
    if dev.type != "cuda":
        return
    kept = [t.clone() for t in held]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        body(io)
    torch.cuda.current_stream().wait_stream(side)
    for t, k in zip(held, kept):
        t.copy_(k)
    io.graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(io.graph, capture_error_mode="thread_local"):
        io.out = body(io)


def replay(io):
    """Повтор графа (или шаг прямо) → выходы."""
    if io.graph is not None:
        io.graph.replay()
    else:
        io.out = io.body(io)
    return io.out
