"""Устройство — один закон на всех, кто держит своё на видеокарте (клетки сетчатки, поле мысли, память вида, земля тела): где
это живёт (`torch_device`, `wide`) и запись шага графом (CUDA graph): шаг читает буферы записи и пишет в её выходы; повтор
записи — одно обращение к устройству на миг."""
from __future__ import annotations

_T = None


def torch_device() -> tuple:
    """(torch, устройство): параллельные органы — все клетки, все узлы разом — живут на видеокарте, если она есть. Раз на процесс."""
    global _T
    if _T is None:
        import torch
        _T = (torch, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return _T


def wide():
    """Устройство широких матмулов — видеокарта, если она есть; иначе None: на хосте (и в среде без torch — у движка мира)."""
    import importlib.util
    if importlib.util.find_spec("torch") is None:
        return None
    dev = torch_device()[1]
    return dev if dev.type == "cuda" else None


def capture(io, body, held=()) -> None:
    """Записать `body(io)` графом устройства → `io.graph`, `io.out`: разогрев на боковом потоке (состояние записи `held` он не
    двигает), запись. Без видеокарты — ничего: зовущий делает то же прямо (`io.graph` остаётся None)."""
    torch, dev = torch_device()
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
