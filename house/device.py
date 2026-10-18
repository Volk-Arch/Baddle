"""Устройство — один закон всем органам на видеокарте — и запись шага CUDA-графом: шаг читает буферы записи и пишет в её
выходы; повтор — одно обращение к устройству на миг; линейная алгебра хоста — на одном потоке BLAS."""
from __future__ import annotations

_T = None


def host_threads() -> None:
    """BLAS хоста — один поток. `eigh` 364×364 на 12 потоках — 56.7 мс стенки и 306 мс CPU против 10.7 мс на одном, и потоки
    спорят с движком мира за ядра. Предел ложится лишь на уже загруженные библиотеки: у numpy своя `libscipy_openblas64_`, у
    scipy своя `libscipy_openblas` (её грузит `scipy.signal` улитки) — предел, поставленный до импорта scipy, оставлял её на
    12 потоках; поэтому он ставится заново на каждом рождении дома, не раз. Импорт внутри: у среды движка мира
    (`.venv-carla10`) `threadpoolctl` нет, и хост `house.device` не зовёт."""
    from threadpoolctl import threadpool_limits
    threadpool_limits(1, "blas")


def torch_device() -> tuple:
    """(torch, устройство) — раз на процесс."""
    global _T
    if _T is None:
        import torch
        _T = (torch, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    return _T


def capture(io, body, held=()) -> None:
    """`body(io)` графом → `io.graph`, `io.out`; разогрев на боковом потоке не двигает `held`. Без видеокарты — ничего
    (`io.graph` остаётся None, `replay` делает шаг прямо). После записи рабочие места cuBLAS — заново (`released`)."""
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
    released()


def released() -> None:
    """Рабочие места cuBLAS после записи — заново: место, что запись взяла в своём пуле, оставалось в карте рабочих мест
    torch и после смерти дома держало пул записи (acts_judge dot: +128 МБ на жизнь, на седьмой жизни — повтор в
    освобождённую память, CUDA illegal memory access); запись держит своё место в своём пуле сама."""
    torch, _dev = torch_device()
    torch._C._cuda_clearCublasWorkspaces()


def replay(io):
    """Повтор графа (или шаг прямо) → выходы."""
    if io.graph is not None:
        io.graph.replay()
    else:
        io.out = io.body(io)
    return io.out
