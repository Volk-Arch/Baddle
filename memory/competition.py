"""CUDA replay for one level of the fixed-duration presence calculation."""
from __future__ import annotations

import os
import threading
from types import SimpleNamespace

from house.device import capture, replay, torch_device


# At most seven graphs share one input buffer (8 MiB of phases at n=16384).
_MAX_ROWS = 64
_local = threading.local()


def compete(solve, z, drive, lam, steps, u, *, feedback):
    """Call the original fixed-step solver, recording only its tensor operations.

    Candidate selection, level grouping and MK feedback stay outside the graph.
    The graph owns no references to the organism or its changing assemblies.
    """
    torch, dev = torch_device()
    rows, n = z.shape
    if (dev.type != "cuda" or not z.is_cuda or not 0 < rows <= _MAX_ROWS
            or os.environ.get("BADDLE_CUDA_GRAPHS", "1") == "0"
            or torch.cuda.is_current_stream_capturing() or torch.is_autocast_enabled()
            or u.dtype != drive.dtype or feedback.dtype != drive.dtype
            or any(t.requires_grad for t in (z, drive, u, feedback))):
        return solve(z, drive, lam, steps, u, feedback=feedback)

    # A change of stream or geometry replaces the whole workspace. Only one
    # stream ever replays graphs into this pool and the results leave by value.
    key = (torch.cuda.current_stream().cuda_stream, z.device, z.dtype, drive.dtype, solve.__func__,
           n, steps, torch.are_deterministic_algorithms_enabled(), torch.is_inference_mode_enabled())
    work = _local.work if hasattr(_local, "work") else None
    if work is None or work.key != key:
        work = _local.work = SimpleNamespace(
            key=key, pool=torch.cuda.graph_pool_handle(), graphs={},
            z=z.new_empty((_MAX_ROWS, n)), signals=drive.new_empty((3, _MAX_ROWS)),
            threshold=drive.new_empty(()),
        )
    # The threshold changes with the incident power on every grain. Passing
    # it to solve as a Python float would freeze its first value in the graph.
    if torch.is_tensor(lam):
        work.threshold.copy_(lam)
    else:
        work.threshold.fill_(lam)
    # Zero modes contribute neither field nor current. Keep the one-row case
    # separate as solve skips its self-interaction entirely. GEMV reduction
    # order may differ from unpadded eager execution at floating precision.
    size = 1 << (rows - 1).bit_length()
    if size > rows:
        work.z[rows:size].zero_()
        work.signals[:, rows:size].zero_()
    basis = work.z[:size]
    current, initial, gain = work.signals[:, :size].unbind()
    basis[:rows].copy_(z)
    current[:rows].copy_(drive)
    initial[:rows].copy_(u)
    gain[:rows].copy_(feedback)
    io = work.graphs.get(size)
    if io is None:
        io = SimpleNamespace(graph=None)
        capture(io, lambda _: solve(basis, current, work.threshold, steps, initial, feedback=gain),
                pool=work.pool)
        work.graphs[size] = io
    potential, active = replay(io)
    return potential[:rows].clone(), active[:rows].clone()
