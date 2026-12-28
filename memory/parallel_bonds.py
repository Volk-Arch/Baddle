"""Parallel reads and writes of one crystal front, without a (m, n, k) temporary.

The kernels fuse only the two sparse contractions. Input amplitudes, projection,
plasticity and the order of successive grains stay in Core. Older PyTorch builds
and hosts without a CUDA compiler use the same contractions in PyTorch.
"""
from __future__ import annotations

from functools import lru_cache
import os

from house.device import torch_device
from memory.timewaves import bond_current


# One warp per target and input. One writer per directed bond, no atomics.
_CUDA = r"""
extern "C" __global__ void incoming(const float2 *M, const long long *nbr, const float2 *u, float2 *out, int n, int k) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    int lane = threadIdx.x % 32;
    float a=0, b=0;
    for (int edge=i*k+lane;edge<(i+1)*k;edge+=32) {
        float2 x=M[edge], y=u[blockIdx.y*n + nbr[edge]];
        a += x.x*y.x - x.y*y.y;
        b += x.y*y.x + x.x*y.y;
    }
    for (int j=16;j>0;j/=2) {
        a += __shfl_down_sync(0xffffffff,a,j);
        b += __shfl_down_sync(0xffffffff,b,j);
    }
    if (lane==0) out[blockIdx.y*n + i] = make_float2(a/k,b/k);
}
extern "C" __global__ void outgoing(const long long *nbr, const float2 *u, const float2 *v, float2 *out, int n, int k, int m) {
    int edge = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge>=n*k) return;
    int i=edge/k, j=nbr[edge];
    float a=0, b=0;
    for(int r=0; r<m; ++r) {
        float2 x=u[r*n+j], y=v[r*n+i];
        a += x.x*y.x+x.y*y.y;
        b += x.x*y.y-x.y*y.x;
    }
    out[edge]=make_float2(a,b);
}
"""


@lru_cache(maxsize=None)
def prepare(device):
    torch, _ = torch_device()
    compile_kernel = getattr(torch.cuda, "_compile_kernel", None)
    if (device.type != "cuda" or compile_kernel is None or torch.version.hip
            or os.environ.get("BADDLE_CUDA_BONDS", "1") == "0"):
        return None
    try:
        with torch.cuda.device(device):
            return tuple(compile_kernel(_CUDA, name) for name in ("incoming", "outgoing"))
    except (ImportError, OSError, RuntimeError):
        # NVRTC or the local toolkit may be missing even with a CUDA wheel.
        return None


def kernels(bonds, neighbors, sources):
    torch, _ = torch_device()
    if (not bonds.is_cuda or bonds.dtype != torch.complex64 or neighbors.dtype != torch.int64
            or sources.dtype != bonds.dtype or neighbors.shape != bonds.shape
            or sources.ndim != 2 or sources.shape[1] != bonds.shape[0] or not 1 <= len(sources) <= 65535
            or max(bonds.numel(), sources.numel()) >= 2**31
            or any(t.device != bonds.device or not t.is_contiguous() or t.is_conj() or t.is_neg()
                   for t in (bonds, neighbors, sources))
            or os.environ.get("BADDLE_CUDA_BONDS", "1") == "0"):
        return None
    return prepare(bonds.device)


def read(bonds, neighbors, sources, ops):
    """Each source reads exactly the same pre-write bonds."""
    torch, _ = torch_device()
    n, k = bonds.shape
    if ops is None:
        return torch.stack([(bonds * u[neighbors]).sum(1) / k for u in sources])
    prior = torch.empty_like(sources)
    ops[0](grid=((n + 7) // 8, len(sources), 1), block=(256, 1, 1),
           args=[bonds, neighbors, sources, prior, n, k])
    return prior


def write(neighbors, sources, targets, ops):
    """Sum conj(source[neighbor]) * target over simultaneous inputs only."""
    n, k = neighbors.shape
    if (ops is None or targets.dtype != sources.dtype or targets.device != sources.device
            or targets.shape != sources.shape or targets.is_conj() or targets.is_neg()):
        return sum(bond_current(u, v, neighbors) for u, v in zip(sources, targets, strict=True))
    delta = sources.new_empty((n, k))
    ops[1](grid=((n*k + 255) // 256, 1, 1), block=(256, 1, 1),
           args=[neighbors, sources, targets.contiguous(), delta, n, k, len(sources)])
    return delta


def hop(lat, waves):
    """Normalized local projection. Keep the absolute floor in gather units."""
    torch, _ = torch_device()
    if waves.is_cuda:
        weights = lat.w_hop.to(waves.dtype)
        ops = kernels(weights, lat.nbr, waves)
        if ops is not None:
            gathered = read(weights, lat.nbr, waves, ops) * lat.k
            return gathered / gathered.abs().clamp_min(1e-6)
    return torch.cat([lat.hop(ch) for ch in waves.split(16)])
