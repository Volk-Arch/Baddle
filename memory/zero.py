"""Baddle-Zero: minimal emergent 10D crystal core (~115 lines, Commit_Labs primitives).

One complex plastic edge tensor W (5-step Benna-Fusi ladder) and one field H:
  1. Forward geometry:   y = W_tot * u(z)
  2. Live mismatch:      mismatch = diffract(z, y)   (Zeigarnik: 0 at equilibrium & on noise)
  3. Adjoint motor pull: pull = Re<P - N, W^H mismatch>
  4. Plasticity at any dt (no 30ms grain): dW0 <- (z - y0) u* + (dz - W_tot m) m*
  5. Sleep:              W <- Phi(slept) W
"""
from __future__ import annotations

import hashlib
import numpy as np
import torch

from house.device import torch_device
from memory.crystal import K_BONDS, N_UNITS, lattice
from memory.timewaves import bond_current

LADDER = 5
TAU_S = 1.5
TAU_PTP_S = 60.0
TWO_SIGMA = 2.0


class ZeroCore:
    """Single plastic 10D quasicrystal: inputs -> order & plasticity -> outputs."""

    def __init__(self, n: int = N_UNITS, k: int = K_BONDS, seed: int = 42):
        _, dev = torch_device()
        self.n, self.k, self.seed, self.dev = int(n), int(k), int(seed), dev
        self.lat = lattice(self.n, self.k, 0.03)
        self.W = torch.zeros((LADDER, self.n, self.k), dtype=torch.complex64, device=dev)
        self.W_tot = torch.zeros((self.n, self.k), dtype=torch.complex64, device=dev)
        self.H = torch.zeros(self.n, dtype=torch.complex64, device=dev)
        self.mismatch = torch.zeros(self.n, dtype=torch.complex64, device=dev)
        self.motor_wave = torch.zeros(self.n, dtype=torch.complex64, device=dev)
        self.fatigue = torch.zeros(self.n, dtype=torch.complex64, device=dev)
        self.prev_z = self.prev_u = None
        self.lived_to: float = 0.0
        self._explore_phase: float = 0.0
        self.steps: int = 0
        self._cap = torch.as_tensor(2.0 ** np.arange(LADDER), dtype=torch.float32, device=dev)
        self._ports: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._proj: dict[tuple, torch.Tensor] = {}

    @property
    def x_min(self) -> float:
        return float(1.0 / np.sqrt(self.n))

    def mass(self) -> float:
        """Synaptic mass of fast layer for sleep pressure."""
        return float(self.W[0].abs().mean().item())

    def project(self, raw: np.ndarray, *, tag: str = "eye") -> torch.Tensor:
        arr = np.asarray(raw).reshape(-1)
        arr = arr.astype(np.complex64 if np.iscomplexobj(arr) else np.float32)
        amp = float(np.linalg.norm(arr))
        if amp <= 1e-12:
            return self.H.new_zeros(self.n)
        key = (tag, arr.size)
        if key not in self._proj:
            h = int.from_bytes(hashlib.blake2b(f"{self.seed}:{tag}:{arr.size}".encode(), digest_size=8).digest(), "little")
            rng = np.random.default_rng(h)
            R = (rng.standard_normal((self.n, arr.size)) + 1j * rng.standard_normal((self.n, arr.size))).astype(np.complex64)
            # Сохраняем точную линейность проекции: project(A + B) == project(A) + project(B)
            self._proj[key] = torch.as_tensor(R / np.sqrt(2.0), dtype=torch.complex64, device=self.dev)
        return self._proj[key] @ torch.as_tensor(arr, dtype=torch.complex64, device=self.dev)

    def motor_poles(self, channels: list[str]) -> torch.Tensor:
        poles = []
        for ch in channels:
            if ch not in self._ports:
                pair = []
                for sgn in ("+", "-"):
                    h = int.from_bytes(hashlib.blake2b(f"{self.seed}:m:{ch}{sgn}".encode(), digest_size=8).digest(), "little")
                    g = torch.Generator(device=self.dev).manual_seed(h & 0x7FFFFFFFFFFFFFFF)
                    pair.append(torch.exp(1j * 2.0 * np.pi * torch.rand(self.n, generator=g, device=self.dev)).to(torch.complex64))
                self._ports[ch] = (pair[0], pair[1])
            p, m = self._ports[ch]
            poles.append((p - m) / np.sqrt(2.0))
        return torch.stack(poles)


    def motor_copy_wave(self, channels: list[str], values) -> torch.Tensor | None:
        arr = np.asarray(values, dtype=np.float32).reshape(-1)
        if not np.any(arr):
            return None
        poles = self.motor_poles(channels)
        return torch.as_tensor(arr, dtype=poles.dtype, device=self.dev) @ poles

    def forward_read(self, bonds: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return (bonds * u[self.lat.nbr]).mean(1)

    def adjoint_read(self, bonds: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        out = v.new_zeros(self.n)
        out.index_add_(0, self.lat.nbr.reshape(-1), (bonds.conj() * v[:, None]).reshape(-1))
        return out / self.k

    def diffract(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        p = z.norm().square().clamp_min(1e-30)
        a = (z.conj() @ y) / p
        coh = (a.real - TWO_SIGMA / np.sqrt(2.0 * self.n)).clamp_min(0.0)
        share = coh.square() * p / y.norm().square().clamp_min(1e-30)
        return share * (y - z * a)

    def step(self, z_in: torch.Tensor, dt: float, *, motor_copy: torch.Tensor | None = None,
             learn: bool = True, explore: bool = False) -> dict[str, torch.Tensor]:
        dt = max(0.0, float(dt))
        u = self.lat.hop(z_in) * (z_in.norm() / np.sqrt(self.n))
        reply = self.forward_read(self.W_tot, u)
        mismatch = self.diffract(z_in, reply)
        pred_delta = self.forward_read(self.W_tot, motor_copy) if motor_copy is not None else z_in * 0

        if learn and dt > 0.0:
            ds = dt / TAU_S
            fast_y = self.forward_read(self.W[0], u)
            u_pow = u.abs().square()[self.lat.nbr].mean(1)
            dW = bond_current(u, (z_in - fast_y) / (1.0 + ds * u_pow), self.lat.nbr) * ds
            if self.prev_z is not None:
                dz = z_in - self.prev_z
                if motor_copy is not None and float(motor_copy.norm()) > 1e-9:
                    m_pow = motor_copy.abs().square()[self.lat.nbr].mean(1)
                    dW = dW + bond_current(motor_copy, (dz - pred_delta) / (1.0 + ds * m_pow), self.lat.nbr) * ds
                else:
                    p_pow = self.prev_u.abs().square()[self.lat.nbr].mean(1)
                    dW = dW + bond_current(self.prev_u, dz / (1.0 + ds * p_pow), self.lat.nbr) * (0.5 * ds)
            self.W[0].add_(dW)
            self.W_tot.add_(dW)

        keep = float(np.exp(-dt / TAU_S))
        self.H = keep * self.H + (1.0 - keep) * z_in
        self.mismatch = mismatch
        self.lived_to += dt
        self.steps += 1
        drive = self.adjoint_read(self.W_tot, mismatch)
        # Единый физический масштаб обмотки кристалла (n, k): когерентный отклик
        # `W† Δ` имеет масштаб n/(2√k), а единичная случайная волна `h_dir` с `poles` даёт O(1).
        scale_c = self.n / (2.0 * np.sqrt(self.k))
        if explore and float(self.H.norm()) > 1e-9:
            # Биологическая адаптация (spike-frequency adaptation + extinction burst):
            # когда мир перестал откликаться на действие (dz ≈ 0), накапливается утомление
            # `fatigue` вдоль неэффективного стремления `intent` -> при тупике `intent - 1.6*fatigue`
            # меняет знак (откат назад и смена направления) и ускоряет поисковую фазу.
            f_norm = float(self.fatigue.norm())
            frust = f_norm / (f_norm + 0.5 * scale_c)
            d_pow = drive.norm().square()
            spont = max(
                float(1.0 / np.sqrt(1.0 + (self.k - 1.0) * float(d_pow / (d_pow + self.n)))),
                0.30 + 0.70 * frust,
            )
            self._explore_phase += (dt / TAU_S) * (1.0 + 3.0 * frust)
            phase = complex(np.exp(1j * self._explore_phase))
            h_dir = self.H / (self.n + self.H.norm().square()).sqrt()
            intent = drive + h_dir * (0.45 * spont * phase * scale_c)
            if self.prev_z is not None and dt > 0.0:
                dz_n = float((z_in - self.prev_z).norm())
                z_n = float(z_in.norm())
                stall = float(1.0 - dz_n / (dz_n + 0.15 * z_n + 1e-9))
                f_keep = float(np.exp(-dt / (2.0 * TAU_S)))
                self.fatigue = f_keep * self.fatigue + (1.0 - f_keep) * stall * intent
            drive = intent - 1.6 * self.fatigue
        m_keep = float(np.exp(-dt / 0.25))
        self.motor_wave = m_keep * self.motor_wave + (1.0 - m_keep) * drive
        self.prev_z, self.prev_u = z_in.detach(), u.detach()
        return {"reply": reply, "mismatch": mismatch, "predicted_delta": pred_delta, "drive": drive}

    def act(self, channels: list[str], *, open_loop: bool = False) -> list[float]:
        if open_loop or not channels:
            return [0.0] * len(channels)
        poles = self.motor_poles(channels)
        scale_c = self.n / (2.0 * np.sqrt(self.k))
        raw = (poles.conj() @ self.motor_wave).real / scale_c
        return torch.tanh(raw).tolist()

    def sleep(self, slept_s: float) -> None:
        if slept_s > 0.0:
            C = 2.0 ** np.arange(LADDER)
            g = 4.0 ** -np.arange(LADDER) / TAU_PTP_S
            M = np.diag(-(g + np.concatenate([[0.0], g[:-1]])) / C)
            M += np.diag(g[:-1] / C[1:], -1) + np.diag(g[:-1] / C[:-1], 1)
            phi = torch.linalg.matrix_exp(torch.as_tensor(M * float(slept_s))).to(device=self.dev, dtype=torch.float32)
            self.W.copy_(torch.view_as_complex(torch.tensordot(phi, torch.view_as_real(self.W), dims=([-1], [0]))))
            self.W_tot.copy_(torch.view_as_complex(torch.tensordot(self._cap, torch.view_as_real(self.W), dims=([-1], [0]))))
        self.H.zero_()
        self.mismatch.zero_()
        self.motor_wave.zero_()
        self.fatigue.zero_()
        self._explore_phase = 0.0
        self.prev_z = self.prev_u = None

    def to_dict(self) -> dict:
        return {
            "kind": "zero_core",
            "n_units": self.n,
            "k_bonds": self.k,
            "seed": self.seed,
            "lived_to": float(self.lived_to),
            "steps": int(self.steps),
            "crystal_W": self.W.to("cpu", copy=True).numpy(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ZeroCore":
        inst = cls(n=int(d["n_units"]), k=int(d["k_bonds"]), seed=int(d["seed"]))
        inst.lived_to = float(d["lived_to"]) if "lived_to" in d else 0.0
        inst.steps = int(d["steps"]) if "steps" in d else 0
        if "crystal_W" in d and d["crystal_W"] is not None:
            arr = np.asarray(d["crystal_W"])
            if arr.shape != inst.W.shape or not np.iscomplexobj(arr) or not np.isfinite(arr).all():
                raise ValueError("Invalid crystal_W")
            inst.W.copy_(torch.as_tensor(arr, dtype=torch.complex64, device=inst.dev))
            inst.W_tot.copy_(torch.view_as_complex(torch.tensordot(inst._cap, torch.view_as_real(inst.W), dims=([-1], [0]))))
        return inst
