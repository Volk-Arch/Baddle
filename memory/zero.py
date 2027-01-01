"""Baddle-Zero: plastic 10D crystal core.

One complex plastic edge tensor W (5-step Benna-Fusi ladder) and one field H:
  1. Forward geometry:   y = W_tot * u(z)
  2. Live mismatch:      mismatch = diffract(z, y)   (Zeigarnik: 0 at equilibrium & on noise)
  3. Adjoint motor pull: W^H (mismatch - W * mean induced motor copy)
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
TAU_MOTOR_S = 0.25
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
        self.forecast = torch.zeros(self.n, dtype=torch.complex64, device=dev)
        self.horizon = torch.zeros(self.n, dtype=torch.complex64, device=dev)
        self.motor_wave = torch.zeros(self.n, dtype=torch.complex64, device=dev)
        self.fatigue = torch.zeros(self.n, dtype=torch.complex64, device=dev)
        self.motor_fatigue = torch.zeros(self.n, dtype=torch.complex64, device=dev)
        self.frustration: float = 0.0
        self.prev_z = self.prev_u = None
        self.lived_to: float = 0.0
        self._stall_phase: float = 0.0
        self.winding_scale = self.n / (2.0 * np.sqrt(self.k))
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

    def motor_poles(self, channels: list[str] | tuple[str, ...]) -> torch.Tensor:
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


    def motor_copy_wave(self, channels: list[str] | tuple[str, ...], values) -> torch.Tensor | None:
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

    def loaded_residual(self, mismatch: torch.Tensor, windings, fraction: float) -> torch.Tensor:
        """Feedback from the mean current induced during this exposure.

        B_j = W p_j is the learned change of sensation for unit current j.
        For a real increment i, i = fraction/s Re[B† (mismatch − B i)].
        This is a passive load: the Gram matrix includes mutual impedances.
        """
        poles = self.motor_poles(windings)
        modes = (self.W_tot * poles[:, self.lat.nbr]).mean(-1)
        b = torch.view_as_real(modes).flatten(1)
        load = b @ b.T
        load.diagonal().add_(self.winding_scale / fraction)
        induced = b @ torch.view_as_real(mismatch).flatten()
        current = torch.linalg.solve(load, induced)
        return mismatch - torch.view_as_complex((current @ b).view(-1, 2))

    def step(self, z_in: torch.Tensor, dt: float, *, motor_copy: torch.Tensor | None = None,
             windings=(), impact: float = 0.0) -> dict[str, torch.Tensor]:
        dt = float(dt)
        if dt < 0.0 or not np.isfinite(dt):
            raise ValueError("Invalid exposure interval")
        ds = dt / TAU_S
        u = self.lat.hop(z_in) * (z_in.norm() / np.sqrt(self.n))
        reply = self.forward_read(self.W_tot, u)
        mismatch = self.diffract(z_in, reply)
        # Естественный 2-й шаг внутреннего конуса будущего на тех же рёбрах W_tot (ряд Неймана)
        if float(mismatch.norm()) > 1e-9:
            u2 = self.lat.hop(mismatch) * (mismatch.norm() / np.sqrt(self.n))
            horizon = self.diffract(mismatch, self.forward_read(self.W_tot, u2))
        else:
            horizon = mismatch.new_zeros(self.n)
        # Постоянное внутреннее предвосхищение `self.forecast`: остаток между
        # уже представленным будущим и приходящим миром z_in (0 при совпадении)
        if float(self.forecast.norm()) > 1e-9:
            p_in = z_in.norm().square().clamp_min(1e-30)
            f_gap = self.forecast - z_in * ((z_in.conj() @ self.forecast) / p_in)
        else:
            f_gap = mismatch.new_zeros(self.n)
        pred_delta = self.forward_read(self.W_tot, motor_copy) if motor_copy is not None else z_in * 0
        # Both directions must read the same bonds before this exposure writes.
        h = dt / TAU_MOTOR_S
        motor_keep = float(np.exp(-h))
        # W learns from mean effort over an interval. Match that measure
        # on the return path: mean of 1-exp(-t/tau) from 0 to dt.
        fraction = 1. + float(np.expm1(-h)) / h if h else 0.
        # Единый ток рассогласования: мгновенный склон `mismatch` + незавершённое предвосхищение `f_gap`
        active = mismatch + f_gap
        rest = self.loaded_residual(active, windings, fraction) if windings and fraction > 0. else active
        drive = self.adjoint_read(self.W_tot, rest)

        if dt:
            fast_y = self.forward_read(self.W[0], u)
            w_load = self.W[0].abs().square().mean(1) / self.k
            u_pow = u.abs().square()[self.lat.nbr].mean(1)
            dW = bond_current(u, (z_in - fast_y) / (1.0 + ds * u_pow + 0.5 * w_load), self.lat.nbr) * ds
            if self.prev_z is not None:
                dz = z_in - self.prev_z
                if motor_copy is not None and float(motor_copy.norm()) > 1e-9:
                    m_pow = motor_copy.abs().square()[self.lat.nbr].mean(1)
                    dW = dW + bond_current(motor_copy, (dz - pred_delta) / (1.0 + ds * m_pow + 0.5 * w_load), self.lat.nbr) * ds
                else:
                    p_pow = self.prev_u.abs().square()[self.lat.nbr].mean(1)
                    dW = dW + bond_current(self.prev_u, dz / (1.0 + ds * p_pow + 0.5 * w_load), self.lat.nbr) * (0.5 * ds)
            self.W[0].add_(dW)
            self.W_tot.add_(dW)

        # In s = t/τ, H' = z − H and F' = H − F. With z held constant,
        # (H − F)' = exp(−s) [(1−s) a − b], a=z−H(0), b=H(0)−F(0).
        keep = float(np.exp(-ds))
        # One increment for every winding. The observer can subtract just this
        # exposure's contribution without disconnecting inertia or adaptation.
        # При накопленной фрустрации (дёргание на месте / зацикливание у стены)
        # петля обратной связи `W† rest` мягко демпфируется `1/(1 + 2*frust)`, гася 5 Гц резонанс.
        damp = 1.0 / (1.0 + 2.0 * self.frustration)
        response = (1.0 - motor_keep) * damp * drive
        self.motor_wave = motor_keep * self.motor_wave + response
        # Integrate that current through the winding over the same interval.
        # j0 and j1 are its kernel's moments against exp(−s) and s exp(−s).
        rate = TAU_S / TAU_MOTOR_S
        j0 = rate * (keep - motor_keep) / (rate - 1)
        j1 = (rate * ds * keep - j0) / (rate - 1)
        a, b = z_in - self.H, self.H - self.fatigue
        # Incoherent currents from k neighbours add in power.
        coupling = self.winding_scale * (self.k * (self.n + z_in.norm().square())).rsqrt()
        self.motor_wave += coupling * ((j0 - j1) * a - j0 * b)
        drive = drive + coupling * keep * ((1.0 - ds) * a - b)
        if dt > 0.0 and float(self.H.norm()) > 1e-9:
            # Адаптация к застою (`H ≈ F`) и физическому удару (`impact` от датчика bump):
            # 1) реальный удар сразу поднимает фрустрацию (ноцицептивный рефлекс);
            # 2) при застое или ударе `escape` даёт плавный, но уверенный манёвр разворота
            #    и отхода (фаза `_stall_phase` крутится плавно ~0.7 рад/с без дёргания).
            if impact > 0.0:
                self.frustration = min(1.0, self.frustration + 0.45 * min(1.0, float(impact)))
            h_n = float(self.H.norm())
            b_n = float(b.norm())
            stall = float(1.0 - b_n / (b_n + 0.08 * h_n + 1e-9))
            f_keep = float(np.exp(-dt / (2.0 * TAU_S)))
            if self.frustration > 1e-6:
                frust = self.frustration
                self._stall_phase += (dt / TAU_S) * (0.7 + 0.8 * frust)
                h_dir = self.H / (self.n + self.H.norm().square()).sqrt()
                escape = (-1.6 * self.motor_fatigue
                          + h_dir * (0.65 * frust * complex(np.exp(1j * self._stall_phase)) * self.winding_scale))
                self.motor_wave = self.motor_wave + (1.0 - motor_keep) * (0.70 * escape)
            mw_n = float(self.motor_wave.norm())
            effort_level = mw_n / (mw_n + 0.15 * np.sqrt(self.n))
            self.frustration = f_keep * self.frustration + (1.0 - f_keep) * stall * max(effort_level, 0.35 * stall)
            self.motor_fatigue = f_keep * self.motor_fatigue + (1.0 - f_keep) * stall * self.motor_wave
        old = self.H
        self.H = keep * old + (1.0 - keep) * z_in
        self.fatigue = keep * self.fatigue + ds * keep * old + (1.0 - (1.0 + ds) * keep) * z_in
        self.mismatch = mismatch
        self.horizon = horizon
        # Внутренняя модель будущего непрерывно обновляется вдоль открытого 2-шагового конуса
        cone = mismatch + horizon
        self.forecast = keep * f_gap + (1.0 - keep) * cone
        self.lived_to += dt
        self.steps += 1
        self.prev_z, self.prev_u = z_in.detach(), u.detach()
        return {"reply": reply, "mismatch": mismatch, "horizon": horizon,
                "forecast": self.forecast, "predicted_delta": pred_delta,
                "drive": drive, "response": response}

    def act(self, channels: list[str] | tuple[str, ...], *, open_loop: bool = False,
            wave: torch.Tensor | None = None) -> list[float]:
        if open_loop or not channels:
            return [0.0] * len(channels)
        poles = self.motor_poles(channels)
        raw = (poles.conj() @ (self.motor_wave if wave is None else wave)).real / self.winding_scale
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
        self.forecast.zero_()
        self.horizon.zero_()
        self.motor_wave.zero_()
        self.fatigue.zero_()
        self.motor_fatigue.zero_()
        self.frustration = 0.0
        self._stall_phase = 0.0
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
