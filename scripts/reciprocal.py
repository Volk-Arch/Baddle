"""Local constitutive experiments on the actual Baddle graph. No runtime hooks."""
from __future__ import annotations

import math

import torch

from memory.core import GRAIN_S
from memory.timewaves import bond_turn


class Material:
    """A batch of isolated copies of the same lattice, in s = omega * t.

    stock: original turn recording. rigid: no recording.
    spring: canonical momentum for the real tilt, unit mass and stiffness.
    bond: a complex compliant link with unit viscous resistance.
    polar: retain the intensity imbalance as the third coordinate of that link.
    inertial: same potential with unit edge masses and viscous impedance sqrt(w).
    loaded: both force and viscous load use the conductance w.
    weighted: inertia, resistance and potential all proportional to the same w.
    maxwell: compliant link with elastic extension and a moving rest position.
    virgin: the same link before exposure, with its compliance disabled.
    """

    def __init__(self, lat, kind, copies=1):
        self.lat, self.kind = lat, kind
        self.w, self.j = lat.weights.double(), lat.neighbors
        self.ds = lat.omega * GRAIN_S
        self.h = self.w.new_zeros((copies, lat.n), dtype=torch.complex128)
        self.q = self.w.new_zeros((copies, *self.w.shape))
        self.p = None
        self.z = self.pz = None
        if kind == "spring":
            self.p = torch.zeros_like(self.q)
        elif kind in ("bond", "virgin", "polar", "inertial", "loaded", "weighted", "maxwell"):
            if kind not in ("bond", "virgin"):
                self.z = torch.zeros_like(self.q)
            # At rest the off-diagonal matrix element is +w, as in Baddle.
            self.q = -torch.ones_like(self.q, dtype=self.h.dtype)
            if kind in ("inertial", "loaded", "weighted", "maxwell"):
                self.p = torch.zeros_like(self.q)
                self.pz = torch.zeros_like(self.z)
                self.mass = self.w if kind == "weighted" else torch.ones_like(self.w)
                self.coupling = self.w/self.mass.masked_fill(self.mass == 0., 1.)
                self.drag = self.w.sqrt() if kind == "inertial" else self.coupling
                self.heat = self.h.real.new_zeros(copies)
                if kind == "maxwell":
                    self.x = torch.zeros_like(self.q)
                    self.xz = torch.zeros_like(self.z)
        elif kind not in ("rigid", "stock"):
            raise ValueError(kind)

    def operator(self):
        if self.q.is_complex():
            diagonal = .5*(1.+self.q.abs().square())
            if self.z is not None:
                diagonal = diagonal + .5*self.z.square() - self.z
            return -self.w*self.q, (self.w*diagonal).sum(-1)
        return self.lat.edge_weights(self.q), 0.

    def velocity(self, h):
        y, diagonal = self.operator()
        return -1j*((y*h[..., self.j]).sum(-1) + diagonal*h)

    def force(self, h):
        pair = h[..., :, None]*h[..., self.j].conj()
        if self.kind == "spring":
            root = (1.+self.q.square()).rsqrt()
            return 2.*self.w*root**3*(pair.conj()/(1.-1j*self.q*root)**2).imag
        power = h.abs().square()
        return self.w*(2.*pair - (power[..., :, None]+power[..., self.j])*self.q)

    def energy(self):
        e = (self.h.conj()*1j*self.velocity(self.h)).real.sum(-1)
        if self.kind == "spring":
            e = e + .25*(self.p.square()+self.q.square()).sum((-2, -1))
        if self.pz is not None:
            e = e + self.mechanical()
        return e

    def mechanical(self):
        density = self.mass*(self.p.abs().square()+self.pz.square())
        if self.kind == "maxwell":
            density = density+self.w*(self.x.abs().square()+self.xz.square())
        return .25*density.sum((-2, -1))

    def kick(self, h, ds):
        power = h.abs().square()
        left, right = power[..., :, None], power[..., self.j]
        pair = h[..., :, None]*h[..., self.j].conj()
        self.p = self.p + ds*self.coupling*(2.*pair-(left+right)*self.q)
        self.pz = self.pz + ds*self.coupling*(left-right-(left+right)*self.z)

    def drift(self, ds):
        # Exact free edge including drag. Count viscous work, never renormalize.
        if self.kind == "maxwell":
            self.maxwell(ds)
            return
        loss = -torch.expm1(-ds*self.drag)
        distance = torch.where(self.drag == 0., ds, loss/self.drag.masked_fill(self.drag == 0., 1.))
        self.q = self.q + distance*self.p
        self.z = self.z + distance*self.pz
        power = self.p.abs().square()+self.pz.square()
        self.heat += .25*(self.mass*loss*(2.-loss)*power).sum((-2, -1))
        self.p = (1.-loss)*self.p
        self.pz = (1.-loss)*self.pz

    def maxwell(self, ds):
        """Free spring in series with unit viscosity. x = r - rest.

        x' = p - w*x, p' = -w*x, rest' = w*x. The conserved vector
        rest + p gives r after the free evolution, including a long pause.
        """
        old = self.mechanical()
        rate = self.w*.5
        angle = ds*(self.w-rate.square()).sqrt()
        decay = torch.exp(-ds*rate)
        c = decay*angle.cos()
        s = ds*decay*torch.sinc(angle/math.pi)

        def advance(r, x, p):
            extension = (c-rate*s)*x+s*p
            momentum = (c+rate*s)*p-self.w*s*x
            return r+(extension-x)+(p-momentum), extension, momentum

        self.q, self.x, self.p = advance(self.q, self.x, self.p)
        self.z, self.xz, self.pz = advance(self.z, self.xz, self.pz)
        self.heat += old-self.mechanical()

    def relax(self, h, ds):
        # Exact flow at fixed h. A dark pair has zero force and zero rate.
        power = h.abs().square()
        load = power[..., :, None]+power[..., self.j]
        pair = h[..., :, None]*h[..., self.j].conj()
        u = -torch.expm1(-ds*self.w*load)
        denom = load.masked_fill(load == 0, 1.)
        self.q = self.q + u*(2.*pair/denom - self.q)
        if self.z is not None:
            contrast = (power[..., :, None]-power[..., self.j])/denom
            self.z = self.z + u*(contrast-self.z)

    def travel(self, h, ds):
        if not self.q.is_complex() and abs(ds) == self.ds:
            return self.lat.step(h, backward=ds < 0, area=self.q)
        # Fixed Hermitian generator. Independent of the response law.
        y, diagonal = self.operator()
        # Bound the exponential argument by a row sum. A freely coasting
        # edge can be stiff after a dark interval. Subdivide the exponential,
        # never trim a displacement or rescale the state.
        bound = abs(ds)*float((y.abs().sum(-1)+abs(diagonal)).amax())
        parts = max(1, math.ceil(bound))
        order = 12 if bound < .4 else 17
        out = h
        for _ in range(parts):
            term = out
            for k in range(1, order+1):
                term = (-1j*ds/(parts*k))*((y*term[..., self.j]).sum(-1)+diagonal*term)
                out = out + term
        return out

    def step(self, *, drive=None, write=True, ds=None):
        """Strang split. Only explicitly supplied contact sites are clamped."""
        ds = self.ds if ds is None else ds
        h = self.h
        if write and self.kind == "spring":
            self.q = self.q + .5*ds*self.p
            self.p = self.p + .5*ds*(self.force(h)-self.q)
        if write and self.kind in ("bond", "polar"):
            self.relax(h, .5*ds)
        if write and self.pz is not None:
            self.drift(.5*ds)
            self.kick(h, .5*ds)
        new = self.travel(h, ds)
        if drive is not None:
            sites, values = drive
            new[..., sites] = values
        if write and self.kind == "spring":
            self.p = self.p + .5*ds*(self.force(new)-self.q)
            self.q = self.q + .5*ds*self.p
        if write and self.kind in ("bond", "polar"):
            self.relax(new, .5*ds)
        if write and self.pz is not None:
            self.kick(new, .5*ds)
            self.drift(.5*ds)
        if write and self.kind == "stock":
            power = .5*(h.abs().square()+new.abs().square())
            turn = bond_turn(h, new, self.j).real
            self.q = self.q + self.w*(turn/(1.+power[..., :, None]+power[..., self.j]))
        self.h = new
        return new

    def dark(self, seconds):
        """Remove the incident field. Propagate the remaining medium analytically."""
        self.h = torch.zeros_like(self.h)
        if self.pz is not None:
            self.drift(self.lat.omega*seconds)
        if self.kind == "spring":
            angle = self.lat.omega*seconds
            c, s = math.cos(angle), math.sin(angle)
            self.q, self.p = c*self.q+s*self.p, c*self.p-s*self.q


def free_run(medium, initial, steps, *, interval=100, subdivisions=1):
    """Observer only. Compare the actual change to the response at fixed h.

    Axes: sample, copy, metric. Columns: norm squared ratio, launch overlap,
    overlap with last interval boundary, frequency width, signed response,
    energy change plus tracked heat, total energy, mechanical part, response
    without common rotation, sum of positive local responses. Energy change
    is a balance error only for conservative laws or with explicit heat.
    """
    from scripts.phase_retention import observables

    medium.h = initial.clone()
    start = last = medium.h
    scale = start.abs().square().sum(-1)
    baseline = medium.energy()
    records = []
    for i in range(steps):
        old = medium.h
        before = medium.velocity(old)
        for _ in range(subdivisions):
            new = medium.step(ds=medium.ds/subdivisions)
        delta = medium.velocity(old)-before
        local = ((new-old).conj()*delta).real
        along = local.sum(-1)
        parallel = (old.conj()*(new-old)).sum(-1)/scale
        shape = along-(parallel.conj()*(old.conj()*delta).sum(-1)).real
        energy = medium.energy()
        velocity = medium.velocity(new)
        common = (new.conj()*velocity).sum(-1, keepdim=True)/scale[:, None]
        width = (velocity-common*new).norm(dim=-1)*medium.lat.omega/scale.sqrt()
        spring = torch.zeros_like(energy)
        if medium.kind == "spring":
            spring = .25*(medium.q.square()+medium.p.square()).sum((-2, -1))
        if medium.pz is not None:
            spring = medium.mechanical()
        f, _, power = observables(start, new).unbind(-1)
        recent = observables(last, new)[..., 0]
        records.append(torch.stack((power, f, recent, width, along/scale,
                                    (energy-baseline+getattr(medium, "heat", 0.))/scale,
                                    energy/scale, spring/scale, shape/scale,
                                    local.clamp_min(0.).sum(-1)/scale), -1))
        if (i+1) % interval == 0:
            last = new
    return torch.stack(records).cpu().numpy()


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    import numpy as np

    from memory.field import BeliefCore
    from scripts.partial_cue import patterns
    from scripts.phase_retention import imprint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--units", type=int, default=512)
    parser.add_argument("--bonds", type=int, default=16)
    parser.add_argument("--first", type=int, default=40)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--subdivisions", type=int, default=1)
    parser.add_argument("--initial", choices=["eye", "field"], default="eye")
    parser.add_argument("--kinds", nargs="+", default=["stock", "spring", "polar", "maxwell"])
    args = parser.parse_args()
    if min(args.seeds, args.steps, args.subdivisions) <= 0:
        parser.error("Expected positive counts")
    args.out.mkdir(parents=True, exist_ok=False)
    for seed in range(args.first, args.first+args.seeds):
        b = BeliefCore(args.units, k_bonds=args.bonds, seed=seed)
        if args.initial == "field":
            h = imprint(args.units, args.bonds, seed, 36)[0].to(torch.complex128)[None]
        else:
            eye, frames, _, _, _ = patterns(b, seed, "contact")
            h = b.H.new_zeros((1, b.n), dtype=torch.complex128)
            h[0, eye] = frames[0, 0]
        for kind in args.kinds:
            result = free_run(Material(b._lat, kind), h, args.steps,
                              subdivisions=args.subdivisions)[:, 0]
            if not np.isfinite(result).all():
                raise FloatingPointError(kind)
            np.save(args.out / f"{kind}-{seed}.npy", result)
            print(seed, kind, int((result[:, 4]>0).sum()), float(result[-1, 2]), flush=True)
