"""Three separate propagation laws in a local Commit_Labs checkout.

Run with that project's Python. No Commit_Labs dependency in the Baddle core.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def impulse():
    from goldlab.world.engine import ExchangeWorld

    # A timelike chain in 3+1 with only one direct successor per event.
    x = np.zeros((10, 4))
    x[:, 0] = np.arange(len(x))
    world = ExchangeWorld(x, rho=1., al=.8, field=False)
    source = np.eye(len(x))[0]
    result = {}
    for m in (0, 1):
        phi = world.packet_march(m, source, backend="cpu")
        np.testing.assert_allclose(phi, world.Gm(m) @ source, atol=1.e-7)
        result[f"mass_{m}"] = phi.real.tolist()
    return result


def reservoir():
    from goldlab.instruments.closed import Closed

    s = Closed(rho=4., L=6., dim=2)
    center = np.linalg.norm(s.X, axis=1).argmin()
    np.testing.assert_allclose(s.X[center], 0.)
    times = [.01, .5, 1., 2., 3., 4., 5., 6.1]
    res, amp, _, total = s.run({center: np.ones(1)}, slices=times)
    begin, end = s.X[np.asarray(s.edges), 0].T
    terminal = np.array([len(out) == 0 for _, out, _ in s.legs])
    rows = []
    for t in times:
        through = (begin < t) & (end >= t)
        past = s.X[:, 0] < t
        rows.append(dict(t=t, visible=float(np.linalg.norm(amp[through])**2),
                         internal=float(res[past & ~terminal].sum()),
                         terminal=float(res[past & terminal].sum())))
    np.testing.assert_allclose(total, 1., atol=1.e-12, rtol=0.)
    return dict(events=s.n, samples=rows)


def packet():
    from goldlab.world import mir

    x, _, _ = mir.chain(L=200.)
    h = mir.operator(x, np.full(len(x), .5))
    e, u = mir.bands(h)
    start = np.zeros((len(x), 2), complex)
    start[:, 0] = np.exp(-.5*((x-100.)/3.)**2 + .4j*x)
    start[:, 1] = 1j*start[:, 0]
    start = start.ravel()/np.linalg.norm(start)
    rows = []
    for t in (0., 2., 10., 20., 40.):
        psi = mir.evolve(start, e, u, t)
        region = psi.reshape(-1, 2)[np.abs(x-100.) < 5.]
        rows.append(dict(t=t, power=float(np.linalg.norm(psi)**2),
                         energy=float(np.vdot(psi, h @ psi).real),
                         local=float(np.linalg.norm(region)**2),
                         overlap=float(abs(np.vdot(start, psi))**2)))
    back = mir.evolve(psi, e, u, -t)
    return dict(sites=len(x), samples=rows, reversal_error=float(np.linalg.norm(back-start)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Root of Commit_Labs")
    args = parser.parse_args()
    sys.path.insert(0, str((args.checkout / "goldlab").resolve()))
    print(json.dumps(dict(chain=impulse(), closed=reservoir(), packet=packet()),
                     allow_nan=False, indent=2))
