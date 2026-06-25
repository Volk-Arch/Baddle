"""cooc_persist_probe — does the topological role carrier survive a save/load round-trip?

Igor 2026-06-25 (persistence slice). `accumulate_cooc` grows a directed word co-occ store on the Runtime
(`_word_cooc` + its in-edge mirror `_word_cooc_in`). Until now it was in-memory only — a node's role reset
to nothing each boot. This probe drives the REAL bundle path (rt.save → fresh Runtime → rt2.load) and checks
the role MATURES across sessions:
  · the out-edge store comes back byte-identical;
  · the in-edge mirror is rebuilt as the exact transpose (it is NOT persisted — derived on load, one source
    of truth, so the bundle holds half the data and the mirror can't drift);
  · node_role AND role_match are identical post-load — the role is usable, not just stored;
  · the on-disk JSON carries `word_cooc` but NOT `word_cooc_in` (proves the single-source design).

Run:  python scripts/cooc_persist_probe.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from api.runtime import Runtime  # noqa: E402
from process.role_topology import accumulate_cooc, node_role, role_match  # noqa: E402

# 3 domains, each a star (centre + periphery) under a wider container — enough for roles AND a cross-cluster
# role_match (centre↔centre across domains). Same shape as live_topology_probe, fed straight to accumulate_cooc.
CORPUS = []
for centre, container, periph, ctx in [
    ("папа",    "семья",   ("мама", "сын", "дочь"),     ("дом", "ужин", "праздник")),
    ("солнце",  "система", ("земля", "марс", "юпитер"), ("космос", "орбита", "галактика")),
    ("столица", "страна",  ("город", "регион", "село"), ("граница", "народ", "история")),
]:
    for p in periph:
        CORPUS += [f"{centre} {p}"] * 3
    CORPUS.append(f"{container} {centre} " + " ".join(periph))
    CORPUS.append(f"{container} {centre}")
    for c in ctx:
        CORPUS.append(f"{container} {c}")

SAMPLE = ["папа", "солнце", "столица", "семья", "система", "мама", "земля"]


def _transpose(co: dict) -> dict:
    inc: dict = {}
    for a, nbrs in co.items():
        for b, w in nbrs.items():
            inc.setdefault(b, {})[a] = w
    return inc


def main() -> None:
    rt = Runtime(auto_load=False)
    accumulate_cooc(rt, CORPUS)
    vocab = len(rt._word_cooc)
    roles_before = {w: node_role(rt, w) for w in SAMPLE}
    mates_before = {w: role_match(rt, w, k=3) for w in SAMPLE}
    print(f"ingested {len(CORPUS)} sentences; co-occ vocab {vocab}", flush=True)

    fd, path = tempfile.mkstemp(suffix=".json", prefix="cooc_persist_")
    os.close(fd)
    checks: list[tuple[str, bool]] = []
    try:
        res = rt.save(path)
        assert res.get("ok"), f"save failed: {res}"

        # On-disk shape: out-edges persisted, mirror NOT (single source of truth).
        with open(path, encoding="utf-8") as f:
            disk = json.load(f)
        checks.append(("bundle carries `word_cooc`", "word_cooc" in disk))
        checks.append(("bundle OMITS `word_cooc_in` (mirror derived)", "word_cooc_in" not in disk))

        rt2 = Runtime(auto_load=False)
        # A fresh Runtime hasn't touched co-occ yet — prove load is what fills it.
        checks.append(("fresh runtime starts empty", not getattr(rt2, "_word_cooc", {})))
        lres = rt2.load(path)
        assert lres.get("ok"), f"load failed: {lres}"

        checks.append(("out-edges survive identically", rt2._word_cooc == rt._word_cooc))
        checks.append(("in-edge mirror == exact transpose", rt2._word_cooc_in == _transpose(rt2._word_cooc)))
        checks.append(("in-edge mirror matches pre-save", rt2._word_cooc_in == rt._word_cooc_in))

        roles_after = {w: node_role(rt2, w) for w in SAMPLE}
        mates_after = {w: role_match(rt2, w, k=3) for w in SAMPLE}
        checks.append(("node_role identical across the round-trip", roles_after == roles_before))
        checks.append(("role_match identical across the round-trip", mates_after == mates_before))
        # The carrier must actually carry a cross-domain analogy, else «identical» is vacuously empty.
        checks.append(("role_match is non-trivial (centre→centre)", bool(mates_after.get("папа"))))
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

    print("\n── round-trip ──")
    for label, ok in checks:
        print(f"   {'✓' if ok else '✗'}  {label}")
    print(f"\n   папа role-mates after load: {mates_after.get('папа')}")

    ok_all = all(ok for _, ok in checks)
    print("\n   " + (
        "CO-OCC PERSISTS — the topological role carrier rides the bundle and matures across sessions;\n"
        "   the in-edge mirror is rebuilt as the transpose, so one source of truth survives the round-trip."
        if ok_all else
        "ROUND-TRIP BROKEN — the carrier did not survive save/load intact (see ✗ above)."))
    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
