import io

p = "scripts/honesty_probe.py"
lines = open(p, encoding="utf-8").read().splitlines(keepends=True)
idx = None
for i, l in enumerate(lines):
    if l.startswith('    print("\\n') and "ГЕЙТ" in l:
        idx = i
        break
assert idx is not None, "anchor not found"
ins = (
    '    _rv = {k: (_auc(cat(v, 0), cat(v, 1)) if v else float("nan")) for k, v in rival.items()}\n'
    '    _a, _b = _rv["с полом"], _rv["вне пола"]\n'
    '    _fa = f"{_a:.4f}" if np.isfinite(_a) else "—"\n'
    '    _fb = f"{_b:.4f}" if np.isfinite(_b) else "—"\n'
    '    print(f"{\'⊙ соперник\':<12}'
    '{\'ДАЛЬНОСТЬ (не бит)\':<22}'
    '{\'—\':>16}{_fa:>16}{_fb:>10}")\n'
)
lines.insert(idx, ins)
s = "".join(lines)

old_gate = (
    '    if np.isfinite(_rv["вне пола"]) '
    'and _rv["вне пола"] > 0.60:\n'
)
assert old_gate in s, "gate line"
i0 = s.index(old_gate)
i1 = s.index("\n", s.index("знаю ли", i0)) + 1
s = s[:i0] + (
    '    if np.isfinite(_b) and _b > 0.60:\n'
    '        print(f"   [FAIL] ⊙ СОПЕРНИК-'
    'ДАЛЬНОСТЬ выигрывает '
    'ВНЕ ПОЛА ({_b:.4f}) — "\n'
    '              f"прибор мерит '
    '«далеко ли», а не '
    '«знаю ли, где вру»")\n'
) + s[i1:]

old_bad = "        if np.isfinite(h) and h < 0.5:\n            bad.append((k, cl, h))"
assert old_bad in s
s = s.replace(old_bad,
    "        # ⊙ ГЕЙТ СУДИТ "
    "колонку «ВНЕ ПОЛА»: "
    "на полу отвечает "
    "ПЛОСКОСТЬ, и там всякая\n"
    "        #   величина, растущая "
    "с дальностью, выходит "
    "честной.\n"
    "        _jd = ho if np.isfinite(ho) else h\n"
    "        if np.isfinite(_jd) and _jd < 0.5:\n"
    "            bad.append((k, cl, _jd))")
s = s.replace('claim_of = {"z": "conf",',
              'claim_of = {"z": "своя σ канала",')
open(p, "w", encoding="utf-8").write(s)
print("ok")
