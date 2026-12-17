"""Честные замеры 5-го уровня обучения (`BeliefCore.attend(mode='auto')`):
  - Замер 1: held-out Test A (новые слова без пересечений с train) + Test B (`positional`)
             + контроли `_att_gate = 0`, фиксированные режимы, zero-shot.
  - Замер 2: сходимость `_att_sharp`, `_att_theta`, `‖_att_gate‖`, `_meta_plasticity` на 100 ходах
             + контроль с фиксированным `sharp = 3.0`.
"""
from __future__ import annotations

import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from house.device import torch_device
from memory.field import BeliefCore, WORD


def _make_world(seed: int = 11, domain_context: bool = False):
    rng = np.random.default_rng(seed)
    bc = BeliefCore(seed=seed)

    def _rnd_vec():
        return rng.standard_normal(128).astype(np.float32)

    dom_2hop = _rnd_vec()
    dom_1hop = _rnd_vec()

    def _add_word(name: str, t: float, proto=None, proto_w: float = 0.0) -> str:
        v = _rnd_vec()
        if proto is not None and proto_w > 0.0:
            v = (1.0 - proto_w) * v + proto_w * proto
        k = bc.input(WORD, bc.project(v), t, t + 0.25, label=name)
        bc.tag[bc._r(k)] = 0.0  # закрепляем в коре, чтобы _release не вычистил лабильные узлы
        return k

    t = 0.0
    ctx_alive = [_add_word(f"лес_{i}", t + i * 0.4) for i in range(3)]
    t += 2.0
    target_alive = _add_word("живой_класс", t)
    t += 1.0

    def _build_split(prefix: str, train_mr: bool):
        nonlocal t
        tasks_2h, tasks_1h, tasks_mr = [], [], []
        for i in range(10):
            ka = _add_word(f"{prefix}_2a_{i}", t, dom_2hop if domain_context else None, 0.45 if domain_context else 0.0)
            kb = _add_word(f"{prefix}_2b_{i}", t + 0.30)
            kc = _add_word(f"{prefix}_2c_{i}", t + 0.60)
            t += 1.2
            bc.live_to(t)
            for _ in range(2):
                bc._bond_write_both(bc.ME[0], bc._ME_tot, bc.Z[bc._r(ka)], bc.Z[bc._r(kb)])
                bc._bond_write_both(bc.ME[0], bc._ME_tot, bc.Z[bc._r(kb)], bc.Z[bc._r(kc)])
            tasks_2h.append(("2hop", ka, kc))

        for i in range(5):
            kp = _add_word(f"{prefix}_1p_{i}", t, dom_1hop if domain_context else None, 0.45 if domain_context else 0.0)
            kq = _add_word(f"{prefix}_1q_{i}", t + 0.30)
            t += 1.0
            bc.live_to(t)
            for _ in range(2):
                bc._bond_write_both(bc.ME[0], bc._ME_tot, bc.Z[bc._r(kp)], bc.Z[bc._r(kq)])
                bc._bond_write_both(bc.MA[0], bc._MA_tot, bc.Z[bc._r(kp)], 0.6 * bc.Z[bc._r(kq)])
            tasks_1h.append(("1hop", kp, kq))

        for i in range(6):
            kw = _add_word(f"{prefix}_mr_{i}", t)
            t += 2.5
            bc.live_to(t)  # разводим во времени, чтобы слова MR не сцепились между собой через ME
            for kc_ctx in ctx_alive:
                for _ in range(3):
                    bc._bond_write_both(bc.MA[0], bc._MA_tot, bc.Z[bc._r(kw)], bc.Z[bc._r(kc_ctx)])
                    bc._bond_write_both(bc.MA[0], bc._MA_tot, bc.Z[bc._r(kc_ctx)], bc.Z[bc._r(kw)])
            if train_mr:
                bc.bind_rule([kw], target_alive, weight=1.5)
            tasks_mr.append(("rule", kw, target_alive))

        return tasks_2h + tasks_1h + tasks_mr

    train_tasks = _build_split("tr", train_mr=True)
    test_a_tasks = _build_split("te", train_mr=False)

    test_b_tasks = []
    for seq_i in range(5):
        t += 2.0
        bc.live_to(t)
        seq_keys = []
        for w_i in range(10):
            kw = _add_word(f"seq{seq_i}_w{w_i}", t)
            seq_keys.append(kw)
            t += 0.30
        bc.live_to(t + 0.1)
        ch_key = bc.wrap(1)
        t += 1.0
        test_b_tasks.append(("pos3", ch_key, 3, seq_keys[3]))
        test_b_tasks.append(("pos7", ch_key, 7, seq_keys[7]))

    return bc, train_tasks, test_a_tasks, test_b_tasks


def _eval_tasks(bc: BeliefCore, tasks, *, mode: str = "auto", zero_gate: bool = False):
    saved_gate = None
    if zero_gate:
        saved_gate = bc._att_gate.clone()
        bc._att_gate.zero_()
    ok_by = {"2hop": [0, 0], "1hop": [0, 0], "rule": [0, 0]}
    abstain_n = 0
    vis_list = []
    for kind, qk, tk in tasks:
        res = bc.attend(qk, area=WORD, mode=mode, top_k=5)
        ok_by[kind][1] += 1
        if res["abstain"] or not res["weights"]:
            abstain_n += 1
        else:
            vis_list.append(res["visibility"])
            if res["weights"][0][0] == tk:
                ok_by[kind][0] += 1
    if saved_gate is not None:
        bc._att_gate.copy_(saved_gate)
    tot_ok = sum(v[0] for v in ok_by.values())
    tot_n = sum(v[1] for v in ok_by.values())
    return tot_ok, tot_n, ok_by, abstain_n, (float(np.mean(vis_list)) if vis_list else 0.0)


def _eval_positional_via_auto(bc: BeliefCore, test_b_tasks):
    ok_auto, abstain_n, ok_explicit, ok_read_pos = 0, 0, 0, 0
    ax_sums = {ax: 0.0 for ax in bc._att_axes}
    for _kind, ch_k, pos, target_w in test_b_tasks:
        res = bc.attend(ch_k, area=WORD, mode="auto", pos=pos, top_k=5)
        if res["abstain"] or not res["weights"]:
            abstain_n += 1
        elif res["weights"][0][0] == target_w:
            ok_auto += 1
        for ax, v in res.get("axis_weights", {}).items():
            ax_sums[ax] += float(v)
        r_pos = bc.attend(ch_k, area=WORD, mode="positional", pos=pos, top_k=5)
        if not r_pos["abstain"] and r_pos["weights"] and r_pos["weights"][0][0] == target_w:
            ok_explicit += 1
        w_rp, _s, _v = bc.read_position(ch_k, pos, area=WORD)
        if w_rp == target_w:
            ok_read_pos += 1
    n = len(test_b_tasks)
    ax_avg = {ax: round(ax_sums[ax] / max(n, 1), 4) for ax in bc._att_axes}
    return ok_auto, n, abstain_n, ax_avg, ok_explicit, ok_read_pos


def run_exp1():
    print("=" * 76)
    print("ЗАМЕР 1: HELD-OUT НА НОВЫЕ СЛОВА (ТЕСТ A) И НОВЫЙ ТИП ЗАДАЧИ (ТЕСТ B)")
    print("=" * 76)
    for dom_ctx, tag in [
        (False, "Изолированные ортогональные слова (0 доменного пересечения)"),
        (True, "С доменным контекстом (общий прототип домена, 0 пересечений по словам)"),
    ]:
        print(f"\n--- Режим A: {tag} ---")
        bc, train_tasks, test_a, test_b = _make_world(seed=11, domain_context=dom_ctx)

        b_ok0, b_n, b_abs0, b_ax0, b_exp0, b_rp0 = _eval_positional_via_auto(bc, test_b)
        print(f"  Zero-shot Test B (до обучения): auto={b_ok0}/{b_n}, abstain={100*b_abs0/b_n:.0f}%, axes={b_ax0} | mode='positional'={b_exp0}/{b_n}, read_position={b_rp0}/{b_n}")

        for m in ("content", "causal", "causal2", "rule", "both", "auto"):
            ok, n, by, ab, _ = _eval_tasks(bc, test_a, mode=m)
            lbl = "auto (до обуч.)" if m == "auto" else f"fixed {m:7s}"
            print(f"  Test A [{lbl:15s}]: {ok:2d}/{n} | 2h={by['2hop'][0]}/10  1h={by['1hop'][0]}/5  mr={by['rule'][0]}/6  abstain={ab}")

        for _ep in range(4):
            for _kind, qk, tk in train_tasks:
                bc.attend(qk, area=WORD, mode="auto", top_k=5)
                bc.attend_feedback(target_key=tk, lr=0.35, gate_lr=0.30)

        tr_ok, tr_n, tr_by, _, _ = _eval_tasks(bc, train_tasks, mode="auto")
        ta_ok, ta_n, ta_by, ta_ab, _ = _eval_tasks(bc, test_a, mode="auto")
        ta_ng_ok, _, ta_ng_by, ta_ng_ab, _ = _eval_tasks(bc, test_a, mode="auto", zero_gate=True)
        tr_ng_ok, _, tr_ng_by, _, _ = _eval_tasks(bc, train_tasks, mode="auto", zero_gate=True)

        print(f"  Train  [auto ПОСЛЕ    ]: {tr_ok:2d}/{tr_n} | 2h={tr_by['2hop'][0]}/10  1h={tr_by['1hop'][0]}/5  mr={tr_by['rule'][0]}/6")
        print(f"  Train  [gate=0 контр. ]: {tr_ng_ok:2d}/{tr_n} | 2h={tr_ng_by['2hop'][0]}/10  1h={tr_ng_by['1hop'][0]}/5  mr={tr_ng_by['rule'][0]}/6")
        print(f"  Test A [auto ПОСЛЕ    ]: {ta_ok:2d}/{ta_n} ({100*ta_ok/ta_n:.1f}%) | 2h={ta_by['2hop'][0]}/10  1h={ta_by['1hop'][0]}/5  mr={ta_by['rule'][0]}/6  abstain={ta_ab}")
        print(f"  Test A [gate=0 контр. ]: {ta_ng_ok:2d}/{ta_n} ({100*ta_ng_ok/ta_n:.1f}%) | 2h={ta_ng_by['2hop'][0]}/10  1h={ta_ng_by['1hop'][0]}/5  mr={ta_ng_by['rule'][0]}/6  abstain={ta_ng_ab}")

        b_ok, b_n, b_abs, b_ax, b_exp, b_rp = _eval_positional_via_auto(bc, test_b)
        print(f"  Test B (positional) ПОСЛЕ: {b_ok}/{b_n} | abstain={100*b_abs/b_n:.0f}% | axes={b_ax} | mode='positional'={b_exp}/{b_n}, read_position={b_rp}/{b_n}")
        print(f"  L5 stats: {bc.attend_stats()}")


def run_exp2():
    print("\n" + "=" * 76)
    print("ЗАМЕР 2: СХОДИМОСТЬ _att_sharp НА 100 ХОДАХ + КОНТРОЛЬ fixed sharp=3.0")
    print("=" * 76)
    bc, train_tasks, test_a, test_b = _make_world(seed=17, domain_context=True)

    mixed = list(train_tasks) + [(k, ch, tk) for (k, ch, _pos, tk) in test_b[:5]]
    rng = np.random.default_rng(101)
    stream = []
    while len(stream) < 100:
        for j in rng.permutation(len(mixed)):
            stream.append(mixed[int(j)])
            if len(stream) == 100:
                break

    traj, hits_learned, w1_learned = [], 0, []
    st0 = bc.attend_stats()
    traj.append((0, st0["sharpness"], tuple(round(float(x), 3) for x in bc._att_theta), st0["gate_norm"], st0["meta_plasticity"], st0["updates"]))

    for step, (kind, qk, tk) in enumerate(stream, 1):
        res = bc.attend(qk, area=WORD, mode="auto", top_k=5)
        if not res["abstain"] and res["weights"]:
            w1_learned.append(res["weights"][0][1])
            if res["weights"][0][0] == tk:
                hits_learned += 1
        if kind.startswith("pos"):
            got = (not res["abstain"]) and res["weights"] and (res["weights"][0][0] == tk)
            bc.attend_feedback(reward=(1.0 if got else -1.0), lr=0.25, gate_lr=0.20)
        else:
            bc.attend_feedback(target_key=tk, lr=0.25, gate_lr=0.20)
        st = bc.attend_stats()
        traj.append((step, st["sharpness"], tuple(round(float(x), 3) for x in bc._att_theta), st["gate_norm"], st["meta_plasticity"], st["updates"]))

    # Контроль: _att_sharp заморожен на 3.0
    bc_fix, train_f, test_af, test_bf = _make_world(seed=17, domain_context=True)
    mixed_f = list(train_f) + [(k, ch, tk) for (k, ch, _pos, tk) in test_bf[:5]]
    rng_f = np.random.default_rng(101)
    stream_f = []
    while len(stream_f) < 100:
        for j in rng_f.permutation(len(mixed_f)):
            stream_f.append(mixed_f[int(j)])
            if len(stream_f) == 100:
                break

    hits_fixed, w1_fixed = 0, []
    for step, (kind, qk, tk) in enumerate(stream_f, 1):
        res = bc_fix.attend(qk, area=WORD, mode="auto", sharpness=3.0, top_k=5)
        if not res["abstain"] and res["weights"]:
            w1_fixed.append(res["weights"][0][1])
            if res["weights"][0][0] == tk:
                hits_fixed += 1
        if kind.startswith("pos"):
            got = (not res["abstain"]) and res["weights"] and (res["weights"][0][0] == tk)
            bc_fix.attend_feedback(reward=(1.0 if got else -1.0), lr=0.25, gate_lr=0.20)
        else:
            bc_fix.attend_feedback(target_key=tk, lr=0.25, gate_lr=0.20)
        bc_fix._att_sharp = 3.0

    for t_mark in (0, 10, 25, 50, 75, 100):
        st = traj[t_mark]
        print(f"  t={st[0]:3d}: sharp={st[1]:.3f}  theta={st[2]}  ||gate||={st[3]:.4f}  meta={st[4]:.3f}  upd={st[5]}")

    sharps = [x[1] for x in traj]
    min_s, max_s = min(sharps), max(sharps)
    t_min, t_max = sharps.index(min_s), sharps.index(max_s)
    tail = sharps[50:]
    amp_tail = max(tail) - min(tail)
    slope_tail = sharps[-1] - sharps[50]
    if abs(slope_tail) < 0.08 and amp_tail < 0.15:
        trend = "плато"
    elif amp_tail >= 0.15 and abs(slope_tail) < amp_tail * 0.4:
        trend = f"осциллирует (амплитуда {amp_tail:.3f})"
    else:
        trend = "растёт" if slope_tail > 0 else "падает"

    print(f"\n  min sharp: {min_s:.3f} при t={t_min}")
    print(f"  max sharp: {max_s:.3f} при t={t_max}")
    print(f"  финальный тренд (t=50..100): {trend} (Δ={slope_tail:+.3f}, размах={amp_tail:.3f})")

    la_ok, la_n, _, _, _ = _eval_tasks(bc, test_a, mode="auto")
    fa_ok, fa_n, _, _, _ = _eval_tasks(bc_fix, test_af, mode="auto")
    print("\n  Контроль sharp (100 ходов онлайн):")
    print(f"    learned sharp: hits={hits_learned}/100  mean_w1={np.mean(w1_learned):.4f}  held-out Test A={la_ok}/{la_n}")
    print(f"    fixed   3.0  : hits={hits_fixed}/100  mean_w1={np.mean(w1_fixed):.4f}  held-out Test A={fa_ok}/{fa_n}")


if __name__ == "__main__":
    run_exp1()
    run_exp2()
