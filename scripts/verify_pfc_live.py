"""Живая сквозная проверка префронтальной коры (PFC) в WaveCore 10D:
  1. Ролевой binding (субъект ≠ объект): «кот ловит лиса» vs «лиса ловит кот».
  2. Абстрактные правила 2-го этажа (`MR`): обобщение на новое ортогональное слово через общий контекст.
  3. Целеудержание (`H_goal`) + многошаговый вывод (`goal_plan`) в ветвящемся графе.
  4. Персистентность `MR` через `to_dict()` / `from_dict()` и живой гейт `H_goal` в `live_to()`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from memory.core import WORD  # noqa: E402
from memory.field import BeliefCore  # noqa: E402


def _feed(bc: BeliefCore, vocab: dict, words: list[str], t0: float) -> tuple[str, float]:
    t = t0
    for w in words:
        bc.input(WORD, vocab[w], t, t + 0.30, label=w)
        bc.live_to(t + 0.36)
        t += 0.36
    ck = bc.wrap(1)
    bc.live_to(t + 0.15)
    return ck, t + 0.15


def main() -> int:
    bc = BeliefCore(seed=42)
    rng = np.random.default_rng(123)
    words_all = [
        "кот", "лиса", "ловит", "мышь", "сыр",
        "волк", "заяц", "олень", "рысь", "камень",
        "лес", "бежит", "тропа", "живой", "холодный",
        "берег", "лодка", "пролив", "маяк", "болото", "тупик",
    ]
    vocab = {w: rng.uniform(0.0, 2.0 * np.pi, bc.n) for w in words_all}

    # 1) Ролевой binding
    c1, t = _feed(bc, vocab, ["кот", "ловит", "лиса"], 0.0)
    bc.live_to(t + 3.0)
    t += 3.0
    c2, t = _feed(bc, vocab, ["лиса", "ловит", "кот"], t)
    assert c1 != c2, f"Ожидались разные чанки при перестановке ролей, получили {c1} == {c2}"
    r1, r2 = bc._row[c1], bc._row[c2]
    cos_roles = float(torch.real(bc.Z[r1].conj() @ bc.Z[r2]).item()) / bc.n
    rep1 = [bc._labels.get(bc._key_at[i], "?") for i in bc.replay_echo(r1)]
    rep2 = [bc._labels.get(bc._key_at[i], "?") for i in bc.replay_echo(r2)]
    assert rep1 == ["кот", "ловит", "лиса"], f"Неверный порядок c1: {rep1}"
    assert rep2 == ["лиса", "ловит", "кот"], f"Неверный порядок c2: {rep2}"
    k_by_lbl = {v: k for k, v in bc._labels.items()}
    q1 = bc.role_signature([k_by_lbl["кот"], k_by_lbl["ловит"], k_by_lbl["лиса"]])
    q2 = bc.role_signature([k_by_lbl["лиса"], k_by_lbl["ловит"], k_by_lbl["кот"]])
    top_q1 = bc.surfaced(q1, 1)
    top_q2 = bc.surfaced(q2, 1)
    assert top_q1 and top_q1[0][0] == c1, f"Ролевой запрос 1 вернул {top_q1}, ожидалось {c1}"
    assert top_q2 and top_q2[0][0] == c2, f"Ролевой запрос 2 вернул {top_q2}, ожидалось {c2}"
    print(f"1) Ролевой binding PASS: {c1} {rep1} != {c2} {rep2} | cos={cos_roles:.3f} | top1(q1)={top_q1[0][0]}, top1(q2)={top_q2[0][0]}")

    # 2) Абстрактные правила 2-го этажа (MR) на ортогональных словах
    bc.live_to(t + 3.0)
    t += 3.0
    for animal in ("волк", "заяц", "олень", "рысь"):
        for ctx_w in ("лес", "бежит", "тропа"):
            _, t = _feed(bc, vocab, [animal, ctx_w], t)
            bc.live_to(t + 1.5)
            t += 1.5
    _, t = _feed(bc, vocab, ["камень", "холодный"], t)
    bc.live_to(t + 1.5)
    t += 1.5
    k_alive = bc.input(WORD, vocab["живой"], t, t + 0.30, label="живой")
    bc.live_to(t + 1.5)
    t += 1.5
    k_by_lbl = {v: k for k, v in bc._labels.items()}
    bc.bind_rule([k_by_lbl["волк"], k_by_lbl["заяц"], k_by_lbl["олень"]], k_alive)
    cos_orth = float(torch.real(bc.Z[bc._row[k_by_lbl["рысь"]]].conj() @ bc.Z[bc._row[k_by_lbl["волк"]]]).item()) / bc.n
    inf_lynx = [(bc._labels.get(k, k), round(v, 3)) for k, v in bc.infer_rule(k_by_lbl["рысь"])]
    inf_stone = [(bc._labels.get(k, k), round(v, 3)) for k, v in bc.infer_rule(k_by_lbl["камень"])]
    assert inf_lynx and inf_lynx[0][0] == "живой", f"Новое слово 'рысь' не вывело правило 'живой': {inf_lynx}"
    assert not inf_stone or inf_stone[0][0] != "живой", f"Контрольное слово 'камень' ложно сработало: {inf_stone}"
    conf_lynx = bc.infer_rule_confident(k_by_lbl["рысь"], threshold=0.5)
    conf_stone = bc.infer_rule_confident(k_by_lbl["камень"], threshold=0.5)
    assert not conf_lynx["abstain"] and bc._labels.get(conf_lynx["answer"]) == "живой", f"Видность для 'рысь': {conf_lynx}"
    assert conf_stone["abstain"] and conf_stone["answer"] is None, f"Контроль 'камень' должен дать abstain: {conf_stone}"
    print(f"2) Абстрактное правило MR PASS: cos(рысь,волк)={cos_orth:.4f} → infer(рысь)={inf_lynx[:2]} "
          f"(vis={conf_lynx['confidence']:.3f}) | infer(камень)=abstain:{conf_stone['abstain']}")

    # 3) Целеудержание (H_goal) + многошаговый вывод
    bc.live_to(t + 3.0)
    t += 3.0
    for _ in range(3):
        _, t = _feed(bc, vocab, ["берег", "болото", "тупик"], t)
        bc.live_to(t + 1.5)
        t += 1.5
    for _ in range(2):
        _, t = _feed(bc, vocab, ["берег", "лодка", "пролив", "маяк"], t)
        bc.live_to(t + 1.5)
        t += 1.5
    k_by_lbl = {v: k for k, v in bc._labels.items()}
    plan = bc.goal_plan(k_by_lbl["берег"], k_by_lbl["маяк"], max_hops=6)
    path_lbl = [bc._labels.get(k, k) for k in plan["path"]]
    assert plan["reached"], f"Цель не достигнута: {path_lbl}"
    assert path_lbl[0] == "берег" and path_lbl[-1] == "маяк", f"Неверный путь: {path_lbl}"
    assert "болото" not in path_lbl, f"Свернул в ложную ветку: {path_lbl}"
    assert plan["goal_held_during"] and plan["goal_cleared"], f"Нарушен цикл H_goal: {plan}"
    assert plan["min_visibility"] > 0.0, f"Ожидалась положительная видность шагов: {plan}"
    # Мост между двумя мыслями (пересечение облака следствий A и облака причин B без обхода графа!)
    br = [(bc._labels.get(k, k), s) for k, s in bc.bridge(k_by_lbl["берег"], k_by_lbl["маяк"], directed=True)]
    assert br and br[0][0] in ("лодка", "пролив"), f"Мост берег..маяк не нашёл пролив/лодку: {br}"
    assert not any(w == "болото" for w, _ in br[:1]), f"Мост попал в тупиковое болото: {br}"
    print(f"3) Целеудержание H_goal + 2-hop goal_plan + bridge PASS: {' → '.join(path_lbl)} | min_vis={plan['min_visibility']:.3f} | bridge={br[:2]} | cleared={plan['goal_cleared']}")

    # 4) Персистентность MR + живой гейт H_goal
    bc2 = BeliefCore.from_dict(bc.to_dict())
    inf_lynx2 = [(bc2._labels.get(k, k), round(v, 3)) for k, v in bc2.infer_rule(k_by_lbl["рысь"])]
    assert inf_lynx2 and inf_lynx2[0][0] == "живой", f"MR не пережило reload: {inf_lynx2}"
    bc2.wake_at(100.0)
    assert bc2.set_goal(k_by_lbl["маяк"])
    bc2.live_to(100.6)
    assert bc2._goal_active, "Цель погасла раньше достижения!"
    bc2.input(WORD, vocab["маяк"], 100.6, 101.0, key=k_by_lbl["маяк"])
    bc2.live_to(101.0)
    assert not bc2._goal_active, "Цель не погасла после достижения!"
    print(f"4) Персистентность MR и живой гейт H_goal PASS: reload={inf_lynx2[:1]}, H_goal авто-сброшен")

    # 5) 2-hop транзитивность в Now.after(steps=2) + Дежавю (экономия при переучивании из глубоких слоёв MK[1..4])
    after2 = [(bc._labels.get(k, k), round(v, 3)) for k, v in bc.now().after(k_by_lbl["берег"], WORD, steps=2)]
    assert after2 and any(w in ("пролив", "маяк", "тупик") for w, _ in after2), f"2-hop after() не сработал: {after2}"

    # Проверка дежавю: пишем сборку в MK[0], спим 8ч (переток в глубокие MK[1..4]), освобождаем из живого списка
    # и снова рекрутируем ту же волну — _recruit должен сразу поймать дежавю (tag = 0.0)!
    bc_dv = BeliefCore(seed=77)
    ph_old = rng.uniform(0.0, 2.0 * np.pi, bc_dv.n)
    ph_new = rng.uniform(0.0, 2.0 * np.pi, bc_dv.n)
    k_old = bc_dv.input(WORD, ph_old, 0.0, 0.30, label="забытый_факт")
    bc_dv.live_to(0.60)
    bc_dv.wake_at(1.0, slept=8.0 * 3600.0)
    bc_dv._release([bc_dv._r(k_old)])
    assert k_old not in bc_dv, "Старая сборка должна быть выгружена из живых строк"
    fam_old = bc_dv.familiarity(ph_old)
    fam_new = bc_dv.familiarity(ph_new)
    assert fam_old["deja_vu"] and fam_old["z_score"] >= 4.0, f"Дежавю не сработало на забытой волне: {fam_old}"
    assert not fam_new["deja_vu"], f"Ложное дежавю на новой волне: {fam_new}"
    k_re = bc_dv._recruit("слово:", ph_old)
    k_fr = bc_dv._recruit("слово:", ph_new)
    assert float(bc_dv.tag[bc_dv._r(k_re)]) == 0.0, "Забытая волна с дежавю должна сразу захватываться (tag=0)"
    assert float(bc_dv.tag[bc_dv._r(k_fr)]) == 1.0, "Новая волна должна оставаться лабильной (tag=1)"
    print(f"5) 2-hop after() + Дежавю MK[1..4] PASS: after2={after2[:3]} | deja_vu z={fam_old['z_score']:.1f} vs new z={fam_new['z_score']:.2f}")

    # 6) Copy-задача (read_position) + Wave-LCA Attention без softmax (attend: взвешенное смешивание + направленность + отказ)
    w_pos0, s_p0, v_p0 = bc.read_position(c1, 0)
    w_pos2, s_p2, v_p2 = bc.read_position(c1, 2)
    assert bc._labels.get(w_pos0) == "кот" and bc._labels.get(w_pos2) == "лиса", f"read_position сбился: {w_pos0}, {w_pos2}"
    w_pos0_b, _, _ = bc.read_position(c2, 0)
    w_pos2_b, _, _ = bc.read_position(c2, 2)
    assert bc._labels.get(w_pos0_b) == "лиса" and bc._labels.get(w_pos2_b) == "кот", f"read_position c2 сбился: {w_pos0_b}, {w_pos2_b}"

    att_caus = bc.attend(bc.Z[bc._row[k_by_lbl["берег"]]], area=WORD, mode="causal", sharpness=3.0)
    att_lbls = [(bc._labels.get(k, k), w) for k, w in att_caus["weights"]]
    assert not att_caus["abstain"] and att_lbls, f"attend(берег) не нашёл следствий: {att_caus}"
    assert any(w in ("болото", "лодка") for w, _ in att_lbls[:3]), f"attend(берег) промахнулся: {att_lbls}"
    assert abs(sum(w for _, w in att_caus["weights"]) - 1.0) < 0.05, f"Веса attend не нормированы: {att_caus['weights']}"
    # Проверка отказа (abstain) на абсолютно незнакомой шумовой волне!
    noise_cue = rng.uniform(0.0, 2.0 * np.pi, bc.n)
    att_ood = bc.attend(noise_cue, area=WORD, mode="causal", abstain_threshold=0.05)
    assert att_ood["abstain"] and att_ood["weights"] == [], f"attend должен отказать на шуме: {att_ood}"
    # Проверка 2-шагового смешивания: полученная смесь `att_caus["wave"]` сама подаётся на следующий шаг `attend`!
    att_hop2 = bc.attend(att_caus["wave"], area=WORD, mode="causal", sharpness=3.0)
    hop2_lbls = [(bc._labels.get(k, k), w) for k, w in att_hop2["weights"]]
    assert not att_hop2["abstain"] and any(w in ("тупик", "пролив") for w, _ in hop2_lbls[:3]), f"2-hop attend сбился: {hop2_lbls}"
    print(f"6) Copy read_position + Wave-LCA Attention PASS: c1[0,2]=({bc._labels[w_pos0]},{bc._labels[w_pos2]}) | "
          f"attend(берег)={att_lbls[:2]} → hop2={hop2_lbls[:2]} | OOD abstain={att_ood['abstain']}")

    # 7) 5-й уровень обучения: обучаемые веса осей attend(mode="auto") + 3-факторный RPE-гейт + мета-пластичность
    # Смешанная задача: 2-hop цепочки + 1-hop связи + правила MR — ни один фиксированный mode не берёт всё!
    l5_tasks = [
        (k_by_lbl["берег"], k_by_lbl["тупик"]),    # 2-hop (ME²): берег → болото → тупик (сильнейшая 2-hop ветка)
        (k_by_lbl["рысь"], k_by_lbl["живой"]),     # правило MR (обобщение на новое слово!)
        (k_by_lbl["лодка"], k_by_lbl["пролив"]),   # 1-hop (ME): лодка → пролив
    ]
    l5_before = sum(
        1 for qk, tk in l5_tasks
        if (r := bc.attend(qk, area=WORD, mode="auto", top_k=3))
        and not r["abstain"] and r["weights"] and r["weights"][0][0] == tk
    )
    for _ in range(4):
        for qk, tk in l5_tasks:
            bc.attend(qk, area=WORD, mode="auto", top_k=3)
            bc.attend_feedback(target_key=tk, lr=0.45, gate_lr=0.60)
    l5_after = sum(
        1 for qk, tk in l5_tasks
        if (r := bc.attend(qk, area=WORD, mode="auto", top_k=3))
        and not r["abstain"] and r["weights"] and r["weights"][0][0] == tk
    )
    assert l5_after == len(l5_tasks), f"5-й уровень attend(mode='auto') не выучил смешанные оси: {l5_after}/{len(l5_tasks)}"
    # Персистентность 5-го уровня через to_dict/from_dict
    bc_l5 = BeliefCore.from_dict(bc.to_dict())
    l5_reload = sum(
        1 for qk, tk in l5_tasks
        if (r := bc_l5.attend(qk, area=WORD, mode="auto", top_k=3))
        and not r["abstain"] and r["weights"] and r["weights"][0][0] == tk
    )
    assert l5_reload == l5_after, f"5-й уровень не пережил reload: {l5_reload} != {l5_after}"
    st_l5 = bc_l5.attend_stats()
    assert st_l5["updates"] >= 12 and st_l5["gate_norm"] > 0.0, f"Некорректная статистика 5-го уровня: {st_l5}"
    print(f"7) 5-й уровень обучения attend(mode='auto') PASS: {l5_before}/{len(l5_tasks)} → {l5_after}/{len(l5_tasks)} (reload={l5_reload}/{len(l5_tasks)}) | "
          f"axes={st_l5['global_axis_weights']} | meta={st_l5['meta_plasticity']}")

    print("\nВСЕ 7/7 ПРОВЕРКИ ПРЕФРОНТАЛЬНОЙ КОРЫ, ATTENTION И 5-ГО УРОВНЯ ОБУЧЕНИЯ ПРОШЛИ!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
