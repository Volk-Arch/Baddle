"""Причинная история вещей в 10D квазикристалле WaveCore (MA / ME / MK):
эволюция вида («щенок → взрослая собака»), перекрытие без саккады, сборка из частей."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from memory.field import BeliefCore, GRAIN_S, THING, WORD


def _roundtrip(bc: BeliefCore) -> BeliefCore:
    from house.bundle import _pack_binary, _unpack_binary
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "history.baddle"
        with path.open("wb") as f:
            _pack_binary({"soul": {"belief_core": bc.to_dict()}, "hearing": {"codes": {}}}, f)
        return BeliefCore.from_dict(_unpack_binary(path)["soul"]["belief_core"])


def _morph(u: np.ndarray, v: np.ndarray, steps: int = 9) -> list[np.ndarray]:
    """Плавный ортогональный поворот вектора вида u → v (сохраняя единичную норму)."""
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    out = []
    for alpha in np.linspace(0.0, 1.0, steps):
        w = (1.0 - alpha) * u + alpha * v
        out.append(w / np.linalg.norm(w))
    return out


def _show_arc(bc: BeliefCore, vecs: list[np.ndarray], word_wave=None, dt: float = 3 * GRAIN_S):
    t0 = bc.lived_to
    w_key = None
    if word_wave is not None:
        w_key = bc.input(WORD, word_wave, t0, t0 + len(vecs) * dt)
    for i, vec in enumerate(vecs):
        t = bc.lived_to
        bc.input(THING, bc.project(vec), t, t + dt, onset=i == 0)
        bc.live_to(t + dt)
    return w_key


def _sleep(bc: BeliefCore) -> BeliefCore:
    bc.wake_at(0, slept=28800)
    bc._sweep()
    return _roundtrip(bc)


class ThingHistoryTests(TestCase):
    def _orthogonal_stages(self, seed: int = 41, dim: int = 96):
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.standard_normal((dim, 6)))
        return [q[:, i] for i in range(6)]

    def test_puppy_to_adult_across_encounters_and_sleep(self):
        A, B, C, D, _E, _F = self._orthogonal_stages(41)
        rng = np.random.default_rng(101)
        voice = rng.uniform(0, 2 * np.pi, 2048)

        # 1) Полная причинная цепочка A→B (с именем) → сон → B→C (молча) → сон → C→D (молча) → сон.
        bc = BeliefCore(2048, k_bonds=32)
        bc._use_labels = False
        word = _show_arc(bc, _morph(A, B), word_wave=voice)
        bc = _sleep(bc)
        _show_arc(bc, _morph(B, C))
        bc = _sleep(bc)
        _show_arc(bc, _morph(C, D))
        bc = _sleep(bc)

        self.assertFalse(bool((bc.area == THING).any()))
        self.assertEqual(bc.now().name_for(bc.project(D))[::2], (word, True))

        # 2) Контроль: прямой скачок A→B к D без промежуточных стадий B→C→D не узнаёт D.
        direct = BeliefCore(2048, k_bonds=32)
        direct._use_labels = False
        _show_arc(direct, _morph(A, B), word_wave=voice)
        direct = _sleep(direct)
        self.assertEqual(direct.now().name_for(direct.project(D))[::2], (None, False))

        # 3) Контроль: нарушенный причинный порядок (C→D показана ДО B→C) не переносит имя на D.
        swapped = BeliefCore(2048, k_bonds=32)
        swapped._use_labels = False
        _show_arc(swapped, _morph(A, B), word_wave=voice)
        swapped = _sleep(swapped)
        _show_arc(swapped, _morph(C, D))
        swapped = _sleep(swapped)
        _show_arc(swapped, _morph(B, C))
        swapped = _sleep(swapped)
        self.assertEqual(swapped.now().name_for(swapped.project(D))[::2], (None, False))

    def test_long_single_fixation_evolution_bridges_orthogonal_endpoints(self):
        A, B, C, D, _E, _F = self._orthogonal_stages(53)
        rng = np.random.default_rng(202)
        voice = rng.uniform(0, 2 * np.pi, 2048)
        chain = _morph(A, B, 7) + _morph(B, C, 7)[1:] + _morph(C, D, 7)[1:]

        bc = BeliefCore(2048, k_bonds=32)
        bc._use_labels = False
        dt = 3 * GRAIN_S
        # Имя звучит ТОЛЬКО в начале (на стадии A), дальше длинная непрерывная эволюция A→B→C→D.
        word = bc.input(WORD, voice, 0.0, 5 * dt)
        for i, vec in enumerate(chain):
            t = bc.lived_to
            bc.input(THING, bc.project(vec), t, t + dt, onset=i == 0)
            bc.live_to(t + dt)
        bc = _sleep(bc)
        self.assertEqual(bc.now().name_for(bc.project(D))[::2], (word, True))

        # Контроль: резкая перестановка без плавного пути рвёт фиксацию и не даёт имени D.
        broken = BeliefCore(2048, k_bonds=32)
        broken._use_labels = False
        broken.input(WORD, voice, 0.0, 3 * dt)
        for i, vec in enumerate([A, A, A, D, D, D]):
            t = broken.lived_to
            broken.input(THING, broken.project(vec), t, t + dt, onset=i == 0)
            broken.live_to(t + dt)
        broken = _sleep(broken)
        self.assertEqual(broken.now().name_for(broken.project(D))[::2], (None, False))

    def test_passing_occluder_without_saccade_does_not_corrupt_or_steal_identity(self):
        A, B, X, _D, _E, _F = self._orthogonal_stages(67)
        rng = np.random.default_rng(303)
        voice = rng.uniform(0, 2 * np.pi, 2048)

        bc = BeliefCore(2048, k_bonds=32)
        bc._use_labels = False
        dt = 3 * GRAIN_S
        word = _show_arc(bc, _morph(A, B, 7), word_wave=voice, dt=dt)

        # Перед вещью проходит чужой объект X БЕЗ саккады (onset=False), затем возвращается B.
        for vec in [X, X, X, B, B, B]:
            t = bc.lived_to
            bc.input(THING, bc.project(vec), t, t + dt, onset=False)
            bc.live_to(t + dt)

        bc = _sleep(bc)
        self.assertEqual(bc.now().name_for(bc.project(B))[::2], (word, True))
        self.assertEqual(bc.now().name_for(bc.project(X))[::2], (None, False))

    def test_parts_seen_separately_with_core_assemble_together_for_first_time(self):
        core, p1, p2, p3, p4, _f = self._orthogonal_stages(89)
        rng = np.random.default_rng(404)
        voice = rng.uniform(0, 2 * np.pi, 2048)

        def mix(*vs):
            s = sum(vs)
            return s / np.linalg.norm(s)

        bc = BeliefCore(2048, k_bonds=32)
        bc._use_labels = False
        # Ядро названо в 1-й встрече; части p2, p3, p4 показаны позже с ядром молча.
        word = _show_arc(bc, _morph(core, mix(core, p1), 7), word_wave=voice)
        bc = _sleep(bc)
        for part in (p2, p3, p4):
            _show_arc(bc, _morph(core, mix(core, part), 7))
            bc = _sleep(bc)

        # Впервые все части (p1 + p2 + p3 + p4) показаны вместе БЕЗ ядра!
        assembled = mix(p1, p2, p3, p4)
        name, power, _same = bc.now().name_for(bc.project(assembled))
        self.assertEqual(name, word)
        self.assertGreater(power, 0.02)

        # Контроль: без встреч с p2, p3, p4 их комбинация не знает имени.
        only_one = BeliefCore(2048, k_bonds=32)
        only_one._use_labels = False
        _show_arc(only_one, _morph(core, mix(core, p1), 7), word_wave=voice)
        only_one = _sleep(only_one)
        self.assertIsNone(only_one.now().name_for(only_one.project(mix(p2, p3, p4)))[0])

    def test_retrospective_naming_adult_to_puppy_across_sleep(self):
        """Причинный порядок пишется вперёд (A → B → C → D), но читается в обе стороны:
        щенок A, подросток B и молодая C прожиты МОЛЧА через сны; имя даётся ТОЛЬКО взрослой собаке D.
        После сна и перезагрузки прежний щенок A (и B, C, D) узнаётся под этим именем — 3/3 сидов,
        тогда как несвязанный посторонний Y и разорванная история честно дают (None, False)."""
        for idx, seed in enumerate((41, 73, 137)):
            A, B, C, D, Y, _Z = self._orthogonal_stages(seed)
            rng = np.random.default_rng(500 + idx)
            voice = rng.uniform(0, 2 * np.pi, 2048)

            bc = BeliefCore(2048, k_bonds=32)
            bc._use_labels = False
            # A → B (молча!) → сон → B → C (молча!) → сон → C → D (имя ТОЛЬКО здесь!) → сон
            _show_arc(bc, _morph(A, B))
            bc = _sleep(bc)
            _show_arc(bc, _morph(B, C))
            bc = _sleep(bc)
            word = _show_arc(bc, _morph(C, D), word_wave=voice)
            bc = _sleep(bc)

            self.assertFalse(bool((bc.area == THING).any()))
            now = bc.now()
            for stage_name, vec in (("D", D), ("C", C), ("B", B), ("A", A)):
                self.assertEqual(
                    now.name_for(bc.project(vec))[::2],
                    (word, True),
                    f"seed={seed}: стадия {stage_name} не узнала позднее имя",
                )
            # Отрицательный контроль 1: посторонний Y (даже виденный в отдельной дуге без связи с D)
            self.assertEqual(now.name_for(bc.project(Y))[::2], (None, False))

        # Отрицательный контроль 2: A→B (молча) и отдельно C→D (с именем) БЕЗ связующего B→C → A безымянный!
        A, B, C, D, _Y, _Z = self._orthogonal_stages(41)
        voice = np.random.default_rng(601).uniform(0, 2 * np.pi, 2048)
        broken = BeliefCore(2048, k_bonds=32)
        broken._use_labels = False
        _show_arc(broken, _morph(A, B))
        broken = _sleep(broken)
        _show_arc(broken, _morph(C, D), word_wave=voice)
        broken = _sleep(broken)
        self.assertEqual(broken.now().name_for(broken.project(A))[::2], (None, False))
        self.assertEqual(broken.now().name_for(broken.project(B))[::2], (None, False))

    def test_causal_diamond_recovers_intermediate_stages_between_puppy_and_adult(self):
        """Причинный ромб `C[A] ∩ Cᵀ[D]` (Commit_Labs) выделяет промежуточные стадии B и C
        между щенком A и взрослой собакой D при нуле зрительных строк в ОЗУ — и пуст для
        обратного направления D → A или постороннего Y."""
        A, B, C, D, Y, _Z = self._orthogonal_stages(41)
        bc = BeliefCore(2048, k_bonds=32)
        bc._use_labels = False
        _show_arc(bc, _morph(A, B))
        bc = _sleep(bc)
        _show_arc(bc, _morph(B, C))
        bc = _sleep(bc)
        _show_arc(bc, _morph(C, D))
        bc = _sleep(bc)

        zB, zC = bc._cue(bc.project(B)), bc._cue(bc.project(C))
        diamond = bc.causal_diamond(bc.project(A), bc.project(D))
        self.assertTrue(diamond, "причинный ромб A ≺ z ≺ D должен найти промежуточные стадии")
        # Промежуточные волны ромба действительно резонируют с B и C!
        hit_b = max(float((d["wave"].conj() @ zB).real / bc.n) for d in diamond)
        hit_c = max(float((d["wave"].conj() @ zC).real / bc.n) for d in diamond)
        self.assertGreater(hit_b, 0.35, f"стадия B не попала в ромб: {hit_b:.3f}")
        self.assertGreater(hit_c, 0.35, f"стадия C не попала в ромб: {hit_c:.3f}")

        # Антисимметрия причинного порядка: ромб D → A и ромб A → Y пусты!
        self.assertEqual(bc.causal_diamond(bc.project(D), bc.project(A)), [])
        self.assertEqual(bc.causal_diamond(bc.project(A), bc.project(Y)), [])

    def test_multi_level_naming_superposition_survives_evolution_and_sleep(self):
        """Одна вещь одновременно принадлежит нескольким уровням иерархии имён
        («Шарик» ⊂ «собака»): оба имени накапливаются в суперпозиции без исключительного владения,
        проносятся вперёд через молчаливую эволюцию A → B → C → D и сны, и оба читаются в `names_for()`."""
        A, B, C, D, Y, _Z = self._orthogonal_stages(59)
        rng = np.random.default_rng(707)
        voice_name = rng.uniform(0, 2 * np.pi, 2048)   # «Шарик»
        voice_kind = rng.uniform(0, 2 * np.pi, 2048)   # «собака»

        bc = BeliefCore(2048, k_bonds=32)
        bc._use_labels = False
        dt = 3 * GRAIN_S
        vecs_ab = _morph(A, B, 9)
        t0 = bc.lived_to
        # Два слова звучат в ходе одной встречи со щенком (последовательно в одной фиксации!)
        w_name = bc.input(WORD, voice_name, t0, t0 + 4 * dt)
        w_kind = bc.input(WORD, voice_kind, t0 + 4 * dt, t0 + 9 * dt)
        for i, vec in enumerate(vecs_ab):
            t = bc.lived_to
            bc.input(THING, bc.project(vec), t, t + dt, onset=i == 0)
            bc.live_to(t + dt)
        bc = _sleep(bc)

        # Дальше эволюция B → C → D идёт МОЛЧА через сны!
        _show_arc(bc, _morph(B, C))
        bc = _sleep(bc)
        _show_arc(bc, _morph(C, D))
        bc = _sleep(bc)

        # Оба уровня иерархии («Шарик» и «собака») выжили на взрослой стадии D!
        confirmed_d = {wk for wk, _p, exact in bc.now().names_for(bc.project(D)) if exact}
        self.assertEqual(confirmed_d, {w_name, w_kind})
        # Посторонний Y по-прежнему не получает ни одного имени
        self.assertEqual(bc.now().names_for(bc.project(Y)), [])

    def test_standing_field_remembers_independent_mover_after_it_pauses(self):
        """Ретинотопный след независимого движения (`InnerEye.moving_trace`) остаётся горячим
        на месте агента, который подошёл и замер (не смешиваясь со статичным фоном), и тает со временем."""
        from house.runtime import Runtime
        rt = Runtime()
        law = {"fov_deg": 90.0}
        h, w = 96, 128
        rng = np.random.default_rng(19)
        bg = np.full((h, w, 3), 40, dtype=np.uint8)
        for y in range(4, h - 4, 16):
            bg[y:y + 2, 4:w - 4] = 85
        for x in range(4, w - 4, 16):
            bg[4:h - 4, x:x + 2] = 85
        patch = rng.integers(140, 245, size=(20, 20, 3), dtype=np.uint8)

        def render(ox: int | None):
            f = bg.copy()
            if ox is not None:
                f[38:58, ox:ox + 20] = patch
            return f

        def step_see(frame, dt: float):
            nonlocal sim_t
            sim_t += dt
            # Фиксируем взгляд, чтобы тестировать именно ретинотопный след стоячего поля без саккадического подавления.
            rt.see(frame, None, {"fov_deg": 90.0, "t": sim_t}, dt, defer_gaze=True)
            rt.live(dt)

        sim_t = 0.0
        # 1) Чистый статичный фон — след независимого движения строго нулевой
        for _ in range(4):
            step_see(render(None), 0.08)
        static_peak = float(rt.vision._inner.moving_trace().max())
        self.assertLess(static_peak, 0.05, f"на статичном фоне след должен быть ~0: {static_peak:.3f}")

        # 2) Агент подъезжает (x = 18 → 54), затем ЗАМИРАЕТ на 5 шагов (0.4 с)
        for ox in (18, 30, 42, 54):
            step_see(render(ox), 0.08)
        for _ in range(5):
            step_see(render(54), 0.08)
        paused_peak = float(rt.vision._inner.moving_trace().max())
        self.assertGreater(paused_peak, 0.15, f"замерший агент потерял след движения: {paused_peak:.3f}")

        # 3) Проходит 3 с в полном покое — след плавно тает по экспоненте TAU_S
        for _ in range(20):
            step_see(render(54), 0.15)
        decayed_peak = float(rt.vision._inner.moving_trace().max())
        self.assertLess(decayed_peak, paused_peak * 0.35, f"след не тает в покое: {decayed_peak:.3f} vs {paused_peak:.3f}")
