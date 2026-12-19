"""Гиппокамп — индекс прожитого (Teyler & DiScenna 1986) и БЫСТРАЯ ПАМЯТЬ рядом с медленной корой (дополняющие системы —
McClelland, McNaughton & O'Reilly 1995). Эпизод речи — целое среды. Звучание хранит MC, совместный отклик
читает `speech.meaning.resonance`. Гиппокамп держит голоса источников и очередь ночного закрепления.
Эпизод ВЕЩИ — неузнанный
корой вид: днём он строения не рождает и падает из коры эпизодом (`BeliefCore.episodes`: волна ⊕ ход ракурса ⊕ клетка места; L12); КАЖДУЮ
НОЧЬ гиппокамп проигрывает свои эпизоды коре (реплей — Wilson & McNaughton 1994) ПО МЕСТАМ — эпизоды одной клетки подряд,
клетки в порядке первой встречи (сборка места реактивирует встреченное в нём — Ólafsdóttir, Bush & Barry 2018), — эпизод
за миг, тем же входом, что днём мир, с клеткой места рядом, — и кора учится строению со скоростью сна: вещь рождается из
повтора, сегодняшнего или прежних ночей (повтор через дни лежит в одной клетке подряд). Темп — дня, не сжатый: окна следа —
законы в секундах, и проигрыш эпизод за зерно размазывал контекст места по десяткам эпизодов (⊗ 10-27). Эпизод уходит, когда стал корой (его припомнили — впитан — или его
след захвачен повтором) или когда прожил сном время однократной записи в последней ступени лестницы синапса (~3 сут)."""
from __future__ import annotations

from house.laws import MOMENT_S
from memory.core import LADDER, TAU_PTP_S
from memory.field import PLACE, THING

#: сколько эпизод ждёт повтора, с сна — время последней ступени лестницы синапса (ступень ×8 медленнее; `memory.core`)
KEEP_S = 8.0 ** (LADDER - 1) * TAU_PTP_S


class Hippocampus:
    """Голоса эпизодов одного дома и очередь ночного закрепления услышанных фраз."""

    def __init__(self):
        self._voices: dict = {}
        self._pending: dict[str, None] = {}

    def lay(self, whole: str, voice: str | None = None) -> str:
        """Индекс эпизода существует и без имени голоса. Известные голоса накапливаются."""
        k = str(whole)
        sources = self._voices.setdefault(k, frozenset())
        if voice is not None:
            self._voices[k] = sources | {str(voice)}
        self._pending[k] = None
        return k

    def sentences(self, bc):
        """Живые эпизоды с их источниками в порядке встречи."""
        return (k for k in self._voices if k in bc)

    def replay_speech(self, bc, slept: float) -> int:
        """Однократно связать услышанные слова с целым перед переносом MA по лестнице."""
        if slept <= 0:
            return 0
        count = 0
        for key in self._pending:
            if key not in bc:
                continue
            r = bc._r(key)
            parts = bc.replay_echo(r)
            if not parts:
                continue
            cue = bc._cue(bc.Z[parts].sum(0))
            # В общий опыт входит лишь то, чего ещё нет в подсказке.
            delta = bc._residual(cue, bc.Z[r])
            bc._bond_write_both(bc.MA[0], bc._MA_tot, cue, delta)
            bc._mass_acc += float(delta.norm()) * bc.x_min
            count += 1
        bc._mk_bg_cache = None
        self._pending.clear()
        return count

    def voices(self, whole) -> frozenset:
        """Голоса эпизода; не эпизод — пусто."""
        k = str(whole)
        return self._voices[k] if k in self._voices else frozenset()

    def replay(self, bc, slept: float) -> int:
        """НОЧЬ длиной `slept` с: эпизоды (`bc.episodes`) проигрываются коре по местам — эпизоды одной клетки подряд, клетки
        в порядке первой встречи, — эпизод за миг: вид входом вещи, клетка места, где тело его держало, рядом (её нет — один
        вид); кора живёт их своим законом (`BeliefCore.live_to`; L12: эпизод, не узнанный строением коры, захватывает
        лабильный след, что его впитал). Остаётся эпизод, что корой не стал (его не припомнили, его след не захвачен) и ещё
        ждёт повтора (`KEEP_S`). Под замком ядра. → эпизодов проиграно."""
        eps, bc.episodes = bc.episodes, []
        first = {}
        for i, ep in enumerate(eps):
            first.setdefault(ep.place, i)
        eps.sort(key=lambda ep: first[ep.place])
        t, kids, known = bc.lived_to, [], []
        for ep in eps:
            kid = bc.input(THING, ep.phases, t, t + MOMENT_S, replay=True)
            kids.append(kid)
            if ep.trace is not None:
                # Восстановить исходную выдержку. Время сна к ней не прибавляется.
                duration, modes = ep.trace
                bc._views[bc._r(kid)] = duration, modes.to(bc.Z.device)
            if ep.place is not None and ep.place in bc:
                bc.input(PLACE, None, t, t + MOMENT_S, key=ep.place, replay=True)
            t += MOMENT_S
            bc.live_to(t)
            known.append(bc.now().explained(kid)[1] >= 1.0)
        now = bc.now()
        for ep, kid, k in zip(eps, kids, known):
            taken = now.key(kid) is not None and not now.labile(kid)
            if not (k or taken) and ep.age + slept < KEEP_S:
                bc.episodes.append(ep._replace(age=ep.age + slept))
        return len(eps)

    def __contains__(self, whole) -> bool:
        return str(whole) in self._voices

    def __len__(self) -> int:
        return len(self._voices)

    def clear(self) -> None:
        self._voices = {}
        self._pending.clear()

    def to_dict(self, alive) -> dict:
        """Голоса эпизодов, чьи целые живы в среде `alive` (эпизоды вещей до ночи — в связке среды)."""
        return {"voices": {k: sorted(v) for k, v in self._voices.items() if k in alive},
                "pending": [k for k in self._pending if k in alive]}

    @classmethod
    def from_dict(cls, d: dict) -> "Hippocampus":
        inst = cls()
        inst._voices = {str(k): frozenset(str(v) for v in vs) for k, vs in d["voices"].items()}
        inst._pending = dict.fromkeys(d.get("pending", inst._voices))
        return inst
