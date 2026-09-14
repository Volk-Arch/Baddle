"""СВОЁ ТЕЛО — НАГРУЗКА ГРАНЯМИ.

⊙ Перенесено из `api/runtime_sensors` как есть. Орган держит СВОЁ: медленные шкалы покоя граней
дискомфорта (у каждой грани своя — единицы разные). Наружу отдаёт тонус (`_feel`, `_feel_load`)
и слова о нём (`how_is_my_body`).
⊗ 09-15: с корой ушли ДВА его выхода, у которых не осталось поля: гул своего мотора в фонемный слот
(`hear_self_motion`, слышимая скорость) и «где низ» вектором в вестибулярный слот (`_feel_gravity`,
`adapters/vestibular.encode` — сам адаптер жив и ждёт потребителя).
"""
from __future__ import annotations


class Vestibular:
    """Тело, каким его чувствует сам субстрат: перегрузка гранями."""

    # How each grain of the discomfort organ SOUNDS when the body reports it. Not emotion words —
    # a load is not a feeling about anything, and naming it «тревога» would be the categorical
    # mislabel the project avoids. Each says what the BODY is doing.
    # ⊙ Вестибулярная грань РАЗДЕЛЕНА на две (08-05): у них разные причины — одна отвечает рулю,
    # другая педали, — и разные слова. Прежде обе приходили одним `hypot` и звучали как «мотает».
    _BODY_WORDS = {
        "vest_lat": "меня ведёт вбок сильнее обычного",
        "vest_lon": "меня вдавливает в сиденье и бросает вперёд сильнее обычного",
        # ⊗ «near» снят 08-27 вместе со скаляром близости: грань, о которой некому доложить, есть
        #   слово без органа. Вернётся вместе с полем проходимости, и уже КАРТОЙ.
    }

    # Discomfort organ — one TONIC vector, many grains (Igor 2026-07-22). Each source keeps its own
    # SLOW gomeostatic rest-scale: units differ (G in world-u, pressure ∈[0,1], nearness in depth-
    # spreads), so «избыток» is judged per-source against the body's typical load there — not
    # absolutely, and not against a fast window that would habituate a sustained load away in seconds.
    _DISC_ADAPT = 0.003      # per-source rest-scale adaptation per loaded frame — minutes, not seconds

    def __init__(self, rt):
        self.rt = rt
        self._disc_scales: dict = {}     # шкалы покоя граней дискомфорта — первая проба грани и есть её шкала

    def _feel(self, source: str, raw: float) -> None:
        """One grain of bodily load → the shared tonic discomfort vector. Its contribution is the
        excess of `raw` over this source's own slow rest-scale; main_loop takes the MAX across grains
        as the current load and biases aux[0] (the felt tone) down by it — held while the force acts,
        relaxed when it lifts. Rest / an ordinary ride sits at or under the scale → 0. This is the
        organ; the grains (vestibular…) just hand it a raw magnitude."""
        raw = float(raw)
        scales = self._disc_scales
        scale = scales.get(source)
        if scale is None:
            scale = max(raw, 1e-6)                            # первая проба этой грани — её и берём шкалой
        if raw > 0.3 * scale:                                # adapt only while LOADED — rest doesn't count
            scale = scale + (raw - scale) * self._DISC_ADAPT
        scales[source] = scale
        self.rt.loop._disc_sources[source] = float(min(1.0, max(0.0, (raw - scale) / scale)))   # excess over the typical ride ∈ [0,1]

    def _feel_load(self, g_lat: float, g_lon: float) -> None:
        """VESTIBULAR grains (Igor 2026-07-21) — the specific force the eye can't see, and there are
        TWO of them because they are consequences of DIFFERENT acts: lateral (a corner's sideways
        throw, yaw_rate·speed) answers the WHEEL, longitudinal (Δspeed/dt) answers the PEDAL.
        CARLA feeds them from its IMU; a record from its poses.

        ⊗⊗⊗⊗ THEY USED TO ARRIVE AS ONE NUMBER — `hypot(g_lat, g_lon)` — so «thrown sideways in a
        bend» and «pressed into the seat under power» were literally indistinguishable to the
        substrate, and every consequence of steering was summed with every consequence of the pedal
        before anything could read either. Igor 08-05: «моторный слот нажатия на педаль и руление —
        это непрямое действие с обратной связью». The feedback was arriving and was destroyed in the
        first line that touched it. Nothing needed building: the discomfort organ is grain-wise BY
        DESIGN — each source carries its own slow rest-scale precisely because units and typical
        loads differ — so splitting is using the organ as written, not adding a mechanism.
        ⊙ Measured the same day: `corr(throttle, g_lon) = +0.708` while the visual zoom the outcome
        is currently inferred from gives −0.301. The body knows the world's answer to the pedal, and
        knows it better than sight.
        ⊙ The magnitude is NOT lost: the organ takes the MAX across grains, so a load on either axis
        raises the tone exactly as before — what changes is that they can now be told apart."""
        self._feel("vest_lat", abs(float(g_lat)))    # the WHEEL's answer — cornering load
        self._feel("vest_lon", abs(float(g_lon)))    # the PEDAL's answer — surge and shove

    def how_is_my_body(self) -> list:
        """«Каково мне телом» — the tonic discomfort organ, finally audible.

        The organ was built and worked and could not be heard. Measured: with the rest-scale
        calibrated on ordinary driving, a sustained hard corner drives the load to a real excess
        and `aux[0]` from +0.06 to **−0.94** — and asked outright «как ты себя чувствуешь», the
        substrate answered «как обычно, ничего особенного». The body was screaming into a channel
        that did not exist.

        ⊙ And the only indirect path — the state's valence — carries the affect the incoming MESSAGE re-evoked,
        so on the very turn someone asks, the question's own echo overwrites the body's tone. A body needs its
        own channel.

        ⚠ What this silence COST is the second half of the finding: asked at rest, the substrate
        invented a body — «дыхание ровное, тело лёгкое» — and the invention re-entered as its own
        teacher («это озвучил мой язык»), so it came back verbatim next turn. An organ with no
        channel is not neutral: language fills the hole and then learns the filling.

        Reports the grains carrying an EXCESS, strongest first. No magnitude words and no bar —
        the vector already IS «сверх обычного для этого источника» (`_feel` judges each grain
        against its own slow rest-scale), so the presence of excess is the whole statement.

        ⊗ BREATH IS NOT A GRAIN HERE, and the reason is worth keeping because it looked like the
        obvious next one. `bio_rhythm` is real (7/min calm-deep … 18 aroused, and it sets the
        frequency of the body's own oscillator) — so «дыхание ровное» was never an invention, it
        was a GUESS that happened to land. But it reads ONLY `chem[2]` (NE) and `chem[4]` (GABA):
        it carries zero information the affect channel does not already have. Feeding it to
        `_feel` would not add a sense, it would RE-LABEL arousal as bodily load — and being
        breathless from your own excitement is not a load you did not order, which is what this
        organ means. ⊙ It becomes a real interoceptive grain only with a physical breath sensor, which
        this body does not have.
        ⊘ Nor as a RATE in the prompt: raw parameters are state narration, which this gateway
        deliberately dropped long ago (state shapes the reply through the sampling optics, never
        as text), and no body perceives its breathing as a number (Igor 2026-07-23)."""
        srcs = self.rt.loop._disc_sources or {}
        hot = sorted(((float(v), k) for k, v in srcs.items() if float(v) > 0.0), reverse=True)
        if hot:
            return [self._BODY_WORDS[k] for _v, k in hot]
        # ⊙ QUIET IS AN ANSWER, and saying so is not the same as saying nothing. Measured: with the
        # block absent at rest, «что ты сейчас чувствуешь» drew invented sensation — «как будто в
        # носу лежит пыль», and there is no nose. Silence and «nothing to report» are different
        # messages to a language organ: the first is a hole it fills, the second is content.
        # ⚠ Only once the body has actually been felt. A substrate whose grains have no rest-scale
        # yet has no bodily sense at all, and «ровно» would be a claim it cannot make.
        return ["в теле ровно, нагрузки нет"] if self._disc_scales else []
