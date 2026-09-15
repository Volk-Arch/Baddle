"""Своё тело — нагрузка гранями дискомфорта.

Орган держит медленные шкалы покоя граней (у каждой своя — единицы разные) и отдаёт наружу тонус (`_feel`,
`_feel_load`) и слова о нём (`how_is_my_body`).
"""
from __future__ import annotations


class Vestibular:
    """Тело, каким его чувствует сам субстрат: перегрузка гранями."""

    # How each loaded grain sounds: what the body is doing, not an emotion — a load is not a feeling about anything.
    _BODY_WORDS = {
        "vest_lat": "меня ведёт вбок сильнее обычного",
        "vest_lon": "меня вдавливает в сиденье и бросает вперёд сильнее обычного",
    }

    # One tonic discomfort vector, many grains. Each grain keeps its own slow rest-scale (units differ), so excess is
    # judged against the body's typical load there — slowly, so a sustained load does not habituate away in seconds.
    _DISC_ADAPT = 0.003      # per-source rest-scale adaptation per loaded frame — minutes, not seconds

    def __init__(self, rt):
        self.rt = rt
        self._disc_scales: dict = {}     # шкалы покоя граней дискомфорта — первая проба грани и есть её шкала

    def _feel(self, source: str, raw: float) -> None:
        """One grain's raw load → its excess over the grain's slow rest-scale ∈ [0, 1], in `loop._disc_sources`.
        main_loop takes the max across grains and lowers the felt tone aux[0] by it while the load lasts."""
        raw = float(raw)
        scales = self._disc_scales
        scale = scales.get(source)
        if scale is None:
            scale = max(raw, 1e-6)                            # первая проба этой грани — её и берём шкалой
        if raw > 0.3 * scale:                                # adapt only while loaded — rest doesn't count
            scale = scale + (raw - scale) * self._DISC_ADAPT
        scales[source] = scale
        self.rt.loop._disc_sources[source] = float(min(1.0, max(0.0, (raw - scale) / scale)))   # excess over the typical ride ∈ [0,1]

    def _feel_load(self, g_lat: float, g_lon: float) -> None:
        """Two vestibular grains — the specific force the eye cannot see, fed from `depth_law` (`Wheel.live_frame`):
        lateral (a corner's sideways throw, yaw_rate·speed) answers the wheel, longitudinal (Δspeed/dt) the pedal.
        Kept apart so the consequences of steering and of the pedal stay distinguishable; the organ's max raises the
        tone from either."""
        self._feel("vest_lat", abs(float(g_lat)))    # the wheel's answer — cornering load
        self._feel("vest_lon", abs(float(g_lon)))    # the pedal's answer — surge and shove

    def how_is_my_body(self) -> list:
        """«Каково мне телом» — words for the grains carrying an excess, strongest first.

        The body needs its own channel: the state's valence carries the echo of the incoming message, and an organ
        with no channel gets filled by language with invented sensation. No magnitude words — the excess is already
        relative to each grain's rest-scale. Breath is not a grain: `bio_rhythm` is a projection of NE and GABA and
        would re-label arousal as bodily load."""
        srcs = self.rt.loop._disc_sources or {}
        hot = sorted(((float(v), k) for k, v in srcs.items() if float(v) > 0.0), reverse=True)
        if hot:
            return [self._BODY_WORDS[k] for _v, k in hot]
        # Quiet is an answer: silence is a hole language fills, «ровно» is content. Only once a grain has a
        # rest-scale — before that there is no bodily sense to report.
        return ["в теле ровно, нагрузки нет"] if self._disc_scales else []
