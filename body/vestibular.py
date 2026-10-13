"""Своё тело — грани дискомфорта: избыток нагрузки над своей обычной по оси (привыкание к прожитому).
Наружу — нагрузка тону (`MainLoop.strain`) и слова.
"""
from __future__ import annotations


class Vestibular:
    # что тело делает, не переживание
    _BODY_WORDS = {
        "vest_lat": "меня ведёт вбок сильнее обычного",
        "vest_lon": "меня вдавливает в сиденье и бросает вперёд сильнее обычного",
    }

    def __init__(self):
        from house.laws import BODY_WINDOW_S, Lived
        self._load = {"lat": Lived(BODY_WINDOW_S), "lon": Lived(BODY_WINDOW_S)}   # обычная нагрузка по оси, м/с²

    def moment(self, g_lat: float, g_lon: float, t: float) -> dict:
        """Две грани удельной силы, которой глаз не видит (закон источника): боковая — руль, продольная — педаль, врозь, на
        часах тела `t`. Избыток — над медианой прожитого за минуты, до входа этого тика; не прожито — «слишком» не бывает.
        → {vest_lat, vest_lon}: избыток 0…1."""
        out = {}
        for axis, g in (("lat", abs(float(g_lat))), ("lon", abs(float(g_lon)))):   # бросок поворота · рывок и толчок
            c = self._load[axis].center()
            out["vest_" + axis] = 0.0 if c is None else float(min(1.0, max(0.0, (g - c) / max(c, 1e-6))))
            self._load[axis].add(g, t)
        return out

    def how_is_my_body(self, strained: dict) -> list:
        """«Каково мне телом» по нагрузке, как её держит тон (`MainLoop.strained`) → слова граней с избытком, громкая первой;
        без своего канала язык выдумает ощущение."""
        hot = sorted(((float(v), k) for k, v in strained.items() if float(v) > 0.0), reverse=True)
        if hot:
            return [self._BODY_WORDS[k] for _v, k in hot]
        # молчание — дыра для языка, «ровно» — содержание; лишь когда нагрузка прожита
        return ["в теле ровно, нагрузки нет"] if self._load["lat"].lived or self._load["lon"].lived else []
