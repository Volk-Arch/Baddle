"""Persistence I/O primitives — paths, bundle version, runtime-config read/write.

A leaf module (stdlib only): runtime.py and runtime_persistence.py both import it without a cycle.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

# One bundled JSON file, `data/v2/baddle.json` at repo root (gitignored); override: BADDLE_DATA_PATH or
# Runtime(data_path=).
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_PATH = _REPO_ROOT / "data" / "v2" / "baddle.json"
# Runtime config — the LLM settings the user chose, kept apart from the bundle (app settings, not lived state).
# Precedence at boot: config file > ENV var > built-in default; an explicit `llm_config` skips the file.
_RUNTIME_CONFIG_PATH = _REPO_ROOT / "data" / "v2" / "runtime_config.json"
BUNDLE_VERSION = "baddle-v5.9"   # связку другой версии загрузка отказывает вслух (`ValueError`); v3.1 — ответ тела на тягу живёт у мышц (`Muscle`: руки · ноги · шея), у вещей — объектные файлы ⊕ знакомость по словам вместо альбома видов; v3.5 — посул вида сулит поворот на горизонте рук, а не ног; v3.6 — ноги читают тот же вид на своём горизонте (связь у мышцы ног); v3.7 — связь полосы (ближняя земля взгляда) у мозжечка; v3.8 — связь полосы — читатель положения (прямой взгляд учится нулём); v3.9 — голова — тело: мышца наклона у мозжечка; v4.0 — связи ③ посула и ⑥ ожидания нагрузки у мышцы порознь (`Assoc`, размер посула забывает), мышца кивка, полоса — связь, не мышца; v4.1 — ответ мышцы — прямая с порогом (`bias`); v4.2 — полосы нет (руки — элементарные реакции, тело — векторы); v4.3 — учиться только ошибкой: форма ответа звена двух
# сторон (степень), линии дороги у мозжечка (уставка центровки), нормы — мира; v4.4 — руки — прямо ⊕ акты: порог акта и
# доля возврата колеса у мозжечка, степени ответа нет; v4.5 — доли возврата колеса нет: акт рук знает копию команды; v4.6 — тяга рук углом обхода (норма тяги в радианах), посула рук нет, порог акта — место медианой; v4.7 — посул ног сулит нагрузку (м/с²), контекст нагрузки головы — поворот копии команды, квадратов в теле нет; v4.8 — линии дороги читает тонкий путь глаза (уставка центровки — в его мере); v4.9 — поток сцены — близость земли поля, взвешенная сетчаткой (норма потока — в его мере), посул ног читает вид, удержанный за миг; v5.0 — акт рук — удерживаемая ступень, событие — свидетельство сверх края обычного свидетельства (своя норма у мозжечка); v5.1 — прямо вдоль дороги — аттрактор рук (дуга дороги), акт — только манёвр: норм акта (обычной ошибки и свидетельства) у мозжечка нет; v5.2 — сетчатка одна (фовея 2.5°): у крупных клеток другая раскладка, виды мест и вещей другой меры; v5.3 — один взгляд на миг: поле, земля и вид — взглядом глаза, раскладка места и вид ногам — картой головы, моды — одного глаза; v5.4 — субстрат не чувствует камеры (сбор средним, пара в угле, орбита тела) и звенья стремятся к базе: свой диапазон глаза — анатомия, не прожитое (у мозжечка нет `eye`); v5.5 — ближнее пространство тела (теменная кора) кормится дальностью стоячего поля, а не сырой парой мига: нормы рук и ног прожиты им заново; v5.6 — ворота рта — выброс против обычного знакомости (`Familiar._ordinary`, не `_sure`); v5.7 — посул рук снова говорит дугу пути (поворот на метр за горизонт рук, учится только под учителем), покой шеи идущего — путь; v5.8 — одно поле, чтения, звенья: руки и ноги читают поле дуг теменной коры (у мозжечка — нормы поворота и настойчивости поля вместо тяги рук и линий), посулов видов у мышц нет


def dumps_bundle(data: dict) -> str:
    """Serialise a bundle compactly, floats rounded to 6 decimals.

    Phases are angles and weights live in [0, 1]: a millionth is below anything the substrate resolves. Decimals, not
    significant digits, so a Unix timestamp keeps its integer part. Rounds in place — the bundle is built per save.
    """
    def _round(obj):
        items = obj.items() if isinstance(obj, dict) else enumerate(obj)
        for k, v in items:
            if isinstance(v, float):
                obj[k] = round(float(v), 6)
            elif isinstance(v, (dict, list)):
                _round(v)
        return obj

    return json.dumps(_round(data), ensure_ascii=False, separators=(",", ":"))


def _load_runtime_config_file() -> dict | None:
    """Runtime config from _RUNTIME_CONFIG_PATH, or None if missing, corrupt or not a dict."""
    if not _RUNTIME_CONFIG_PATH.exists():
        return None
    try:
        with _RUNTIME_CONFIG_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _save_runtime_config_file(data: dict) -> bool:
    """Atomic JSON write of `data` to _RUNTIME_CONFIG_PATH (tmp + os.replace); False on any failure."""
    try:
        _RUNTIME_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8",
            dir=_RUNTIME_CONFIG_PATH.parent, delete=False, suffix=".tmp",
        ) as tmp:
            tmp.write(payload)
            tmp_path = tmp.name
        os.replace(tmp_path, _RUNTIME_CONFIG_PATH)
        return True
    except Exception:
        return False


def default_data_path() -> Path:
    """Resolve persistence path: env override → packaged default."""
    env = os.environ.get("BADDLE_DATA_PATH", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return _DEFAULT_DATA_PATH
