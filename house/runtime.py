"""Runtime — дом: органы одним экземпляром, время (`live`), миг (ночь · шаг мысли · химия · бой мысли), события наружу.
Миг поля — `MOMENT_S` времени мира."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from chem.loop import MainLoop
from house.substrate import Substrate
from speech.language import LLMConfig, LLMGateway

from .door import SensorsMixin
from .bundle import PersistenceMixin
from .bundle_io import default_data_path
from house.swallow import swallowed


def _default_llm_config() -> LLMConfig:
    """LLM из окружения: BADDLE_LLM_{URL,KEY,MODEL}."""
    return LLMConfig(
        api_url=os.environ.get("BADDLE_LLM_URL", "http://localhost:1234"),
        api_key=os.environ.get("BADDLE_LLM_API_KEY", ""),
        model=os.environ.get("BADDLE_LLM_MODEL", ""),
    )


class Runtime(PersistenceMixin, SensorsMixin):
    def __init__(
        self,
        llm_config: LLMConfig | None = None,
        data_path: str | Path | None = None,
        auto_load: bool = False,
    ):
        self.substrate = Substrate.fresh(sync_time_to_now=True)
        self._chat_turns: list[dict] = []
        # органы, рождающиеся первым кадром или звуком, — умолчания класса `SensorsMixin`
        self._drive_run = None
        # бой мысли (`_bout_tick`): ход переносит энергию держимого, не создаёт её; `voiced` — уже озвучен
        self._bout: dict = {"open": False, "voiced": True, "cursor": None, "path": [], "ticks": 0, "id": 0}
        # план — места последнего боя, ходившего по местам; бой по вещи или слову его не стирает
        self._plan: list = []
        self._plan_id: int = -1
        self._held_seen: set = set()                      # толчок = новое сверх держимого прошлого такта
        # давление сна (Tononi SHY): прирост массы над массой пробуждения; энергия шага мысли делится на 1 + давление;
        #   зовёт ночь (`memory.night`)
        self._mass_waking: float = 0.0
        self._pressure: float = 0.0
        self._slept_tonight: bool = False
        self._last_input_surprise: dict | None = None
        from house.laws import Lived
        # вход «из ряда вон» над своей историей учит постериоры и даёт залп NE (`_appraise`)
        self._surprise_lived = Lived(200.0, 30, 2.0, robust=True)   # единица — входы
        self._n_inputs: int = 0
        self._last_llm_system_prompt: str = ""
        self._last_heard: "tuple[str, Any] | None" = None  # слово и его фазы
        # реплика, ждущая ответа: (текст, «voice» — отвечает голос боя, что она открыла | «chat» — круг разговора)
        self._addressed: "tuple[str, str] | None" = None
        self._theme: list = []
        from hearing.ear import Ear
        self.ear = Ear(self)
        self.llm_gateway = LLMGateway(llm_config or _default_llm_config())
        if llm_config is None:
            self._apply_runtime_config_file()
        self.loop = MainLoop(substrate=self.substrate)
        # часы поля: держит источник кадров или стенка
        self._clock: float = 0.0
        self._moment_at: float = self.MOMENT_S
        self._clock_thread: Optional[Any] = None
        self._clock_stop: Optional[Any] = None
        self._active_sessions: dict[str, list[int]] = {}
        self._voice_thread = None
        self._video_stream = None
        self._cochlear_adapter = self.ear._hearing._adapter    # одна улитка: ухо и голос
        self._birth_organs()
        from memory.sound import SoundMemory
        self.sound_memory = SoundMemory(self)
        self.data_path: Optional[Path] = (
            Path(data_path).expanduser().resolve() if data_path is not None
            else (default_data_path() if auto_load else None)
        )
        self._last_save_ts: Optional[float] = None
        self._last_load_ts: Optional[float] = None
        self._last_save_error: Optional[str] = None
        self._save_thread: Optional[Any] = None
        self._save_stop_event: Optional[Any] = None
        self.auto_save_interval_seconds: float = 300.0
        import queue as _queue
        self._event_subscribers: list[_queue.Queue] = []
        if auto_load and self.data_path is not None and self.data_path.exists():
            try:
                self._load_from_file(self.data_path)
            except Exception as e:
                # отказанная связка уходит в сторону, прежде чем автосейв запишет холодную
                import json as _json
                import sys as _sys
                try:
                    with self.data_path.open("r", encoding="utf-8") as f:
                        ver = str(_json.load(f)["version"])
                except Exception:
                    ver = "unreadable"
                aside = self.data_path.with_name(f"{self.data_path.stem}.{ver}.json")
                os.replace(self.data_path, aside)
                self._last_save_error = f"auto-load failed: {e}; the bundle is kept as {aside}"
                print(f"[baddle] auto-load refused {self.data_path}: {e} — kept as {aside}", file=_sys.stderr)

    # ── время ──

    #: миг поля, с мира — собственный темп; вход толкает поле, не тикает
    MOMENT_S = 0.2

    def live(self, dt: float) -> float:
        """Прошло `dt` с мира: поле проходит уместившиеся миги → с до следующего мига."""
        with self._core:
            self._clock += float(dt)
            while self._clock >= self._moment_at - 1e-9:          # 1e-9 — округление суммы шагов
                self._moment_at += self.MOMENT_S
                self._moment()
            return self._moment_at - self._clock

    def tick(self, n: int = 1) -> None:
        self.live(n * self.MOMENT_S)

    def _moment(self) -> None:
        """Один миг (под замком ядра): ночь → ход мысли → субстрат (`MainLoop`) → бой мысли."""
        from memory.night import maybe_run as maybe_rem
        mass = self._mass()
        self._pressure = 0.0 if maybe_rem(self, mass) else self._sleep_pressure(mass)
        _bc = self.substrate.belief_core
        from chem.state import flow
        _flow = flow(self.loop.state.chem)
        # шаг от курсора по «что за чем» несёт энергию курсора; где продолжить нечем или энергии нет — мысль гаснет сама
        _decay = 0.85 + 0.15 * _flow
        _b = self._bout
        _nxt, _energy = _bc.moment(_b["cursor"], bool(_b["open"]), _decay, self._pressure)
        _step = [(_nxt, _energy)] if _nxt is not None else []
        self.loop.tick(dt=self.MOMENT_S)

        _settled = self._bout_tick(_bc, _step)
        if _settled:
            self._emit_event("settled", _settled)
            if not _settled["voiced"]:
                from speech.inner_voice import voice
                voice(self, _settled)

    def start_wall_clock(self) -> None:
        from house.clocks import start_wall_clock
        start_wall_clock(self)

    def stop_wall_clock(self) -> None:
        from house.clocks import stop_wall_clock
        stop_wall_clock(self)

    def session_indices(self, session_id: str) -> list[int]:
        return list(self._active_sessions.get(session_id, []))

    # ── разговор ──

    def chat(self, text: str, session_id: str | None = None,
             prev_session_indices: list[int] | None = None) -> tuple[str, int, list[str]]:
        """→ (ответ, id узла ответа, строки резонанса)."""
        from speech.conversation import execute
        return execute(self, text, session_id=session_id, prev_session_indices=prev_session_indices)

    def _word_after(self, word: str) -> tuple:
        """Что следует за словом — из общего ядра (закон мысли), не из словаря уха: волна → узел резонансом → `next_of`
        → (слово | None, уверенность ∈ [0, 1])."""
        ph = self.ear.wave(word)                           # до замка: рот говорит секундами
        with self._core:
            bc = self.substrate.belief_core
            key = bc.word_at(ph) if ph is not None else None
            if key is None:
                return None, 0.0
            k, c = bc.next_of(key, adapt=False)
            said = bc.label(k) if k is not None and str(k).startswith("слово:") else None
        return said, float(min(1.0, max(0.0, c)))

    def _mass(self) -> float:
        """Масса хранилищ, которые спускает ночь."""
        m = float(self.substrate.belief_core.mass()) + float(self.ear.hearing.mass()) + float(self.substrate.hippocampus.mass())
        for f in (self.thing._things, self.place._places):
            if f is not None:
                m += float(f.mass())
        return m

    def _sleep_pressure(self, mass: float) -> float:
        """Прирост массы над пробуждением, доля; 0 до первого пробуждения (первую ночь зовут часы)."""
        m0 = float(self._mass_waking)
        return max(0.0, (float(mass) - m0) / m0) if m0 > 0.0 else 0.0

    def _bout_tick(self, bc, step: list) -> "dict | None":
        """Бой мысли: вошедшее в окно не ходом — толчок (открывает, ставит курсор); ход двигает курсор; такт без хода
        закрывает → итог или None. Без порогов: бой кончается с энергией толчка."""
        b = self._bout
        win = [k for k, _w in bc.window()]
        held = set(win)
        stepped = {str(k) for k, *_ in step}
        pushed = [k for k in win if k not in self._held_seen and k not in stepped]
        self._held_seen = held
        if pushed:
            if not b["open"]:
                b.update(open=True, voiced=False, path=[], ticks=0, id=b["id"] + 1)
            b["cursor"] = pushed[-1]
            b["ticks"] += 1
            return None
        if not b["open"]:
            return None
        b["ticks"] += 1
        if step:
            k = str(step[0][0])
            b["path"].append(k)
            b["cursor"] = k
            if k.startswith("место:"):
                if self._plan_id != b["id"]:
                    self._plan, self._plan_id = [], b["id"]
                self._plan.append(k)
            return None
        from speech.inner_voice import said
        out = {"itog": said(self, b["path"]),
               "path": list(b["path"]), "steps": len(b["path"]), "ticks": int(b["ticks"]),
               # одинокий перцепт — не мысль; реплике собеседника отвечают всегда
               "voiced": bool(b["voiced"]) or (len(b["path"]) < 2 and self._addressed is None)}
        b.update(open=False, cursor=None)
        return out

    def _record_turn(self, role: str, text: str, via: str = "") -> int:
        """→ индекс реплики."""
        import time as _t
        self._chat_turns.append({"role": str(role), "text": str(text or "")[:4000], "ts": float(_t.time()),
                                 "via": str(via or "")})
        return len(self._chat_turns) - 1

    # ── события наружу ──

    def _emit_event(self, kind: str, payload: dict) -> None:
        """Событие всем подписчикам, не блокирует."""
        import time as _time
        evt = {**payload, "kind": kind, "ts": _time.time(), "loop_ts": float(self.loop.ts)}
        for q in list(self._event_subscribers):
            try:
                q.put_nowait(evt)
            except Exception:
                swallowed()
