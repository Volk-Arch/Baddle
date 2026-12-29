"""Short acoustic path from Baddle's own vocal output to its ear."""
from __future__ import annotations

from base64 import b64decode, b64encode
from dataclasses import replace
from io import BytesIO
import queue
import wave

import numpy as np

from world.mentor_voice import RATE
from world.room_link import DT, SUBSTEPS


class VocalFeedback:
    """Only completed, non-textual utterances can drive the body speaker.

    Runtime.emit puts messages on the producer thread. The world thread alone
    mixes samples. A late utterance cannot affect past physics ticks.
    """
    def __init__(self, saved=""):
        self.events = queue.SimpleQueue()
        self.tail = np.frombuffer(b64decode(saved, validate=True), dtype="<f4")

    def snapshot(self):
        return b64encode(self.tail.astype("<f4", copy=False).tobytes()).decode("ascii")

    def put_nowait(self, event):
        if (event.get("kind") == "thought" and event.get("mode") in ("wave", "phonemes")
                and event.get("audio")):
            self.events.put(event["audio"])

    def begin(self):
        # Latch only sounds available *before* the request for the next frame.
        clips = []
        while True:
            try:
                data = self.events.get_nowait()
            except queue.Empty:
                break
            with wave.open(BytesIO(b64decode(data))) as wav:
                if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                    raise ValueError("Expected mono PCM16 from Baddle's mouth")
                samples = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768.
                if wav.getframerate() != RATE:
                    from scipy.signal import resample_poly
                    samples = resample_poly(samples, RATE, wav.getframerate())
                clips.append(samples)
        return clips

    def mix(self, frame, clips):
        obs = frame.senses
        if not self.tail.size and not clips:
            return obs
        if clips:
            first = int(np.ceil(frame.history.previous_ticks * RATE * DT / SUBSTEPS))
            gap = max(0, first - len(self.tail))
            self.tail = np.concatenate((self.tail, np.zeros(gap, np.float32), *clips))
        n = min(len(obs.pcm), len(self.tail))
        pcm = obs.pcm.copy()
        # The mouth is on the midline. One sample reaches both ears together.
        voice = self.tail[:n, None] if pcm.ndim == 2 else self.tail[:n]
        pcm[:n] = np.clip(pcm[:n] + voice, -1., 1.)
        self.tail = self.tail[n:]
        return replace(obs, pcm=pcm)
