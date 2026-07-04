"""VentralVisualEncoder — the ventral stream (V1→V2→V4→IT) as a learned visual hierarchy.

Gabor edges (magno) + colour (parvo's first layer) carry presence, motion and a COARSE class —
but not fine CATEGORY: a ginger cat and a red ball of yarn give almost one coarse profile (cos
0.98, indistinguishable). The ventral stream resolves it: a deep visual feature, invariant to
pose / light / background, on which categories separate (cat~yarn 0.63, cat/bowl/yarn each 8/8
on real video where the coarse feature scored 0/8). It is the «visual cortex» the way nomic is
the «semantic cortex» — an external recogniser the substrate grounds WORDS onto (vision_concepts
+ the loop), not a classifier that names things for it. Recognition reads this; magno (Gabor)
still drives movement, the cortical slot and saccade saliency.

Here it is DINOv2 (a self-supervised ViT). Lazy + optional, like the text encoder: it loads on
first use; if torch / the model is unavailable, encode() returns None and the caller falls back
to the coarse Gabor ⊕ colour envelope — the eye still sees, just coarsely. Model id overridable
via BADDLE_VENTRAL_MODEL.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)   # ImageNet normalisation (DINOv2 convention)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class VentralVisualEncoder:
    """DINOv2 CLS feature per image — the pose/light-invariant «what is it» signature."""

    def __init__(self, model_id: Optional[str] = None):
        self.model_id = model_id or os.environ.get("BADDLE_VENTRAL_MODEL", "facebook/dinov2-small")
        self._model = None
        self._torch = None
        self._failed = False
        self.device = "cpu"          # resolved on load — same auto rule as the retina

    def available(self) -> bool:
        self._ensure()
        return self._model is not None

    def _ensure(self) -> None:
        if self._model is not None or self._failed:
            return
        try:
            import torch
            from transformers import AutoModel
            self._torch = torch
            self._model = AutoModel.from_pretrained(self.model_id)
            self._model.eval()
            # same device rule as the retina (BADDLE_VISION_DEVICE / auto-cuda): the ventral pass
            # was silently CPU-only — 49ms per call there vs single digits on the card
            from adapters.phase_visual import _resolve_device
            self.device = _resolve_device()
            self._model.to(self.device)
        except Exception:
            self._failed = True          # no torch / offline / model missing → caller falls back to coarse

    def encode(self, image) -> "np.ndarray | None":
        """(D,) unit-norm ventral feature, or None if the encoder is unavailable (→ coarse fallback).
        A flat / empty frame returns None too (nothing to recognise)."""
        self._ensure()
        if self._model is None:
            return None
        try:
            from PIL import Image
            arr = np.asarray(image)
            if arr.size == 0:
                return None
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            if arr.max() <= 1.0:
                arr = arr * 255.0
            im = Image.fromarray(arr.astype("uint8")).convert("RGB").resize((224, 224))
            x = (np.asarray(im, np.float32) / 255.0 - _MEAN) / _STD
            t = self._torch.tensor(np.transpose(x, (2, 0, 1))[None]).to(self.device)
            with self._torch.no_grad():
                out = self._model(pixel_values=t)
            v = out.last_hidden_state[:, 0].squeeze().cpu().numpy()   # CLS token = whole-image signature
            n = float(np.linalg.norm(v))
            return v / n if n > 1e-9 else None
        except Exception:
            return None
