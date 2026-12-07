"""SOLA: Synchronized Overlap-Add. Costura blocos de modelos não-streaming sem cliques.

Procura, dentro de `search` amostras, o deslocamento onde o início do bloco novo
mais se parece com a cauda guardada do bloco anterior; então faz crossfade (equal-power).
Mesma técnica usada no GUI de tempo real do RVC e no w-okada.
"""
from __future__ import annotations

import numpy as np


class SolaStitcher:
    def __init__(self, hop: int, fade: int, search: int):
        self.hop, self.fade, self.search = hop, fade, search
        t = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        self.fade_in = np.sin(0.5 * np.pi * t) ** 2
        self.fade_out = 1.0 - self.fade_in
        self.prev: np.ndarray | None = None

    @property
    def tail_len(self) -> int:
        """Amostras que o modelo precisa entregar além do hop."""
        return self.fade + self.search

    def reset(self):
        self.prev = None

    def process(self, y: np.ndarray) -> np.ndarray:
        """y: últimas hop+fade+search amostras convertidas. Retorna hop amostras."""
        need = self.hop + self.tail_len
        assert len(y) >= need, (len(y), need)
        y = y[-need:]
        if self.prev is None:
            off = 0
            out = y[:self.hop].copy()
        else:
            seg = y[: self.fade + self.search]
            num = np.correlate(seg, self.prev, mode="valid")  # len = search+1
            energy = np.convolve(seg * seg, np.ones(self.fade, dtype=np.float32), mode="valid")
            off = int(np.argmax(num / np.sqrt(energy + 1e-8)))
            out = y[off: off + self.hop].copy()
            out[: self.fade] = out[: self.fade] * self.fade_in + self.prev * self.fade_out
        self.prev = y[off + self.hop: off + self.hop + self.fade].copy()
        return out
