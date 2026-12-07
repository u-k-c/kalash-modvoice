"""Vozes clássicas por DSP: latência ~10 ms, rodam em qualquer CPU, zero questão de direitos.

São a base do catálogo (robô, rádio, monstro...). As vozes "humanas realistas" vêm dos
backends neurais (rvc_onnx, beatrice, meanvc2).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from .base import BackendInfo, VoiceBackend


class PitchShifter:
    """Pitch shift por linha de atraso com duas leituras em contrafase (granular, streaming, vetorizado)."""

    def __init__(self, sr: int, semitones: float, window_s: float = 0.035):
        self.ratio = 2 ** (semitones / 12)
        self.W = int(window_s * sr)
        self.hist = np.zeros(self.W + 2, dtype=np.float32)
        self.phase = 0.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if abs(self.ratio - 1.0) < 1e-4:
            return x
        n = len(x)
        buf = np.concatenate([self.hist, x])
        idx = np.arange(n) + len(self.hist)
        step = (1.0 - self.ratio) / self.W
        ph = (self.phase + step * np.arange(1, n + 1)) % 1.0
        self.phase = float(ph[-1])
        y = np.zeros(n, dtype=np.float32)
        for p in (ph, (ph + 0.5) % 1.0):
            pos = idx - p * self.W
            i0 = np.floor(pos).astype(np.int64)
            fr = (pos - i0).astype(np.float32)
            i1 = np.minimum(i0 + 1, len(buf) - 1)
            s = buf[i0] * (1 - fr) + buf[i1] * fr
            y += s * np.sin(np.pi * p).astype(np.float32) ** 2  # janelas somam 1
        self.hist = buf[-len(self.hist):].copy()
        return y


class Filter:
    def __init__(self, sr: int, kind: str, freq, order: int = 2):
        self.sos = butter(order, freq, btype=kind, fs=sr, output="sos")
        self.zi = sosfilt_zi(self.sos) * 0.0

    def __call__(self, x):
        y, self.zi = sosfilt(self.sos, x, zi=self.zi)
        return y.astype(np.float32)


class RingMod:
    def __init__(self, sr: int, freq: float, mix: float = 1.0):
        self.sr, self.f, self.mix, self.n = sr, freq, mix, 0

    def __call__(self, x):
        t = (self.n + np.arange(len(x))) / self.sr
        self.n += len(x)
        car = np.sin(2 * np.pi * self.f * t).astype(np.float32)
        return x * (1 - self.mix) + x * car * self.mix


class Drive:
    def __init__(self, sr: int, gain: float = 4.0):
        self.g = gain

    def __call__(self, x):
        return (np.tanh(x * self.g) / np.tanh(self.g)).astype(np.float32)


class Echo:
    def __init__(self, sr: int, delay_s: float = 0.18, feedback: float = 0.4, mix: float = 0.35):
        self.d = int(delay_s * sr)
        self.buf = np.zeros(self.d, dtype=np.float32)
        self.pos, self.fb, self.mix = 0, feedback, mix

    def __call__(self, x):
        y = np.empty_like(x)
        for start in range(0, len(x), self.d):  # blocos <= atraso: sem dependência intra-bloco
            seg = x[start:start + self.d]
            k = len(seg)
            idx = (self.pos + np.arange(k)) % self.d
            delayed = self.buf[idx]
            self.buf[idx] = seg + delayed * self.fb
            y[start:start + k] = seg + delayed * self.mix
            self.pos = (self.pos + k) % self.d
        return y


class Tremolo:
    def __init__(self, sr: int, rate: float = 6.0, depth: float = 0.5):
        self.sr, self.rate, self.depth, self.n = sr, rate, depth, 0

    def __call__(self, x):
        t = (self.n + np.arange(len(x))) / self.sr
        self.n += len(x)
        return x * (1 - self.depth * 0.5 * (1 + np.sin(2 * np.pi * self.rate * t))).astype(np.float32)


class Gain:
    def __init__(self, sr: int, db: float = 0.0):
        self.g = 10 ** (db / 20)

    def __call__(self, x):
        return x * self.g


EFFECTS = {"pitch": PitchShifter, "filter": Filter, "ringmod": RingMod, "drive": Drive,
           "echo": Echo, "tremolo": Tremolo, "gain": Gain}


class DSPBackend(VoiceBackend):
    """Cadeia de efeitos definida no catálogo: [{"fx": "pitch", "semitones": -5}, ...]."""

    name = "dsp"

    def __init__(self, chain: list[dict], sample_rate: int = 48000, hop_s: float = 0.005):
        self.chain_spec = chain
        self.sr = sample_rate
        self.hop = int(hop_s * sample_rate)
        self.reset()

    def info(self) -> BackendInfo:
        # o pitch shifter granular atrasa em média meia janela
        algo = max((f.W / 2 / self.sr for f in self.fx if isinstance(f, PitchShifter)), default=0.0)
        return BackendInfo(sample_rate=self.sr, hop=self.hop, streaming=True, algorithmic_latency_s=algo)

    def reset(self):
        self.fx = []
        for spec in self.chain_spec:
            spec = dict(spec)
            cls = EFFECTS[spec.pop("fx")]
            self.fx.append(cls(self.sr, **spec))

    def process(self, x: np.ndarray) -> np.ndarray:
        for f in self.fx:
            x = f(x)
        return np.clip(x, -1.0, 1.0).astype(np.float32)
