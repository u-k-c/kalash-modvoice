"""Supressão de ruído neural com RNNoise (BSD; binding pyrnnoise, Apache-2.0).

Roda a 48 kHz em quadros de 10 ms (480 amostras), ~1% de CPU. Adiciona 10 ms de latência.
Upgrade futuro de qualidade: DeepFilterNet3 (mais pesado, melhor em ruído não estacionário).
"""
from __future__ import annotations

import ctypes

import numpy as np

FRAME = 480


class RNNoiseDenoiser:
    def __init__(self, sr: int = 48000, mix: float = 1.0):
        if sr != 48000:
            raise ValueError("RNNoise exige 48 kHz no dispositivo")
        from pyrnnoise.rnnoise import lib  # carrega a DLL embarcada

        self.lib = lib
        self.state = lib.rnnoise_create(None)
        self.mix = mix
        self.inbuf = np.zeros(0, dtype=np.float32)
        self.outbuf = np.zeros(FRAME, dtype=np.float32)  # 1 quadro de atraso fixo
        self._frame = np.zeros(FRAME, dtype=np.float32)
        self.speech_prob = 0.0

    def __del__(self):
        try:
            self.lib.rnnoise_destroy(self.state)
        except Exception:
            pass

    def __call__(self, x: np.ndarray) -> np.ndarray:
        self.inbuf = np.concatenate([self.inbuf, x])
        outs = []
        ptr = self._frame.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        while len(self.inbuf) >= FRAME:
            dry = self.inbuf[:FRAME]
            self._frame[:] = dry * 32767.0
            self.speech_prob = float(self.lib.rnnoise_process_frame(self.state, ptr, ptr))
            wet = self._frame / 32767.0
            outs.append(wet * self.mix + dry * (1 - self.mix))
            self.inbuf = self.inbuf[FRAME:]
        if outs:
            self.outbuf = np.concatenate([self.outbuf] + outs)
        y, self.outbuf = self.outbuf[: len(x)], self.outbuf[len(x):]
        if len(y) < len(x):
            y = np.concatenate([y, np.zeros(len(x) - len(y), dtype=np.float32)])
        return y.astype(np.float32)
