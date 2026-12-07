"""Cadeia de entrada: passa-altas (remove ronco/plosivas) + RNNoise + noise gate.

Modelos de conversão transformam ruído em artefatos metálicos, por isso limpamos antes.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


class HighPass:
    def __init__(self, sr: int, cutoff: float = 70.0):
        self.sos = butter(2, cutoff, btype="highpass", fs=sr, output="sos")
        self.zi = sosfilt_zi(self.sos) * 0.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y, self.zi = sosfilt(self.sos, x, zi=self.zi)
        return y.astype(np.float32)


class NoiseGate:
    """Gate com histerese, hold em segundos e rampa (sem cliques).

    Com RNNoise ligado, a decisão usa também a probabilidade de fala do próprio RNNoise:
    abre para voz baixa (sussurro) e fica fechado para teclado/ventilador mesmo se forem altos.
    """

    def __init__(self, sr: int, open_db: float = -45.0, close_db: float = -52.0, hold_s: float = 0.25,
                 vad_open: float = 0.6):
        self.sr = sr
        self.open = 10 ** (open_db / 20)
        self.close = 10 ** (close_db / 20)
        self.hold = int(hold_s * sr)
        self.vad_open = vad_open
        self._hold_left = 0
        self._gain = 0.0
        self.is_open = False

    def __call__(self, x: np.ndarray, vad: float | None = None) -> np.ndarray:
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        if vad is not None:
            speech = (vad >= self.vad_open and rms >= self.close) or (rms >= self.open and vad >= 0.2)
        else:
            speech = rms >= self.open
        if speech:
            self.is_open, self._hold_left = True, self.hold
        else:
            self._hold_left -= len(x)
            if self._hold_left <= 0 and (vad is not None or rms < self.close):
                self.is_open = False
        target = 1.0 if self.is_open else 0.0
        ramp = np.linspace(self._gain, target, len(x), dtype=np.float32)
        self._gain = target
        return x * ramp


class InputChain:
    def __init__(self, sr: int, gate: bool = True, denoise: bool = False):
        self.hp = HighPass(sr)
        self.denoise = None
        if denoise:
            try:
                from .denoise import RNNoiseDenoiser
                self.denoise = RNNoiseDenoiser(sr)
            except Exception as e:  # sem pyrnnoise ou taxa != 48k: segue sem
                print(f"[aviso] supressão de ruído desligada: {e}")
        self.gate = NoiseGate(sr) if gate else None

    @property
    def latency_s(self) -> float:
        return 0.010 if self.denoise else 0.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = self.hp(x)
        vad = None
        if self.denoise:
            x = self.denoise(x)
            vad = self.denoise.speech_prob
        return self.gate(x, vad) if self.gate else x
