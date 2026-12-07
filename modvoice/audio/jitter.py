"""Buffer anti-picotes na saída.

Os modelos neurais entregam áudio em rajadas (um hop de 80-120 ms por vez). Se a saída tocar
assim que chega o primeiro pedaço, qualquer variação no tempo de inferência vira um buraco
("picote"). Aqui seguramos um alvo pequeno de áudio antes de tocar e ajustamos esse alvo
sozinhos: sobe 5 ms a cada falta, desce devagar quando fica estável. Também cortamos excesso
acumulado para a latência não crescer com o tempo (deriva de relógio entre placas).
"""
from __future__ import annotations

import numpy as np

from .ringbuffer import RingBuffer


class JitterBuffer:
    def __init__(self, ring: RingBuffer, sr: int, target_s: float = 0.020, min_s: float = 0.010,
                 max_s: float = 0.080, slack_s: float = 0.060):
        self.ring, self.sr = ring, sr
        self.target = int(target_s * sr)
        self.min, self.max = int(min_s * sr), int(max_s * sr)
        self.slack = int(slack_s * sr)
        self.buffering = True
        self._pad = 0
        self.underruns = 0
        self.skipped = 0
        self._stable = 0
        self._stable_margin = None  # menor folga (amostras) vista no período estável
        self._scratch = np.zeros(sr, dtype=np.float32)
        self._last = 0.0  # última amostra tocada (para fade em faltas)
        # deriva: olhamos o MÍNIMO de áudio guardado numa janela de 2 s. Rajadas (hop de 100 ms)
        # sobem o nível por instantes, mas só um mínimo alto e persistente significa atraso real.
        self._win = 2 * sr
        self._win_left = self._win
        self._min_avail = None

    @property
    def target_s(self) -> float:
        return self.target / self.sr

    def read(self, frames: int, out: np.ndarray) -> None:
        avail = self.ring.available
        if self.buffering:
            if avail == 0:
                self._fade_to_silence(out)
                return
            # chegou áudio: atrasa o relógio de reprodução em `target` (silêncio) e só então toca.
            # Medir em TEMPO (e não em nível) é o que funciona com rajadas de 100 ms.
            self.buffering = False
            self._pad = self.target
        pos = 0
        if self._pad > 0:
            n = min(self._pad, frames)
            self._fade_to_silence(out[:n])
            self._pad -= n
            pos = n
            if pos == frames:
                return
        need = frames - pos
        self._min_avail = avail if self._min_avail is None else min(self._min_avail, avail)
        self._win_left -= frames
        if self._win_left <= 0:
            excess = self._min_avail - (self.target + frames + self.slack)
            if excess > 0:  # atraso acumulado de verdade: descarta para voltar ao alvo
                n = min(excess, len(self._scratch))
                self.ring.read(n, self._scratch[:n])
                self.skipped += n
            self._win_left, self._min_avail = self._win, None
        got = self.ring.read(need, out[pos:])
        if got < need:
            self.underruns += 1
            self.buffering = True
            self.target = min(self.max, self.target + int(0.005 * self.sr))
            self._stable, self._stable_margin, self._min_avail = 0, None, None
            k = min(got, 64)
            if k:  # fade-out curto no pedaço que existe, evita estalo
                out[pos + got - k:pos + got] *= np.linspace(1, 0, k, dtype=np.float32)
        else:
            self._stable += frames
            margin = avail - need
            self._stable_margin = margin if self._stable_margin is None else min(self._stable_margin, margin)
            if self._stable > 10 * self.sr:  # 10 s sem falha: reduz o alvo só se sobrou folga real
                step = int(0.002 * self.sr)
                if self.target - step >= self.min and self._stable_margin > 2 * step:
                    self.target -= step
                    self._pad = 0
                self._stable, self._stable_margin = 0, None
        self._last = float(out[frames - 1]) if frames else 0.0

    def _fade_to_silence(self, out: np.ndarray):
        n = len(out)
        k = min(n, 64)
        out[:] = 0.0
        if k and self._last:
            out[:k] = self._last * np.linspace(1, 0, k, dtype=np.float32)
        self._last = 0.0
