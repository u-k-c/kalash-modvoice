"""Medição de latência. Separa o que é do driver, do algoritmo e do processamento."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass


@dataclass
class LatencyReport:
    device_s: float         # buffers de entrada+saída do driver
    block_s: float          # espera para juntar um hop
    algorithmic_s: float    # lookahead do modelo + cauda SOLA
    process_p50_s: float
    process_p99_s: float
    rtf_p99: float          # tempo de processamento / duração do hop (precisa < 1, ideal < 0.5)

    @property
    def total_s(self) -> float:
        return self.device_s + self.block_s + self.algorithmic_s + self.process_p99_s

    def __str__(self) -> str:
        ms = lambda s: f"{s * 1000:6.1f} ms"  # noqa: E731
        return (f"latência total ~{ms(self.total_s)} | driver {ms(self.device_s)} | bloco {ms(self.block_s)} | "
                f"algoritmo {ms(self.algorithmic_s)} | proc p50 {ms(self.process_p50_s)} p99 {ms(self.process_p99_s)} | "
                f"RTF p99 {self.rtf_p99:.2f}")


class ProcTimer:
    def __init__(self, window: int = 500):
        self.samples: deque[float] = deque(maxlen=window)

    def __enter__(self):
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.samples.append(time.perf_counter() - self._t)

    def pct(self, p: float) -> float:
        if not self.samples:
            return 0.0
        s = sorted(self.samples)
        return s[min(len(s) - 1, int(p / 100 * len(s)))]
