"""Ring buffer mono float32, um produtor e um consumidor (callback de áudio <-> worker).

O callback de áudio NUNCA pode bloquear: ele só copia para/de buffers pré-alocados.
Toda a inferência roda na thread do worker.
"""
from __future__ import annotations

import threading

import numpy as np


class RingBuffer:
    def __init__(self, capacity: int):
        self._buf = np.zeros(capacity, dtype=np.float32)
        self._cap = capacity
        self._r = 0  # posição absoluta de leitura
        self._w = 0  # posição absoluta de escrita
        self._lock = threading.Lock()  # seção crítica curtíssima (só índices + memcpy)
        self.data_event = threading.Event()  # acorda o consumidor sem polling

    @property
    def available(self) -> int:
        return self._w - self._r

    @property
    def free(self) -> int:
        return self._cap - self.available

    def write(self, x: np.ndarray) -> int:
        """Escreve até caber. Retorna quantas amostras foram descartadas (overflow)."""
        with self._lock:
            n = len(x)
            dropped = max(0, n - self.free)
            if dropped:  # descarta as amostras mais antigas para manter latência baixa
                self._r += dropped
            start = self._w % self._cap
            first = min(n, self._cap - start)
            self._buf[start:start + first] = x[:first]
            self._buf[: n - first] = x[first:]
            self._w += n
        self.data_event.set()
        return dropped

    def read(self, n: int, out: np.ndarray | None = None) -> int:
        """Lê até n amostras em `out` (preenche o resto com zero). Retorna quantas eram reais."""
        if out is None:
            out = np.zeros(n, dtype=np.float32)
        with self._lock:
            got = min(n, self.available)
            start = self._r % self._cap
            first = min(got, self._cap - start)
            out[:first] = self._buf[start:start + first]
            out[first:got] = self._buf[: got - first]
            self._r += got
        out[got:n] = 0.0
        return got
