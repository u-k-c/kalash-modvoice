"""Pipeline de conversão: dispositivo -> pré-processamento -> reamostragem -> modelo -> SOLA -> dispositivo.

        [callback de áudio]                       [thread worker]
 mic ──► in_ring ───────────────► InputChain ► resample(dev→modelo) ► backend ► SOLA ► resample(modelo→dev) ──► out_ring ──► saída/mic virtual
"""
from __future__ import annotations

import threading
from contextlib import contextmanager

import numpy as np
import soxr

from ..audio.ringbuffer import RingBuffer
from ..backends.base import VoiceBackend
from .latency import LatencyReport, ProcTimer
from .preprocess import InputChain
from .sola import SolaStitcher


def soft_limit(y: np.ndarray, knee: float = 0.8) -> np.ndarray:
    """Limitador suave: linear até -2 dBFS, depois satura sem passar de 1.0 (sem clipping duro)."""
    a = np.abs(y)
    over = a > knee
    if over.any():
        y = y.copy()
        y[over] = np.sign(y[over]) * (knee + (1 - knee) * np.tanh((a[over] - knee) / (1 - knee)))
    return y


class VoicePipeline:
    def __init__(self, backend: VoiceBackend, device_sr: int = 48000, sola_fade_s: float = 0.010,
                 sola_search_s: float = 0.010, gate: bool = True, denoise: bool = False):
        self.backend = backend
        self.dev_sr = device_sr
        self.timer = ProcTimer()
        self._gate = gate
        self._denoise = denoise
        self._lock = threading.Lock()
        self.output_gain = 1.0
        self._sola_fade_s = sola_fade_s
        self._sola_search_s = sola_search_s
        self._configure()

    # -- configuração / troca de voz ------------------------------------------------
    def _configure(self):
        info = self.backend.info()
        self.info = info
        msr = info.sample_rate
        self.pre = InputChain(self.dev_sr, gate=self._gate, denoise=self._denoise)
        if msr == self.dev_sr:  # sem reamostragem: zero atraso extra
            self._rs_in = self._rs_out = lambda x: x
        else:
            rin = soxr.ResampleStream(self.dev_sr, msr, 1, dtype="float32", quality="HQ")
            rout = soxr.ResampleStream(msr, self.dev_sr, 1, dtype="float32", quality="HQ")
            self._rs_in, self._rs_out = rin.resample_chunk, rout.resample_chunk
        self.fifo = np.zeros(0, dtype=np.float32)  # entrada pendente na taxa do modelo
        self._fade_len = int(0.03 * self.dev_sr)  # fade-in de 30 ms após trocar de voz (sem estalo)
        self._fade_pos = 0
        if info.streaming:
            self.sola = None
            self.window = None
        else:
            self.sola = SolaStitcher(info.hop, int(self._sola_fade_s * msr), int(self._sola_search_s * msr))
            self.window = np.zeros(info.context + info.hop + self.sola.tail_len, dtype=np.float32)

    def swap_backend(self, backend: VoiceBackend):
        """Troca de voz a quente. Carregue/aqueça o backend ANTES de chamar (fora do caminho crítico)."""
        with self._lock:
            self.backend = backend
            self._configure()

    # -- núcleo ---------------------------------------------------------------------------
    def feed(self, x_dev: np.ndarray) -> np.ndarray:
        """Recebe áudio na taxa do dispositivo, devolve o que ficou pronto (tamanho variável)."""
        with self._lock:
            return self._feed(x_dev)

    def _feed(self, x_dev: np.ndarray) -> np.ndarray:
        x = self.pre(x_dev.astype(np.float32))
        self.fifo = np.concatenate([self.fifo, self._rs_in(x)])
        hop = self.info.hop
        outs = []
        while len(self.fifo) >= hop:
            chunk, self.fifo = self.fifo[:hop], self.fifo[hop:]
            with self.timer:
                if self.info.streaming:
                    y = self.backend.process(chunk)
                else:
                    self.window = np.concatenate([self.window[hop:], chunk])
                    y = self.sola.process(self.backend.process(self.window))
            outs.append(y.astype(np.float32))
        if not outs:
            return np.zeros(0, dtype=np.float32)
        y = self._rs_out(np.concatenate(outs)) * self.output_gain
        if self._fade_pos < self._fade_len and len(y):
            n = min(len(y), self._fade_len - self._fade_pos)
            y[:n] *= np.linspace(self._fade_pos / self._fade_len, (self._fade_pos + n) / self._fade_len, n,
                                 dtype=np.float32)
            self._fade_pos += n
        return soft_limit(y.astype(np.float32))

    @contextmanager
    def locked(self):
        """Para mexer no backend ativo (ex.: trocar embedding) sem corrida com o worker."""
        with self._lock:
            yield

    def latency(self, device_latency_s: float = 0.0) -> LatencyReport:
        i = self.info
        hop_s = i.hop / i.sample_rate
        algo = i.algorithmic_latency_s + self.pre.latency_s + (self.sola.tail_len / i.sample_rate if self.sola else 0.0)
        p99 = self.timer.pct(99)
        return LatencyReport(device_latency_s, hop_s, algo, self.timer.pct(50), p99, p99 / hop_s if hop_s else 0.0)


class RealtimeWorker(threading.Thread):
    """Puxa do in_ring, converte, empurra no out_ring. Controla deriva para a latência não crescer."""

    def __init__(self, pipeline: VoicePipeline, in_ring: RingBuffer, out_ring: RingBuffer, read_block: int,
                 monitor_ring: RingBuffer | None = None):
        super().__init__(daemon=True, name="modvoice-worker")
        self.p, self.in_ring, self.out_ring = pipeline, in_ring, out_ring
        self.read_block = read_block
        self.monitor_ring = monitor_ring
        self.max_out_backlog = int(0.25 * pipeline.dev_sr)  # nunca acumular mais de 250 ms
        self._stop = threading.Event()
        self.dropped = 0

    def run(self):
        buf = np.zeros(self.read_block, dtype=np.float32)
        while not self._stop.is_set():
            if self.in_ring.available < self.read_block:
                self.in_ring.data_event.wait(0.02)
                self.in_ring.data_event.clear()
                continue
            self.in_ring.read(self.read_block, buf)
            y = self.p.feed(buf)
            if len(y):
                excess = self.out_ring.available + len(y) - self.max_out_backlog
                if excess > 0:  # atrasou: descarta para recuperar a latência
                    self.dropped += excess
                    y = y[excess:]
                self.out_ring.write(y)
                if self.monitor_ring is not None:
                    self.monitor_ring.write(y)

    def stop(self):
        self._stop.set()
