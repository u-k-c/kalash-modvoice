"""Streams de entrada e saída SEPARADOS (cada placa com seu relógio).

Um stream full-duplex com dois aparelhos diferentes (microfone USB + VB-CABLE) falha em várias
máquinas Windows ("Illegal combination of I/O devices") e sofre com deriva de relógio. Com dois
streams independentes, os ring buffers absorvem a diferença e o JitterBuffer corrige a deriva.
Os callbacks só copiam memória: nada de modelo, alocação ou bloqueio longo aqui.
"""
from __future__ import annotations

import numpy as np

from .jitter import JitterBuffer
from .ringbuffer import RingBuffer


def wasapi_settings(exclusive: bool):
    import sounddevice as sd

    try:  # modo compartilhado: deixa o Windows converter a taxa se a placa não estiver em 48 kHz
        return sd.WasapiSettings(exclusive=exclusive, auto_convert=not exclusive)
    except TypeError:  # sounddevice antigo
        return sd.WasapiSettings(exclusive=exclusive)


def _is_wasapi(dev: int) -> bool:
    import sounddevice as sd

    return "wasapi" in sd.query_hostapis(sd.query_devices(dev)["hostapi"])["name"].lower()


class AudioIO:
    def __init__(self, input_dev: int, output_dev: int, sample_rate: int, blocksize: int,
                 in_ring: RingBuffer, out_ring: RingBuffer, exclusive: bool = False,
                 monitor_dev: int | None = None, monitor_ring: RingBuffer | None = None):
        self.sr, self.blocksize = sample_rate, blocksize
        self.in_ring = in_ring
        self.jitter = JitterBuffer(out_ring, sample_rate)
        self.mon_jitter = JitterBuffer(monitor_ring, sample_rate) if monitor_ring is not None else None
        self.xruns = 0
        self._devs = (input_dev, output_dev, monitor_dev)
        self._exclusive = exclusive
        self._streams = []

    def _in_cb(self, indata, frames, t, status):
        if status:
            self.xruns += 1
        self.in_ring.write(indata[:, 0])

    def _out_cb(self, jb):
        def cb(outdata, frames, t, status):
            if status:
                self.xruns += 1
            jb.read(frames, outdata[:, 0])
        return cb

    def _extra(self, dev):
        return wasapi_settings(self._exclusive) if _is_wasapi(dev) else None

    def start(self):
        import sounddevice as sd

        i, o, m = self._devs
        common = dict(samplerate=self.sr, blocksize=self.blocksize, channels=1, dtype="float32", latency="low")
        self._streams = [
            sd.InputStream(device=i, callback=self._in_cb, extra_settings=self._extra(i), **common),
            sd.OutputStream(device=o, callback=self._out_cb(self.jitter), extra_settings=self._extra(o), **common),
        ]
        if m is not None and self.mon_jitter is not None:
            # o retorno no fone nunca usa modo exclusivo (o fone costuma estar em uso por outros apps)
            mon = dict(common, latency="low")
            self._streams.append(sd.OutputStream(device=m, callback=self._out_cb(self.mon_jitter),
                                                 extra_settings=wasapi_settings(False) if _is_wasapi(m) else None, **mon))
        for s in self._streams:
            s.start()
        return self

    @property
    def device_latency_s(self) -> float:
        if len(self._streams) < 2:
            return 0.0
        return float(self._streams[0].latency) + float(self._streams[1].latency) + self.jitter.target_s

    @property
    def underruns(self) -> int:
        return self.jitter.underruns

    def stop(self):
        for s in self._streams:
            try:
                s.stop()
                s.close()
            except Exception:  # noqa: BLE001
                pass
        self._streams = []


# compatibilidade com o nome antigo
DuplexStream = AudioIO
