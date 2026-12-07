"""Sessão do app: catálogo + dispositivos + pipeline + troca de voz em segundo plano.

Usada pela interface (ui.py) e pela linha de comando.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable

from .audio.ringbuffer import RingBuffer
from .backends.base import VoiceBackend
from .backends.dsp import DSPBackend
from .backends.registry import create_backend
from .catalog.schema import Voice, load_catalog
from .engine.pipeline import RealtimeWorker, VoicePipeline

ROOT = Path(__file__).resolve().parent.parent
PATH_KEYS = ("synth_path", "contentvec_path", "rmvpe_path", "reference_wav", "model_dir", "embedding",
             "pth_path", "index_path")


def resolve_params(v: Voice) -> dict:
    params = dict(v.params)
    for k in PATH_KEYS:
        if params.get(k):
            params[k] = str(ROOT / params[k])
    return params


def voice_available(v: Voice) -> bool:
    """A voz tem os arquivos necessários no disco?"""
    p = resolve_params(v)
    return all(Path(p[k]).exists() for k in ("embedding", "pth_path", "synth_path") if p.get(k))


class VoiceSession:
    def __init__(self, catalog: str | Path | None = None, sr: int = 48000, block: int = 256,
                 denoise: bool = True, commercial_build: bool = False):
        self.voices = load_catalog(catalog or ROOT / "voices" / "catalog.json", commercial_build=commercial_build)
        self.sr, self.block, self.denoise = sr, block, denoise
        self.current_id = "natural"
        self.pipeline = VoicePipeline(DSPBackend([], sample_rate=sr), device_sr=sr, denoise=denoise)
        self._shared: dict[str, VoiceBackend] = {}  # um MeanVC2 carregado serve todas as vozes MeanVC2
        self.stream = None
        self.worker = None
        self.status = "parado"
        self.on_status: Callable[[str], None] | None = None

    # -- vozes ----------------------------------------------------------------------
    def _set_status(self, s: str):
        self.status = s
        if self.on_status:
            self.on_status(s)

    def _build_backend(self, v: Voice) -> VoiceBackend:
        params = resolve_params(v)
        if v.backend == "meanvc2":
            key = f"meanvc2:{params.get('model', '40ms')}"
            b = self._shared.get(key)
            if b is None:
                b = create_backend("meanvc2", params)
                b.load()
                b.warmup()
                self._shared[key] = b
            else:
                with self.pipeline.locked():  # o worker pode estar usando este mesmo backend agora
                    b.set_param("embedding", params["embedding"])
            return b
        b = create_backend(v.backend, params)
        b.load()
        if v.backend != "dsp":
            b.warmup()
        return b

    def select(self, voice_id: str, block: bool = False):
        """Carrega a voz fora da thread de áudio e troca quando estiver pronta."""
        v = self.voices[voice_id]

        def job():
            self._set_status(f"carregando {v.name}…")
            try:
                b = self._build_backend(v)
                self.pipeline.swap_backend(b)
                self.current_id = voice_id
                self._set_status(f"voz: {v.name}")
            except Exception as e:  # noqa: BLE001
                self._set_status(f"erro ao carregar {v.name}: {e}")

        if block:
            job()
        else:
            threading.Thread(target=job, daemon=True).start()

    # -- áudio ------------------------------------------------------------------------
    def start(self, input_dev, output_dev, monitor_dev=None, exclusive: bool = False):
        from .audio.devices import find_device
        from .audio.stream import AudioIO

        in_ring, out_ring = RingBuffer(self.sr), RingBuffer(self.sr)
        mon = None if monitor_dev in (None, "", "-") else find_device(monitor_dev, "output")
        mon_ring = RingBuffer(self.sr) if mon is not None else None
        self.stream = AudioIO(find_device(input_dev, "input"), find_device(output_dev, "output"), self.sr,
                              self.block, in_ring, out_ring, exclusive=exclusive,
                              monitor_dev=mon, monitor_ring=mon_ring).start()
        self.worker = RealtimeWorker(self.pipeline, in_ring, out_ring, read_block=self.block, monitor_ring=mon_ring)
        self.worker.start()
        self._set_status("rodando")

    def stop(self):
        if self.worker:
            self.worker.stop()
            self.worker.join(timeout=1)
        if self.stream is not None:
            self.stream.stop()
        self.stream = self.worker = None
        self._set_status("parado")

    def latency_text(self) -> str:
        dev = self.stream.device_latency_s if self.stream else 0.0
        r = self.pipeline.latency(dev)
        extra = f" | picotes {self.stream.underruns}" if self.stream else ""
        return f"{r.total_s * 1000:.0f} ms (RTF {r.rtf_p99:.2f}){extra}"

    def wait_ready(self, timeout=60):
        t0 = time.time()
        while self.status.startswith("carregando") and time.time() - t0 < timeout:
            time.sleep(0.05)
