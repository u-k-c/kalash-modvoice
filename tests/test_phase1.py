import numpy as np

from modvoice.backends.meanvc2 import MeanVC2Backend
from modvoice.engine.denoise import RNNoiseDenoiser
from modvoice.engine.pipeline import VoicePipeline
from modvoice.session import VoiceSession


def test_rnnoise_reduces_noise_keeps_length():
    rng = np.random.default_rng(0)
    d = RNNoiseDenoiser(48000)
    noise = (0.05 * rng.standard_normal(48000)).astype(np.float32)
    out = np.concatenate([d(noise[i:i + 256]) for i in range(0, len(noise), 256)])
    assert len(out) == len(noise)
    assert np.sqrt(np.mean(out[24000:] ** 2)) < 0.5 * np.sqrt(np.mean(noise ** 2))


class FakeRunner:
    """Imita o runtime do MeanVC2: devolve em rajadas e com atraso inicial."""
    def __init__(self):
        self.buf = np.zeros(0, np.float32)
        self.calls = 0

    def process_chunk(self, x):
        self.calls += 1
        self.buf = np.concatenate([self.buf, x])
        if self.calls < 3 or len(self.buf) < 640:
            return None
        n = (len(self.buf) // 640) * 640
        y, self.buf = self.buf[:n], self.buf[n:]
        return y

    def _init_cache(self):
        self.__init__()


def test_meanvc2_adapter_streams_fixed_hops():
    b = MeanVC2Backend(embedding="x.npy", model="40ms")
    b.runner = FakeRunner()
    p = VoicePipeline(b, device_sr=48000, gate=False)
    t = np.arange(48000 * 2) / 48000
    x = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    y = np.concatenate([p.feed(x[i:i + 256]) for i in range(0, len(x), 256)])
    assert abs(len(y) - len(x)) < 48000 * 0.2
    assert np.abs(y[-24000:]).max() > 0.1  # áudio chega depois do pré-buffer


def test_session_switches_dsp_voices():
    s = VoiceSession(denoise=False)
    assert len([v for v in s.voices.values() if v.backend == "dsp"]) >= 14
    s.select("robo", block=True)
    assert s.current_id == "robo"
    y = s.pipeline.feed(np.zeros(2048, np.float32))
    assert np.all(np.isfinite(y))
