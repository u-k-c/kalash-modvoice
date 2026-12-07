import json
from pathlib import Path

import numpy as np
import pytest

from modvoice.audio.ringbuffer import RingBuffer
from modvoice.backends.base import BackendInfo, VoiceBackend
from modvoice.backends.dsp import DSPBackend, PitchShifter
from modvoice.catalog.schema import CatalogError, Voice, load_catalog
from modvoice.engine.pipeline import VoicePipeline
from modvoice.engine.sola import SolaStitcher

ROOT = Path(__file__).resolve().parent.parent
SR = 48000


def tone(f, secs=1.0, sr=SR):
    t = np.arange(int(secs * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32)


def dominant_freq(x, sr=SR):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.fft.rfftfreq(len(x), 1 / sr)[np.argmax(spec)]


def test_ringbuffer_wrap_and_overflow():
    rb = RingBuffer(8)
    rb.write(np.arange(6, dtype=np.float32))
    out = np.zeros(4, np.float32); rb.read(4, out)
    assert list(out) == [0, 1, 2, 3]
    assert rb.write(np.arange(10, dtype=np.float32)) == 4  # descarta as mais antigas
    out = np.zeros(8, np.float32)
    assert rb.read(8, out) == 8
    assert list(out) == [2, 3, 4, 5, 6, 7, 8, 9]


@pytest.mark.parametrize("semi", [-7, -4, 4, 9])
def test_pitch_shifter_moves_frequency(semi):
    ps = PitchShifter(SR, semi)
    x = tone(220, 1.0)
    y = np.concatenate([ps(x[i:i + 256]) for i in range(0, len(x), 256)])
    got = dominant_freq(y[SR // 4:])
    assert got == pytest.approx(220 * 2 ** (semi / 12), rel=0.04)


def test_sola_is_seamless_on_identity():
    hop, fade, search = 480, 240, 240
    s = SolaStitcher(hop, fade, search)
    x = tone(200, 1.0)
    win = hop + s.tail_len
    out = [s.process(x[i:i + win]) for i in range(0, len(x) - win, hop)]
    y = np.concatenate(out)
    ref = x[: len(y)]
    assert np.max(np.abs(y - ref)) < 0.02  # modelo identidade -> reconstrução quase perfeita


class Identity(VoiceBackend):
    def __init__(self, streaming):
        self.s = streaming

    def info(self):
        return BackendInfo(sample_rate=40000, hop=4800, streaming=self.s, context=8000)

    def process(self, x):
        return x


@pytest.mark.parametrize("streaming", [True, False])
def test_pipeline_resampling_keeps_signal(streaming):
    p = VoicePipeline(Identity(streaming), device_sr=SR, gate=False)
    x = tone(300, 2.0)
    y = np.concatenate([p.feed(x[i:i + 256]) for i in range(0, len(x), 256)])
    assert len(y) > SR  # produz áudio contínuo
    assert dominant_freq(y[SR // 2:]) == pytest.approx(300, rel=0.02)
    assert p.latency().rtf_p99 < 1.0


def test_all_dsp_voices_are_realtime():
    voices = load_catalog(ROOT / "voices" / "catalog.json", commercial_build=False)
    dsp = [v for v in voices.values() if v.backend == "dsp"]
    assert len(dsp) >= 12
    for v in dsp:
        p = VoicePipeline(DSPBackend(**v.params), device_sr=SR, gate=False)
        x = tone(150, 1.0)
        for i in range(0, len(x), 256):
            y = p.feed(x[i:i + 256])
            assert np.all(np.isfinite(y))
        assert p.latency().rtf_p99 < 0.5, v.id


def test_catalog_rejects_real_person_without_consent():
    v = Voice(id="x", name="x", category="c", backend="rvc_onnx", params={}, source_type="contracted_actor",
              license="Proprietary", commercial_use=True, real_person=True)
    with pytest.raises(CatalogError):
        v.validate()


def test_catalog_rejects_noncommercial_in_commercial_build(tmp_path):
    bad = {"version": 1, "voices": [dict(id="nc", name="nc", category="c", backend="dsp", params={"chain": []},
                                         source_type="dataset_speaker", license="CC-BY-NC-4.0", commercial_use=False)]}
    f = tmp_path / "c.json"; f.write_text(json.dumps(bad))
    with pytest.raises(CatalogError):
        load_catalog(f, commercial_build=True)
    assert "nc" in load_catalog(f, commercial_build=False)
