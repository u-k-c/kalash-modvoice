import numpy as np

from modvoice.audio.jitter import JitterBuffer
from modvoice.audio.ringbuffer import RingBuffer
from modvoice.engine.pipeline import VoicePipeline, soft_limit
from modvoice.engine.preprocess import NoiseGate
from modvoice.backends.dsp import DSPBackend

SR = 48000


def test_jitter_buffer_absorbs_bursty_producer():
    """Produtor entrega 100 ms de uma vez a cada 100 ms com atraso variável; a saída não pode picotar."""
    rng = np.random.default_rng(1)
    ring = RingBuffer(SR)
    jb = JitterBuffer(ring, SR, target_s=0.020)
    block, hop = 256, 4800
    out = np.zeros(block, np.float32)
    t_play = 0  # amostras tocadas
    k = 1
    arrival = lambda k: k * hop + int(rng.uniform(0.015, 0.035) * SR)  # noqa: E731  inferência 15-35 ms
    next_arrival = arrival(k)
    while t_play < SR * 20:
        while t_play >= next_arrival:
            ring.write(np.ones(hop, np.float32))
            k += 1
            next_arrival = arrival(k)
        jb.read(block, out)
        t_play += block
        if t_play == 10 * SR // block * block:
            early = jb.underruns
    assert jb.underruns == early  # depois de se adaptar (primeiros segundos), zero picotes
    assert jb.skipped == 0  # rajadas não podem ser confundidas com deriva
    assert early <= 5  # poucas faltas enquanto o alvo se ajusta
    assert jb.target_s <= 0.08


def test_jitter_buffer_caps_latency_drift():
    ring = RingBuffer(SR)
    jb = JitterBuffer(ring, SR, target_s=0.02, slack_s=0.06)
    ring.write(np.ones(int(0.5 * SR), np.float32))  # 500 ms acumulados (deriva de relógio)
    out = np.zeros(256, np.float32)
    for _ in range(3 * SR // 256):  # o produtor continua no mesmo ritmo (janela de 2 s)
        ring.write(np.ones(256, np.float32))
        jb.read(256, out)
    assert ring.available <= int(0.09 * SR)


def test_soft_limit_never_exceeds_full_scale():
    y = soft_limit(np.linspace(-3, 3, 1000).astype(np.float32))
    assert np.abs(y).max() <= 1.0
    x = np.array([0.1, -0.5], np.float32)
    assert np.allclose(soft_limit(x), x)


def test_gate_uses_vad_and_holds_word_tails():
    g = NoiseGate(SR, hold_s=0.25)
    loud_noise = np.full(480, 0.05, np.float32)  # alto, mas o VAD diz que não é fala
    assert np.abs(g(loud_noise, vad=0.05)).max() == 0.0
    quiet_speech = np.full(480, 0.004, np.float32)  # sussurro (-48 dB) com VAD alto
    g(quiet_speech, vad=0.9)
    assert g.is_open
    for _ in range(20):  # 200 ms de silêncio: ainda dentro do hold
        g(np.zeros(480, np.float32), vad=0.0)
    assert g.is_open


def test_voice_switch_fades_in_without_click():
    p = VoicePipeline(DSPBackend([]), device_sr=SR, gate=False)
    p.swap_backend(DSPBackend([{"fx": "gain", "db": 0}]))
    t = np.arange(4800) / SR
    y = p.feed((0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    assert np.abs(y[:48]).max() < 0.05      # começa em silêncio (fade-in)
    assert np.abs(y[-480:]).max() > 0.3     # depois de 30 ms, volume cheio


def test_settings_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    from modvoice.settings import Settings
    s = Settings.load()
    s.favorites = ["robo", "radio"]; s.voice = "robo"
    s.save()
    assert Settings.load().favorites == ["robo", "radio"]
