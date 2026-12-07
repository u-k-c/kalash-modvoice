"""Backend RVC v2 em ONNX (padrão de qualidade para o catálogo).

Por que RVC: maior ecossistema (treino com ~10-30 min de áudio, licença MIT), 40/48 kHz,
roda em ONNX Runtime (CUDA/TensorRT/DirectML). Latência prática: 80-250 ms conforme GPU e hop.

Etapas por janela:
  áudio (taxa do modelo) -> 16 kHz -> ContentVec (768-d, 50 fps) -> interpola p/ 100 fps
                           -> RMVPE (f0 a 100 fps) -> transposição -> f0 grosso (1..255)
  [feats, f0] -> sintetizador RVC (ONNX exportado) -> áudio na taxa do modelo

TODO(validar): nomes de entrada/saída variam entre exportadores (RVC WebUI vs w-okada).
`_synth_inputs` tenta casar pelos nomes; ajuste ao exportar os primeiros modelos.
TODO(qualidade): blend com índice de features (index_rate) usando kNN em numpy/faiss.
"""
from __future__ import annotations

import numpy as np
import soxr

from .base import BackendInfo, VoiceBackend
from .onnx_util import make_session

F0_MIN, F0_MAX = 50.0, 1100.0
MEL_MIN = 1127 * np.log(1 + F0_MIN / 700)
MEL_MAX = 1127 * np.log(1 + F0_MAX / 700)


def coarse_f0(f0: np.ndarray) -> np.ndarray:
    mel = 1127 * np.log(1 + f0 / 700)
    mel = np.where(mel > 0, (mel - MEL_MIN) * 254 / (MEL_MAX - MEL_MIN) + 1, mel)
    return np.clip(np.rint(mel), 1, 255).astype(np.int64)


class RVCOnnxBackend(VoiceBackend):
    name = "rvc_onnx"

    def __init__(self, synth_path: str, contentvec_path: str, rmvpe_path: str, sample_rate: int = 48000,
                 hop_s: float = 0.12, context_s: float = 0.6, transpose: float = 0.0, speaker_id: int = 0,
                 provider: str | None = None):
        self.paths = (synth_path, contentvec_path, rmvpe_path)
        self.sr = sample_rate
        self.hop = int(hop_s * sample_rate)
        self.context = int(context_s * sample_rate)
        self.transpose = transpose
        self.sid = speaker_id
        self.provider = provider
        self.synth = self.cvec = self.rmvpe = None

    def info(self) -> BackendInfo:
        return BackendInfo(sample_rate=self.sr, hop=self.hop, streaming=False, context=self.context)

    def load(self):
        s, c, r = self.paths
        self.synth, self.cvec, self.rmvpe = (make_session(p, self.provider) for p in (s, c, r))

    def set_param(self, key, value):
        if key == "transpose":
            self.transpose = float(value)
        else:
            raise KeyError(key)

    # -- etapas ----------------------------------------------------------------------
    def _content(self, x16: np.ndarray) -> np.ndarray:
        name = self.cvec.get_inputs()[0].name
        feats = self.cvec.run(None, {name: x16[None, None, :].astype(np.float32)})[0]  # [1, T50, 768]
        return np.repeat(feats, 2, axis=1)  # 50 fps -> 100 fps (RVC v2)

    def _f0(self, x16: np.ndarray, frames: int) -> np.ndarray:
        name = self.rmvpe.get_inputs()[0].name
        f0 = self.rmvpe.run(None, {name: x16[None, :].astype(np.float32)})[0].reshape(-1)
        f0 = np.interp(np.linspace(0, len(f0) - 1, frames), np.arange(len(f0)), f0)
        return (f0 * 2 ** (self.transpose / 12)).astype(np.float32)

    def _synth_inputs(self, feats, f0):
        T = feats.shape[1]
        by_name = {
            "feats": feats.astype(np.float32), "phone": feats.astype(np.float32),
            "p_len": np.array([T], dtype=np.int64), "phone_lengths": np.array([T], dtype=np.int64),
            "pitch": coarse_f0(f0)[None, :], "pitchf": f0[None, :], "nsff0": f0[None, :],
            "sid": np.array([self.sid], dtype=np.int64), "ds": np.array([self.sid], dtype=np.int64),
            "rnd": np.random.randn(1, 192, T).astype(np.float32),
        }
        return {i.name: by_name[i.name] for i in self.synth.get_inputs()}

    def process(self, window: np.ndarray) -> np.ndarray:
        x16 = soxr.resample(window, self.sr, 16000, quality="HQ")
        feats = self._content(x16)
        f0 = self._f0(x16, feats.shape[1])
        y = self.synth.run(None, self._synth_inputs(feats, f0))[0].reshape(-1)
        # alinha ao tamanho da janela (o sintetizador gera hop_size * T amostras)
        if len(y) >= len(window):
            return y[-len(window):]
        return np.concatenate([np.zeros(len(window) - len(y), dtype=np.float32), y])
