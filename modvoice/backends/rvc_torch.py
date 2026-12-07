"""Backend RVC v2 via runtime oficial (RVC-Project, MIT) em PyTorch, com CUDA graphs.

É o caminho de MAIOR QUALIDADE (40/48 kHz) para vozes treinadas (dubladores contratados,
modelos autorizados). O projeto oficial relata 170 ms ponta a ponta (90 ms com ASIO).
O backend `rvc_onnx` continua como alvo de otimização (TensorRT/DirectML) depois.

Requer `third_party/rvc` (clone do RVC-Project) com assets/hubert e assets/rmvpe baixados
por tools/setup_models.py.
"""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soxr

from .base import BackendInfo, VoiceBackend

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOME = Path(os.environ.get("MODVOICE_RVC", ROOT / "third_party" / "rvc"))


@contextmanager
def _in_dir(path: Path):
    cwd = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(cwd)


class RVCTorchBackend(VoiceBackend):
    name = "rvc_torch"

    def __init__(self, pth_path: str, index_path: str = "", index_rate: float = 0.0, transpose: float = 0.0,
                 formant: float = 0.0, hop_s: float = 0.10, context_s: float = 0.50, f0method: str = "rmvpe",
                 half: bool = True, home: str | None = None, sample_rate: int | None = None, **_):
        self.pth_path, self.index_path, self.index_rate = pth_path, index_path, index_rate
        self.transpose, self.formant, self.f0method = transpose, formant, f0method
        self.hop_s, self.context_s = hop_s, context_s
        self.half = half
        self.home = Path(home) if home else DEFAULT_HOME
        self.sr = sample_rate or 40000  # corrigido no load() com a taxa real do modelo
        self.rvc = None

    def _frames(self, seconds: float) -> int:
        zc = self.sr // 100
        return int(round(seconds * self.sr / zc)) * zc

    def info(self) -> BackendInfo:
        return BackendInfo(sample_rate=self.sr, hop=self._frames(self.hop_s), streaming=False,
                           context=self._frames(self.context_s))

    def load(self):
        import torch

        if str(self.home) not in sys.path:
            sys.path.insert(0, str(self.home))
        cuda = torch.cuda.is_available()
        cfg = SimpleNamespace(device=torch.device("cuda" if cuda else "cpu"), is_half=self.half and cuda)
        with _in_dir(self.home):
            from infer.rtrvc import RVC

            self.rvc = RVC(self.transpose, self.formant, str(Path(self.pth_path).resolve()),
                           str(Path(self.index_path).resolve()) if self.index_path else "",
                           self.index_rate, cfg)
        self.sr = int(self.rvc.tgt_sr)
        self.torch = torch
        self.device = cfg.device

    def warmup(self):
        with _in_dir(self.home):  # RMVPE é carregado preguiçosamente na 1a inferência
            super().warmup()

    def set_param(self, key, value):
        if key == "transpose":
            self.rvc.change_key(float(value))
        elif key == "formant":
            self.rvc.change_formant(float(value))
        elif key == "index_rate":
            self.rvc.change_index_rate(float(value))
        else:
            raise KeyError(key)

    def process(self, window: np.ndarray) -> np.ndarray:
        zc = self.sr // 100
        i = self.info()
        tail = len(window) - i.context - i.hop  # cauda do SOLA (múltiplo de 10 ms)
        x16 = soxr.resample(window, self.sr, 16000, quality="HQ").astype(np.float32)
        t = self.torch.from_numpy(x16).to(self.device)
        y = self.rvc.infer(t, i.hop * 160 // zc, i.context // zc, (i.hop + tail) // zc, self.f0method)
        y = y.detach().float().cpu().numpy()
        out = np.zeros(len(window), dtype=np.float32)
        n = min(len(y), len(window))
        out[-n:] = y[-n:]
        return out
