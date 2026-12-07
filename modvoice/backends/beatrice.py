"""Backend Beatrice v2 (treinador MIT, fierce-cats): ~50 ms, CPU single-thread, ~35 MB.

Melhor relação latência/qualidade para PCs sem GPU. Precisa treinar um modelo por voz
(beatrice-trainer). A inferência oficial é distribuída como VST e no w-okada voice-changer.

TODO: escolher entre (a) carregar o VST via host interno, (b) portar a rede de inferência
para ONNX a partir do código de treino MIT. Validar os termos das edições de voz prontas.
"""
from __future__ import annotations

import numpy as np

from .base import BackendInfo, VoiceBackend


class BeatriceBackend(VoiceBackend):
    name = "beatrice"

    def __init__(self, model_dir: str, **_):
        self.model_dir = model_dir

    def info(self) -> BackendInfo:
        return BackendInfo(sample_rate=24000, hop=240, streaming=True, algorithmic_latency_s=0.04)

    def load(self):
        raise NotImplementedError("Integração Beatrice v2 pendente: ver docstring do módulo.")

    def process(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError
