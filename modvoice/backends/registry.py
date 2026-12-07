from __future__ import annotations

from .base import VoiceBackend


def create_backend(kind: str, params: dict) -> VoiceBackend:
    if kind == "dsp":
        from .dsp import DSPBackend
        return DSPBackend(**params)
    if kind == "rvc_onnx":
        from .rvc_onnx import RVCOnnxBackend
        return RVCOnnxBackend(**params)
    if kind == "rvc_torch":
        from .rvc_torch import RVCTorchBackend
        return RVCTorchBackend(**params)
    if kind == "meanvc2":
        from .meanvc2 import MeanVC2Backend
        return MeanVC2Backend(**params)
    if kind == "beatrice":
        from .beatrice import BeatriceBackend
        return BeatriceBackend(**params)
    raise ValueError(f"Backend desconhecido: {kind}")
