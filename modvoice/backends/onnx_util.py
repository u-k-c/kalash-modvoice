"""Criação de sessões ONNX Runtime com o melhor provider disponível no Windows."""
from __future__ import annotations

PREFERENCE = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]


def make_session(path: str, prefer: str | None = None):
    import onnxruntime as ort

    avail = ort.get_available_providers()
    order = ([prefer] if prefer in avail else []) + [p for p in PREFERENCE if p in avail and p != prefer]
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 2  # deixa núcleos livres para o jogo/OBS
    return ort.InferenceSession(path, sess_options=so, providers=order)
