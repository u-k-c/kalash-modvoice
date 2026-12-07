"""Backend MeanVC 2 (ASLP-lab, Apache-2.0): streaming zero-shot, 18M parâmetros, roda em CPU.

Uma voz = um vetor de 256 números (embedding de locutor, arquivo .npy). Por isso o catálogo
pode ter dezenas de vozes com custo quase zero, e vozes sintéticas saem de misturas de vetores.

Integração: usamos o runtime oficial (`third_party/MeanVC2/runtime/run_rt.py`) com dois ajustes:
1. o embedding vem de um .npy pré-calculado (não carregamos WavLM/ECAPA, ~1,2 GB, em tempo real);
2. a interpolação BN->frames do DiT é proporcional ao número de frames novos (o original assume
   blocos fixos de 160 ms). Isso permite alimentar 80 ms por vez no modelo de 40 ms.

Latência esperada (modelo 40ms): ~80 ms de entrada + 40 ms de futuro + processamento.
Limite: saída 16 kHz. Treino do ASR em zh/en: validar a inteligibilidade em português.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from .base import BackendInfo, VoiceBackend

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HOME = Path(os.environ.get("MODVOICE_MEANVC2", ROOT / "third_party" / "MeanVC2"))

# hop de entrada (amostras @16k) = passo do ASR streaming de cada modelo
HOPS = {"40ms": 1280, "120ms": 2560}
ALGO = {"40ms": 0.040, "120ms": 0.040}  # janela de futuro do DiT


def _import_runtime(home: Path):
    rt = str(home / "runtime")
    if rt not in sys.path:
        sys.path.insert(0, rt)
    import run_rt  # noqa: E402

    return run_rt


def make_runner(home: Path, embedding: np.ndarray, model: str, device: str):
    import torch
    import torch.nn.functional as F

    run_rt = _import_runtime(home)
    emb = torch.from_numpy(np.asarray(embedding, dtype=np.float32).reshape(1, -1))

    class Runner(run_rt.VCRunner):
        def __init__(self):
            orig_init, orig_extract = run_rt.init_speaker_model, run_rt.extract_embedding
            run_rt.init_speaker_model = lambda *a, **k: None
            run_rt.extract_embedding = lambda *a, **k: emb.to(device)
            try:
                super().__init__(target_wav="<embedding>", device=device, model=model)
            finally:
                run_rt.init_speaker_model, run_rt.extract_embedding = orig_init, orig_extract

        def set_embedding(self, e: np.ndarray):
            import torch as _t
            self.vc_spk_emb = _t.from_numpy(np.asarray(e, np.float32).reshape(1, -1)).to(device)
            with _t.no_grad():
                self.vc_gtm_kv = self.vc.gtm(self.vc_spk_emb)

    # interpolação proporcional: N frames BN novos -> 4N frames do DiT (BN a 40 ms, DiT a 10 ms)
    orig_interp = F.interpolate

    def interp(x, size=None, **kw):
        if size == 17 and x.dim() == 3:  # chamada de _encode_chunk (vc_chunk + 1)
            size = 4 * (x.shape[-1] - 1) + 1
        return orig_interp(x, size=size, **kw)

    import types

    shim = types.ModuleType("F_modvoice")
    shim.__dict__.update({k: v for k, v in F.__dict__.items() if not k.startswith("__")})
    shim.interpolate = interp
    run_rt.F = shim
    return Runner()


class MeanVC2Backend(VoiceBackend):
    name = "meanvc2"

    def __init__(self, embedding: str | None = None, model: str = "40ms", device: str | None = None,
                 home: str | None = None, reference_wav: str | None = None, **_):
        self.embedding_path = embedding
        self.reference_wav = reference_wav
        self.model = model
        self.device = device
        self.home = Path(home) if home else DEFAULT_HOME
        self.hop = HOPS[model]
        self.runner = None

    def info(self) -> BackendInfo:
        return BackendInfo(sample_rate=16000, hop=self.hop, streaming=True,
                           algorithmic_latency_s=ALGO[self.model])

    def load(self):
        import torch

        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = dev
        if self.embedding_path and Path(self.embedding_path).exists():
            emb = np.load(self.embedding_path)
        elif self.reference_wav:
            emb = extract_embedding(self.reference_wav, self.home, dev)
        else:
            raise FileNotFoundError(f"Embedding não encontrado: {self.embedding_path}. Rode tools/build_voices.py")
        cwd = os.getcwd()
        os.chdir(self.home)  # o runtime resolve alguns caminhos relativos à raiz
        try:
            self.runner = make_runner(self.home, emb, self.model, dev)
        finally:
            os.chdir(cwd)

    def set_param(self, key, value):
        """Troca de voz instantânea: mesmo modelo, só muda o embedding."""
        if key != "embedding":
            raise KeyError(key)
        self.embedding_path = value
        self.runner.set_embedding(np.load(value))
        self.reset()

    def reset(self):
        if self.runner is not None:
            self.runner._init_cache()

    def process(self, x: np.ndarray) -> np.ndarray:
        # Devolve o que o modelo produziu (tamanho variável, às vezes nada). Não completamos com
        # silêncio aqui: o JitterBuffer da saída absorve as rajadas sem abrir buracos no áudio.
        y = self.runner.process_chunk(x.astype(np.float32))
        return np.zeros(0, dtype=np.float32) if y is None else y.astype(np.float32)


def extract_embedding(wav_path: str, home: Path = DEFAULT_HOME, device: str = "cpu") -> np.ndarray:
    """Gera o embedding (256) de um áudio de referência com WavLM-Large + ECAPA-TDNN (offline)."""
    _import_runtime(home)
    from src.speaker import extract_embedding as _extract, init_speaker_model

    cwd = os.getcwd()
    os.chdir(home)
    try:
        model = init_speaker_model(str(home / "preprocess/ckpts/wavlm_large_finetune.pth"), device,
                                   wavlm_config=str(home / "preprocess/ckpts/wavlm_large_cfg.pt"))
        e = _extract(model, str(Path(cwd, wav_path) if not Path(wav_path).is_absolute() else wav_path), device=device)
    finally:
        os.chdir(cwd)
    return e.detach().cpu().numpy().reshape(1, -1).astype(np.float32)
