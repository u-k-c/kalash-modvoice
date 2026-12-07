"""Contrato comum de todos os motores de voz (DSP, RVC, Beatrice, MeanVC2...).

Dois modos:
- streaming=True: o backend guarda estado e converte bloco a bloco (DSP, Beatrice, MeanVC2).
  process(hop) -> o que ficou pronto (pode variar, inclusive vazio). Sem contexto, sem SOLA.
- streaming=False: modelo "por janela" (RVC, Seed-VC). O pipeline envia
  contexto_esquerdo + hop + cauda_sola e o backend devolve áudio alinhado de mesmo tamanho;
  o pipeline faz SOLA (crossfade com busca de fase) para costurar os pedaços.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


@dataclass
class BackendInfo:
    sample_rate: int            # taxa interna do modelo
    hop: int                    # amostras novas por passo (na taxa do modelo)
    streaming: bool
    context: int = 0            # contexto à esquerda (só streaming=False)
    algorithmic_latency_s: float = 0.0  # lookahead intrínseco do modelo
    extra: dict = field(default_factory=dict)


class VoiceBackend(ABC):
    name: str = "base"

    @abstractmethod
    def info(self) -> BackendInfo: ...

    def load(self) -> None:
        """Carrega pesos/sessões. Chamado fora da thread de áudio."""

    def warmup(self) -> None:
        """Roda inferências vazias para alocar memória na GPU/compilar kernels."""
        i = self.info()
        n = i.hop if i.streaming else i.context + i.hop * 2
        for _ in range(3):
            self.process(np.zeros(n, dtype=np.float32))
        self.reset()

    @abstractmethod
    def process(self, x: np.ndarray) -> np.ndarray: ...

    def reset(self) -> None:
        """Limpa estado interno (troca de voz, silêncio longo)."""

    def set_param(self, key: str, value) -> None:
        raise KeyError(key)
