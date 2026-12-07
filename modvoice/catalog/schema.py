"""Catálogo de vozes com proveniência e licença obrigatórias.

Regra do produto: nenhuma voz entra no catálogo sem origem rastreável. Vozes de pessoas
reais exigem `consent_ref` (contrato/termo assinado). Modelos baixados de sites de
"celebridades" (comuns no Hugging Face/weights.gg) NÃO entram.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

SOURCE_TYPES = {
    "dsp",               # efeito sintético, sem pessoa por trás
    "contracted_actor",  # dublador/locutor contratado, cessão de direitos de voz
    "dataset_speaker",   # falante de dataset com licença que permite uso (ex.: CC-BY), checar termos
    "user_own_voice",    # o próprio usuário treinou/clonou a sua voz
    "synthetic_blend",   # mistura de embeddings de várias fontes licenciadas (voz que não existe)
    "open_model_voice",  # voz de modelo aberto com licença permissiva (ex.: Kokoro-82M, Apache-2.0)
    "authorized_character",  # personagem cuja dona liberou modelos de voz, com termos próprios
}


class CatalogError(ValueError):
    pass


@dataclass
class Voice:
    id: str
    name: str
    category: str
    backend: str
    params: dict
    source_type: str
    license: str
    commercial_use: bool
    real_person: bool = False
    consent_ref: str | None = None
    attribution: str | None = None
    files: dict[str, str] = field(default_factory=dict)  # nome -> sha256 esperado
    tags: list[str] = field(default_factory=list)

    def validate(self, commercial_build: bool = True):
        if self.source_type not in SOURCE_TYPES:
            raise CatalogError(f"{self.id}: source_type inválido {self.source_type!r}")
        if self.real_person and not self.consent_ref:
            raise CatalogError(f"{self.id}: voz de pessoa real sem consent_ref")
        if commercial_build and not self.commercial_use:
            raise CatalogError(f"{self.id}: licença não permite uso comercial ({self.license})")

    def verify_files(self, root: Path):
        for rel, digest in self.files.items():
            p = root / rel
            if not p.exists():
                raise CatalogError(f"{self.id}: arquivo ausente {p}")
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            if digest and h != digest:
                raise CatalogError(f"{self.id}: hash diferente em {p}")


def load_catalog(path: str | Path, commercial_build: bool = True) -> dict[str, Voice]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    voices = {}
    for raw in data["voices"]:
        v = Voice(**raw)
        v.validate(commercial_build)
        if v.id in voices:
            raise CatalogError(f"id duplicado: {v.id}")
        voices[v.id] = v
    return voices
