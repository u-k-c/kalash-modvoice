"""Baixa motores e pesos para third_party/ (rodar no PC Windows, uma vez).

  python tools/setup_models.py --all
  python tools/setup_models.py --meanvc2 --rvc --samples

Fontes (todas com licença permissiva ou termos do autor):
  MeanVC2  github ASLP-lab/MeanVC2 + hf ASLP-lab/MeanVC2 (Apache-2.0)
  WavLM    github microsoft/unilm release (MIT)       -> só para gerar embeddings de voz
  ECAPA    Google Drive do MeanVC2 (wavlm_large_finetune.pth)
  RVC      github RVC-Project/... + hf lj1995/VoiceConversionWebUI (MIT)
  Amostras hf wok000/vcclient_model (vozes autorizadas pelos donos; ver termos no catálogo)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TP = ROOT / "third_party"
MEANVC2_REPO = "https://github.com/ASLP-lab/MeanVC2"
RVC_REPO = "https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI"
ECAPA_GDRIVE_ID = "1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP"


def run(cmd, cwd=None):
    print("+", " ".join(map(str, cmd)))
    subprocess.check_call(cmd, cwd=cwd)


def clone(url: str, dest: Path):
    if dest.exists():
        print(f"[skip] {dest}")
        return
    run(["git", "clone", "--depth", "1", url, str(dest)])


def setup_meanvc2():
    home = TP / "MeanVC2"
    clone(MEANVC2_REPO, home)
    run([sys.executable, "initialization.py", "--task", "all"], cwd=home)
    ft = home / "preprocess/ckpts/wavlm_large_finetune.pth"
    if not ft.exists():
        try:
            import gdown
        except ImportError:
            run([sys.executable, "-m", "pip", "install", "gdown"])
            import gdown
        gdown.download(id=ECAPA_GDRIVE_ID, output=str(ft), quiet=False)
    for p in ("ckpts/pretrained_models/meanvc2_40ms_40ms.safetensors", "ckpts/vocos/vocos.pt",
              "preprocess/ckpts/fastu2pp_80ms.pt", "preprocess/ckpts/wavlm_large_cfg.pt", str(ft.relative_to(home))):
        print(("[ok]   " if (home / p).exists() else "[FALTA] ") + p)


def setup_rvc():
    from huggingface_hub import hf_hub_download, snapshot_download

    home = TP / "rvc"
    clone(RVC_REPO, home)
    snapshot_download("lj1995/VoiceConversionWebUI", allow_patterns=["hubert_base/*"], local_dir=home / "assets")
    hf_hub_download("lj1995/VoiceConversionWebUI", "rmvpe.pt", local_dir=home / "assets" / "rmvpe")
    hf_hub_download("lj1995/VoiceConversionWebUI", "rmvpe.onnx", local_dir=home / "assets" / "rmvpe")


def setup_samples():
    """Modelos RVC de demonstração autorizados pelos donos das vozes (uso com restrições)."""
    from huggingface_hub import hf_hub_download, list_repo_files

    repo = "wok000/vcclient_model"
    dest = ROOT / "voices" / "rvc_samples"
    dest.mkdir(parents=True, exist_ok=True)
    files = list_repo_files(repo)
    wanted = [f for f in files if f.lower().endswith((".pth", ".index", ".json", ".txt", ".md"))
              and any(k in f.lower() for k in ("tsukuyomi", "amitaro", "kikoto", "mahiro"))]
    print("arquivos encontrados:", *wanted, sep="\n  ")
    for f in wanted:
        hf_hub_download(repo, f, local_dir=dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--meanvc2", action="store_true")
    ap.add_argument("--rvc", action="store_true")
    ap.add_argument("--samples", action="store_true")
    a = ap.parse_args()
    TP.mkdir(exist_ok=True)
    if not shutil.which("git"):
        sys.exit("git não encontrado (winget install Git.Git)")
    if a.all or a.meanvc2:
        setup_meanvc2()
    if a.all or a.rvc:
        setup_rvc()
    if a.all or a.samples:
        setup_samples()


if __name__ == "__main__":
    main()
