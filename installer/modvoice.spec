# PyInstaller: gera dist/ModVoice/ (onedir). Rodar via build.ps1.
# Os motores de terceiros (third_party/) vão como código-fonte e são importados em tempo de execução,
# então as dependências deles precisam ser coletadas aqui.
from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = SPECPATH + "/.."
datas, binaries, hidden = [], [], []
for pkg in ("pyrnnoise", "soxr", "sounddevice", "_sounddevice_data", "einops", "x_transformers",
            "torchdiffeq", "safetensors", "faiss", "parselmouth", "transformers", "torchaudio", "keyboard"):
    try:
        d, b, h = collect_all(pkg)
        datas += d; binaries += b; hidden += h
    except Exception as e:
        print("[spec] ignorando", pkg, e)
hidden += collect_submodules("modvoice") + ["scipy.signal", "scipy.io.wavfile"]

datas += [(ROOT + "/voices", "voices"), (ROOT + "/third_party", "third_party")]

a = Analysis([ROOT + "/modvoice/ui.py"], pathex=[ROOT], binaries=binaries, datas=datas,
             hiddenimports=hidden, excludes=["kokoro", "misaki", "matplotlib", "wandb", "gradio"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ModVoice", console=False,
          icon=None, version=None)
coll = COLLECT(exe, a.binaries, a.datas, name="ModVoice")
