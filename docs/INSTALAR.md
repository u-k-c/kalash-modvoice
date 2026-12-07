# Instalar e rodar no Windows (desenvolvimento)

Requisitos: Windows 10/11 x64, Python 3.12, Git, ~10 GB livres. GPU NVIDIA recomendada (RVC); MeanVC2 e DSP rodam em CPU.

```powershell
cd KALASH-ModVoice
py -3.12 -m venv .venv; .venv\Scripts\activate
python -m pip install -U pip

# PyTorch: escolha UM
pip install torch==2.7.1+cu128 torchaudio==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128   # RTX 50xx
pip install torch==2.7.1+cu118 torchaudio==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118   # RTX 20/30/40
pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cpu                 # sem NVIDIA

pip install -e ".[neural,dev,build]"
python tools\setup_models.py --all              # MeanVC2, RVC, amostras autorizadas
python tools\build_voices.py --kokoro --blends --rvc-samples
python -m pytest -q
modvoice ui                                      # abre o app
```

Medir latência sem microfone: `modvoice bench --voice kk-af_heart`.
Converter um arquivo: `modvoice render --voice sint-lyra entrada.wav saida.wav`.
Gerar o instalador: `powershell -ExecutionPolicy Bypass -File installer\build.ps1`.
