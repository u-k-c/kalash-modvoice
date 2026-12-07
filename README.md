# KALASH ModVoice

Alterador de voz em tempo real (Windows primeiro). Leia **[docs/ARQUITETURA.md](docs/ARQUITETURA.md)** para a pesquisa, as escolhas de modelo e o roteiro.

## Rodar o protótipo (Windows, Python 3.10+)

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -e ".[cpu,dev]"          # ou .[gpu-nvidia] / .[gpu-directml]
# instale o VB-CABLE (https://vb-audio.com/Cable/) para ter o microfone virtual
modvoice devices                     # lista microfones e saídas WASAPI
modvoice voices                      # catálogo
modvoice run --voice robo --input "Microfone" --output "CABLE Input"
```

No Discord/OBS/jogo, escolha **CABLE Output** como microfone.

Sem placa de som: `modvoice bench --voice demonio` mede latência e RTF; `modvoice render --voice radio entrada.wav saida.wav` processa um arquivo.

## Atalhos

- Funcionam com o jogo em foco: `Ctrl+Shift+1` a `0` (favoritos 1 a 10), `Ctrl+Shift+N` (voz natural), `Ctrl+Shift+M` (mudo).
- Com a janela do app em foco: `F1` a `F12` e `Esc` (voz natural).

## Estrutura

```
modvoice/
  audio/      ring buffer, dispositivos WASAPI, stream full-duplex
  engine/     pipeline, SOLA, pré-processamento, medição de latência
  backends/   dsp, meanvc2, rvc_torch (prontos); rvc_onnx e beatrice (próxima fase)
  catalog/    schema do catálogo com licença e consentimento obrigatórios
voices/catalog.json   catálogo (DSP + neurais geradas no PC)
tools/                setup_models.py, build_voices.py
installer/            PyInstaller + Inno Setup
tests/                pytest
```

## Status (fase 1)

- Motor tempo real, 14 vozes DSP, RNNoise, interface (`modvoice ui`), troca de voz a quente.
- MeanVC2: 20 vozes de modelo aberto (Kokoro, Apache-2.0) + 10 sintéticas, geradas por `tools/build_voices.py`.
- RVC (runtime oficial, PyTorch + CUDA graphs) para modelos treinados/autorizados.
- Instalador: `installer/build.ps1` (PyInstaller + Inno Setup + VB-CABLE).
- Instalação de desenvolvimento: [docs/INSTALAR.md](docs/INSTALAR.md).
