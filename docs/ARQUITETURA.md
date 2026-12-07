# KALASH ModVoice: pesquisa e arquitetura

Premissa: **desktop, Windows primeiro** (a plataforma não foi especificada; é onde estão jogos, Discord e OBS). macOS vem depois reaproveitando o motor.

## 1. Resumo da decisão

| Camada | Escolha | Por quê |
|---|---|---|
| Vozes de efeito (robô, rádio, monstro…) | DSP próprio | ~15–35 ms, qualquer CPU, sem questão de direitos |
| Vozes humanas realistas (catálogo principal) | **RVC v2 em ONNX** (40/48 kHz) | Melhor qualidade em tempo real com ecossistema maduro, licença MIT, treina com 10–30 min de áudio |
| Modo "PC sem GPU" | **Beatrice v2** | ~50 ms em CPU single-thread, ~35 MB por modelo, treinador MIT |
| Criar voz sem treino (zero-shot, "clonar minha voz") | **MeanVC 2** | Apache-2.0, 18M parâmetros, ~110 ms em 1 núcleo de CPU (saída 16 kHz) |
| Inferência | ONNX Runtime: TensorRT/CUDA (NVIDIA), DirectML (AMD/Intel) | Um formato, todos os GPUs do Windows |
| Microfone virtual | Fase 1: VB-CABLE embutido; Fase 2: driver próprio | Ver seção 5 |
| Supressão de ruído | DeepFilterNet3 / RNNoise antes do modelo | VC transforma ruído em artefato metálico |

**Meta de latência ponta a ponta (fala → Discord):** DSP < 40 ms; RVC < 150 ms numa RTX 3060; Beatrice ~50–80 ms em CPU.

## 2. Estado da arte (pesquisado em dez/2026)

| Sistema | Tipo | Latência relatada | Qualidade / notas | Licença |
|---|---|---|---|---|
| RVC v2 | por voz treinada (HuBERT/ContentVec + f0 + vocoder NSF) | blocos de 0,2–0,5 s no uso típico; 80–250 ms otimizado com ONNX/TensorRT | Padrão de fato da comunidade, 48 kHz | MIT |
| w-okada voice-changer | cliente/servidor que roda RVC, Beatrice v2, so-vits-svc, DDSP-SVC | depende do modelo | Referência de UX e de pipeline (SOLA, troca de modelo) | ver repositório (Beatrice JVS **não** é MIT) |
| Beatrice v2 | por voz treinada, streaming leve | ~50 ms (medido pelo autor) | Muito boa para o custo; distribuída como VST | treinador MIT; edições de voz prontas têm termos próprios |
| Seed-VC (v1 tiny / v2) | zero-shot por difusão | 430 ms numa RTX 3060 Laptop (bloco 0,18 s) | Excelente semelhança, lento demais para conversa | verificar no repositório antes de usar |
| MeanVC 2 (jun/2026) | zero-shot streaming, mean flows (1 passo) | 110 ms em 1 núcleo EPYC, chunk 40 ms | 16 kHz; pesos e código publicados | Apache-2.0 |
| LLVC (Koe AI) | streaming leve em CPU | baixa (paper) | qualidade inferior a RVC | MIT |
| RT-VC / StreamVC | zero-shot streaming | 61 ms / 71 ms em CPU | **sem código/pesos públicos** | n/a |
| Comerciais (Voicemod, Voice.ai, Dubbing AI, Sonarworks SoundID VoiceAI) | proprietários | anúncios de < 30 ms (Dubbing AI) | servem de benchmark de UX | n/a |

Conclusão: para **"máxima qualidade + instantâneo"** hoje não existe um único modelo aberto que vença em tudo. A estratégia profissional é ter **vários motores atrás de uma interface única** e escolher por voz e por hardware, que é o que este esqueleto faz.

## 3. Pipeline de áudio

```
 Microfone ─► [callback WASAPI, 48 kHz, 128–256 amostras] ─► ring buffer
                                                              │
                     thread worker (prioridade alta) ◄────────┘
                     passa-altas 70 Hz ► noise gate ► (DeepFilterNet)
                     reamostragem streaming (soxr) ► modelo
                       • streaming (DSP/Beatrice/MeanVC2): bloco a bloco
                       • janela (RVC): contexto 0,6 s + hop 0,12 s ► SOLA (busca de fase + crossfade)
                     reamostragem de volta ► controle de deriva (máx. 250 ms de fila)
                                                              │
 Mic virtual (CABLE Input) ◄─ ring buffer ◄─ callback ◄───────┘   (+ retorno opcional no fone)
```

Regras de tempo real (revisadas dez/2026):
- Entrada e saída são **streams separados** (cada placa com seu relógio); no modo compartilhado o WASAPI converte a taxa automaticamente.
- A saída passa por um **buffer anti-picotes** adaptativo (`audio/jitter.py`): começa com 20 ms, sobe 5 ms a cada falta, desce só quando há folga medida, e corrige deriva de relógio olhando o mínimo de áudio guardado em janelas de 2 s.
- O gate usa a **probabilidade de fala do RNNoise** (abre para sussurro, fica fechado para teclado) com hold de 250 ms.
- Saída com **limitador suave** e **fade-in de 30 ms** ao trocar de voz.

1. O callback de áudio nunca aloca, nunca bloqueia, nunca chama o modelo.
2. Toda troca de voz carrega e aquece o modelo fora do caminho crítico (`swap_backend`).
3. Se o processamento atrasar, descartamos amostras em vez de deixar a latência crescer.
4. Latência é medida e exibida separada em driver / bloco / algoritmo / processamento (`engine/latency.py`).

Orçamento de latência típico do RVC numa GPU média: driver 10 ms + hop 120 ms + SOLA 22 ms + inferência ~30 ms ≈ 180 ms. Para baixar: hop 60–80 ms com TensorRT FP16, ContentVec menor, RMVPE em FP16.

## 4. GPU / CPU e formato de modelo

- **Formato único:** `.onnx` (+ `voice.json` com metadados, hash e licença). Pesos `.pth` só no pipeline de treino.
- **Providers:** TensorRT EP (NVIDIA, FP16) > CUDA EP > DirectML EP (AMD/Intel/NVIDIA) > CPU.
- **Modelos compartilhados** entre vozes RVC: ContentVec e RMVPE carregados uma vez; cada voz nova custa só o sintetizador (~55 MB).
- **Pré-aquecimento** e alocação fixa de tensores para evitar picos no primeiro uso.
- **Detecção de hardware na instalação** escolhe o motor padrão: com GPU, RVC; sem GPU, Beatrice/DSP.

## 5. Microfone virtual (Windows)

- **Fase 1 (MVP):** embutir o **VB-CABLE** padrão. A VB-Audio permite embutir no instalador desde que o usuário veja que é donationware deles e o crédito apareça (vb-cable.com); em uso onde isso não acontece, compra de licenças por volume (≈ €2,50–3,61/unidade). As versões A+B e C+D **não** podem ser redistribuídas.
- **Fase 2 (produto final):** driver próprio baseado no exemplo **SysVAD** da Microsoft (WDK), aparecendo como "KALASH ModVoice Microphone". Exige certificado EV e assinatura via Microsoft Partner Center (attestation). É o que Voicemod e similares fazem.

## 6. Catálogo de vozes ("dezenas de vozes") e direitos

**Não use** modelos RVC de celebridades/personagens baixados da internet (weights.gg, Hugging Face etc.): voz de pessoa real é direito de personalidade (no Brasil, Código Civil e a regulação de IA em tramitação, PL 2338; nos EUA, ELVIS Act no Tennessee e o NO FAKES Act, aprovado na Comissão de Justiça do Senado em jun/2026). Personagens também envolvem direito autoral/marca.

Fontes limpas para chegar a 30–60 vozes:
1. **14 vozes DSP** já incluídas (robô, rádio, monstro, demônio, fantasma, alien…).
2. **Dubladores contratados** (8–15 vozes iniciais) com contrato de cessão de voz para treino de IA: 20–30 min de gravação limpa cada, treino RVC v2 48 kHz + Beatrice v2. É o núcleo "profissional".
3. **Vozes sintéticas que não existem:** mistura de embeddings de várias vozes licenciadas (zero-shot MeanVC2/Seed-VC ou blend de speakers num modelo RVC multi-speaker).
4. **Datasets com licença comercial** (ex.: VCTK, LibriTTS-R, ambos CC-BY 4.0): conferir os termos de cada falante antes; útil para vozes de referência zero-shot.
5. **"Minha voz"**: o próprio usuário grava 1–5 min e gera sua voz (zero-shot imediato; treino RVC opcional em segundo plano).

O catálogo (`voices/catalog.json`) exige `source_type`, `license`, `commercial_use` e, para pessoa real, `consent_ref`. O carregador recusa o que não cumprir (`catalog/schema.py`). Recomendo também marca d'água inaudível nas vozes neurais (ex.: AudioSeal) e termos de uso proibindo fraude/impersonação. Isso não é parecer jurídico; vale validar com advogado de propriedade intelectual antes do lançamento.

## 7. Aplicativo (camadas)

```
┌────────────── UI (Fase 2: Tauri/React ou Qt) ───────────────┐
│ grade de vozes, preview, atalhos globais, medidor de latência │
└───────────────▲──────────────────────────────────────────────┘
                │ IPC local (gRPC/WebSocket) – comandos e métricas
┌───────────────┴────────────── Motor ─────────────────────────┐
│ audio/ (WASAPI, ring buffers)  engine/ (pipeline, SOLA, latência) │
│ backends/ (dsp, rvc_onnx, beatrice, meanvc2)  catalog/ (licenças) │
└────────────────────────────────────────────────────────────────┘
```

**Linguagem do motor:** o protótipo é Python (todo o ecossistema de modelos está lá e a inferência roda em C++ dentro do ONNX Runtime). Se os testes de latência mostrarem jitter do Python (GC/GIL) acima de 5 ms, portar `audio/` + `engine/` para **Rust** (cpal + crate `ort`) mantendo a mesma interface de backend e os mesmos `.onnx`.

## 8. Roteiro e estado atual

O diagrama da seção 7 é o plano. Hoje a interface é em Tkinter (`modvoice/ui.py`) e chama o motor direto, sem IPC.

| Item | Estado |
|---|---|
| Motor, 14 vozes DSP, contrato de backend, catálogo com validação de licença, testes | feito |
| RNNoise, interface, atalhos, troca de voz a quente | feito |
| MeanVC2 e RVC via PyTorch (`rvc_torch`) | feito |
| Instalador (PyInstaller + Inno Setup + VB-CABLE) | script em `installer/` |
| RVC em ONNX ponta a ponta (`rvc_onnx`) | pendente: validar a exportação do primeiro modelo |
| Beatrice v2 para CPU | pendente |
| Benchmark em 3 GPUs, vozes de dubladores contratados | pendente |
| Driver próprio, "Minha voz", catálogo online, macOS | futuro |

## Fontes

- MeanVC 2: [paper](https://arxiv.org/html/2606.09050v1), [pesos Apache-2.0](https://huggingface.co/ASLP-lab/MeanVC2)
- Seed-VC: [README](https://raw.githubusercontent.com/Plachtaa/seed-vc/main/README.md)
- w-okada voice-changer: [README](https://www.github.com/w-okada/voice-changer/blob/master/README_en.md)
- Beatrice: [trainer (MIT)](https://huggingface.co/fierce-cats/beatrice-trainer/blob/main/pyproject.toml), [Impress Watch sobre v2](https://forest.watch.impress.co.jp/docs/serial/yajiuma/1611613.html)
- RVC: [Wikipedia](https://en.wikipedia.org/wiki/Retrieval-based_Voice_Conversion)
- RT-VC: [paper](https://arxiv.org/html/2506.10289v1); LLVC: [GitHub](https://github.com/KoeAI/LLVC); CPU VC: [Koe AI](https://arxiv.org/pdf/2311.00873)
- Dubbing AI (< 30 ms): [artigo](https://dubbingai.io/articles/en/use-case/low-latency-ai-voice-changer)
- VB-CABLE: [licenciamento](https://vb-audio.com/Services/licensing.htm)
- NO FAKES Act: [Holland & Knight, jun/2026](https://hklaw.com/en/insights/publications/2026/06/senate-judiciary-committee-advances-legislation-to-protect-name); [ABA, voz como propriedade](https://www.americanbar.org/groups/communications_law/resources/magazine/2026-fall/voice-as-property-utilizing-right-publicity-for-protection)
- Brasil, PL 2338: [Teletime, panorama regulatório 2026](https://teletime.com.br/03/06/2026/panorama-regulatorio-inteligencia-artificial/)
