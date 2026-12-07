"""Gera o catálogo de vozes neurais (rodar no PC depois de setup_models.py).

1. 20 vozes de "internet" com licença aberta: vozes do Kokoro-82M (Apache-2.0), escolhidas pelas
   notas de qualidade oficiais (VOICES.md) + as 3 de português do Brasil.
   O Kokoro sintetiza ~25 s de referência -> MeanVC2 extrai o embedding (256) -> voz pronta.
2. 10 vozes sintéticas: misturas de embeddings (timbres que não pertencem a ninguém).
3. Modelos RVC autorizados baixados em voices/rvc_samples (uso pessoal até validar termos).
4. --from-wav pasta/: transforma qualquer .wav seu (ou de dublador contratado) em voz.

  python tools/build_voices.py --kokoro --blends --rvc-samples
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CATALOG = ROOT / "voices" / "catalog.json"
EMB_DIR = ROOT / "voices" / "meanvc2"
REF_DIR = ROOT / "voices" / "references"

TEXT = {
    "a": "The quick brown fox jumps over the lazy dog. I can't believe how beautiful the sunset looks tonight! "
         "Could you please tell me where the nearest train station is? We should meet again next week and talk about the plan.",
    "b": "Good morning, everyone. It's rather chilly today, isn't it? I've been reading a marvellous book about the history "
         "of London. Shall we have a cup of tea and discuss it properly later this afternoon?",
    "f": "Bonjour à tous. Aujourd'hui, il fait vraiment beau dans la ville. Est-ce que tu veux venir au cinéma ce soir ? "
         "Nous pourrions ensuite dîner dans ce petit restaurant près de la rivière.",
    "i": "Buongiorno a tutti. Oggi il cielo è limpido e l'aria è fresca. Vuoi venire a fare una passeggiata nel parco? "
         "Dopo possiamo prendere un caffè e parlare del nostro viaggio.",
    "j": "こんにちは。今日はとても良い天気ですね。週末は友達と一緒に山へ行く予定です。新しいカメラで写真をたくさん撮りたいと思います。",
    "h": "नमस्ते दोस्तों। आज मौसम बहुत सुहाना है। क्या आप शाम को मेरे साथ बाज़ार चलेंगे? हम वहाँ कुछ नई किताबें खरीद सकते हैं।",
    "p": "Olá, pessoal! Hoje o dia está lindo e o céu está completamente azul. Você quer sair para tomar um café mais tarde? "
         "Depois podemos conversar sobre a viagem para o litoral e combinar tudo com calma.",
}

# (id_kokoro, nome no app, categoria, gênero, idioma de origem)
KOKORO_TOP20 = [
    ("af_heart", "Aurora", "F", "EN-US"), ("af_bella", "Bella", "F", "EN-US"), ("af_nicole", "Nicole (sussurrada)", "F", "EN-US"),
    ("af_aoede", "Aoede", "F", "EN-US"), ("af_kore", "Kore", "F", "EN-US"), ("af_sarah", "Sarah", "F", "EN-US"),
    ("bf_emma", "Emma", "F", "EN-GB"), ("ff_siwis", "Siwis", "F", "FR"), ("if_sara", "Sara", "F", "IT"),
    ("jf_alpha", "Hana", "F", "JA"), ("hf_alpha", "Asha", "F", "HI"), ("pf_dora", "Dora", "F", "PT-BR"),
    ("am_fenrir", "Fenrir", "M", "EN-US"), ("am_michael", "Michael", "M", "EN-US"), ("am_puck", "Puck", "M", "EN-US"),
    ("bm_george", "George", "M", "EN-GB"), ("bm_fable", "Fable", "M", "EN-GB"), ("im_nicola", "Nicola", "M", "IT"),
    ("pm_alex", "Alex", "M", "PT-BR"), ("pm_santa", "Noel", "M", "PT-BR"),
]

# misturas: (id, nome, [(voz, peso), ...])
BLENDS = [
    ("sint-lyra", "Lyra", [("af_heart", .5), ("bf_emma", .5)]),
    ("sint-orion", "Órion", [("am_michael", .5), ("bm_george", .5)]),
    ("sint-nova", "Nova", [("pf_dora", .6), ("af_bella", .4)]),
    ("sint-atlas", "Atlas", [("am_fenrir", .6), ("pm_alex", .4)]),
    ("sint-iris", "Íris", [("ff_siwis", .5), ("if_sara", .5)]),
    ("sint-kai", "Kai", [("am_puck", .5), ("im_nicola", .5)]),
    ("sint-sol", "Sol", [("af_kore", .4), ("hf_alpha", .3), ("jf_alpha", .3)]),
    ("sint-eco", "Eco (andrógina)", [("af_sarah", .5), ("am_michael", .5)]),
    ("sint-bruma", "Bruma", [("af_nicole", .5), ("af_aoede", .5)]),
    ("sint-titan", "Titã", [("bm_fable", .4), ("am_fenrir", .3), ("pm_santa", .3)]),
]


def synth_reference(voice: str, out: Path):
    import soundfile as sf
    from kokoro import KPipeline

    lang = voice[0]
    pipe = KPipeline(lang_code=lang)
    audio = [a.numpy() if hasattr(a, "numpy") else a for _, _, a in pipe(TEXT[lang], voice=voice, speed=1.0)]
    wav = np.concatenate(audio)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out, wav, 24000)


def embed(wav: Path, out: Path):
    from modvoice.backends.meanvc2 import extract_embedding

    out.parent.mkdir(parents=True, exist_ok=True)
    e = extract_embedding(str(wav))
    np.save(out, e)
    return e


def load_catalog():
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def upsert(cat, entry):
    cat["voices"] = [v for v in cat["voices"] if v["id"] != entry["id"]] + [entry]


def mv_entry(id_, name, category, source_type, license_, attribution, tags):
    return dict(id=id_, name=name, category=category, backend="meanvc2",
                params={"embedding": f"voices/meanvc2/{id_}.npy", "model": "40ms"},
                source_type=source_type, license=license_, commercial_use=True,
                attribution=attribution, files={f"voices/meanvc2/{id_}.npy": ""}, tags=tags)


def do_kokoro(cat):
    for kid, name, g, lang in KOKORO_TOP20:
        ref = REF_DIR / f"{kid}.wav"
        if not ref.exists():
            print("[kokoro]", kid)
            synth_reference(kid, ref)
        emb = EMB_DIR / f"kk-{kid}.npy"
        if not emb.exists():
            embed(ref, emb)
        upsert(cat, mv_entry(f"kk-{kid}", name, "realista", "open_model_voice", "Apache-2.0",
                             "Kokoro-82M (hexgrad) via MeanVC2", ["feminina" if g == "F" else "masculina", lang, "kokoro"]))


def do_blends(cat):
    for bid, name, parts in BLENDS:
        es = [np.load(EMB_DIR / f"kk-{k}.npy").reshape(-1) for k, _ in parts]
        ws = np.array([w for _, w in parts], dtype=np.float32)
        mix = sum(w * e for w, e in zip(ws, es))
        mix *= np.mean([np.linalg.norm(e) for e in es]) / (np.linalg.norm(mix) + 1e-8)  # mantém a escala
        np.save(EMB_DIR / f"{bid}.npy", mix.reshape(1, -1).astype(np.float32))
        upsert(cat, mv_entry(bid, name, "sintética", "synthetic_blend", "Proprietary-KALASH",
                             "mistura de vozes Kokoro (Apache-2.0)", ["sintética"]))


def do_rvc_samples(cat):
    base = ROOT / "voices" / "rvc_samples"
    for pth in sorted(base.rglob("*.pth")):
        vid = "rvc-" + pth.stem.lower().replace(" ", "-")[:40]
        idx = next(iter(sorted(pth.parent.glob("*.index"))), None)
        upsert(cat, dict(
            id=vid, name=pth.stem, category="personagem (autorizada)", backend="rvc_torch",
            params={"pth_path": str(pth.relative_to(ROOT)).replace("\\", "/"),
                    "index_path": str(idx.relative_to(ROOT)).replace("\\", "/") if idx else "",
                    "index_rate": 0.5 if idx else 0.0, "hop_s": 0.10, "context_s": 0.5},
            source_type="authorized_character", license="Termos do autor (ver README do w-okada)",
            commercial_use=False, attribution="Modelo de amostra do w-okada voice-changer",
            files={str(pth.relative_to(ROOT)).replace("\\", "/"): ""}, tags=["rvc", "japonês", "uso pessoal"]))


def do_from_wav(cat, folder: Path):
    for wav in sorted(folder.glob("*.wav")):
        vid = "user-" + wav.stem.lower().replace(" ", "-")
        embed(wav, EMB_DIR / f"{vid}.npy")
        upsert(cat, mv_entry(vid, wav.stem, "pessoal", "user_own_voice", "user-owned", None, ["minha voz"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kokoro", action="store_true")
    ap.add_argument("--blends", action="store_true")
    ap.add_argument("--rvc-samples", action="store_true")
    ap.add_argument("--from-wav", type=Path)
    a = ap.parse_args()
    cat = load_catalog()
    if a.kokoro:
        do_kokoro(cat)
    if a.blends:
        do_blends(cat)
    if a.rvc_samples:
        do_rvc_samples(cat)
    if a.from_wav:
        do_from_wav(cat, a.from_wav)
    cat["voices"] = [v for v in cat["voices"] if v["id"] not in ("ana-locutora", "minha-voz")]  # exemplos antigos
    CATALOG.write_text(json.dumps(cat, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"catálogo: {len(cat['voices'])} vozes")


if __name__ == "__main__":
    main()
