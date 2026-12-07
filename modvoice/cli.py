"""Linha de comando do protótipo.

  modvoice devices                       lista dispositivos WASAPI
  modvoice voices                        lista o catálogo
  modvoice run --voice robo --output "CABLE Input"
  modvoice render --voice demonio in.wav out.wav
  modvoice bench --voice robo            mede RTF/latência sem placa de som
  modvoice ui                            abre a interface
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .backends.registry import create_backend
from .catalog.schema import load_catalog
from .engine.pipeline import VoicePipeline

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG = ROOT / "voices" / "catalog.json"


def _backend(args):
    from .session import resolve_params

    voices = load_catalog(args.catalog, commercial_build=False)
    if args.voice not in voices:
        sys.exit(f"Voz desconhecida: {args.voice}. Use `modvoice voices`.")
    v = voices[args.voice]
    b = create_backend(v.backend, resolve_params(v))
    b.load()
    b.warmup()
    return b


def cmd_devices(args):
    from .audio.devices import list_devices
    for d in list_devices(args.hostapi):
        flag = "  <- mic virtual" if d.is_virtual_mic_sink else ""
        print(f"[{d.index:3}] {d.hostapi:22} in={d.max_in} out={d.max_out} {int(d.default_sr)} Hz  {d.name}{flag}")


def cmd_voices(args):
    for v in load_catalog(args.catalog, commercial_build=False).values():
        print(f"{v.id:16} {v.backend:9} {v.category:10} {v.name}  [{v.source_type}, {v.license}]")


def cmd_bench(args):
    b = _backend(args)
    p = VoicePipeline(b, device_sr=args.sr, gate=False)
    rng = np.random.default_rng(0)
    t = np.arange(args.seconds * args.sr) / args.sr
    x = (0.3 * np.sin(2 * np.pi * 140 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t)) + 0.02 * rng.standard_normal(len(t))).astype(np.float32)
    t0 = time.perf_counter()
    for i in range(0, len(x), args.block):
        p.feed(x[i:i + args.block])
    wall = time.perf_counter() - t0
    print(f"voz={args.voice} RTF global={wall / args.seconds:.3f}")
    print(p.latency(device_latency_s=2 * args.block / args.sr))


def cmd_render(args):
    from scipy.io import wavfile
    sr, x = wavfile.read(args.input)
    if x.dtype.kind == "i":
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    if x.ndim > 1:
        x = x.mean(axis=1)
    p = VoicePipeline(_backend(args), device_sr=sr, gate=False)
    ys = [p.feed(x[i:i + args.block]) for i in range(0, len(x), args.block)]
    wavfile.write(args.output, sr, np.concatenate(ys).astype(np.float32))
    print(f"ok: {args.output}")


def cmd_run(args):
    from .session import VoiceSession

    s = VoiceSession(args.catalog, sr=args.sr, block=args.block, denoise=not args.no_denoise)
    s.on_status = print
    s.select(args.voice, block=True)
    s.start(args.input, args.output, args.monitor, exclusive=args.exclusive)
    print("Rodando. Ctrl+C para sair.")
    try:
        while True:
            time.sleep(2)
            print(s.pipeline.latency(s.stream.device_latency_s), f"| xruns {s.stream.xruns} | descartadas {s.worker.dropped}")
    except KeyboardInterrupt:
        pass
    finally:
        s.stop()


def cmd_ui(args):
    from .ui import main as ui_main
    ui_main()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="modvoice")
    ap.add_argument("--catalog", default=str(DEFAULT_CATALOG))
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("devices"); s.add_argument("--hostapi", default="WASAPI"); s.set_defaults(f=cmd_devices)
    s = sub.add_parser("voices"); s.set_defaults(f=cmd_voices)
    s = sub.add_parser("ui"); s.set_defaults(f=cmd_ui)
    for name, f in (("run", cmd_run), ("bench", cmd_bench), ("render", cmd_render)):
        s = sub.add_parser(name)
        s.add_argument("--voice", required=True)
        s.add_argument("--sr", type=int, default=48000)
        s.add_argument("--block", type=int, default=256, help="buffer do driver (256 @48k = 5,3 ms)")
        s.set_defaults(f=f)
        if name == "run":
            s.add_argument("--input", default="Microphone")
            s.add_argument("--output", default="CABLE Input")
            s.add_argument("--exclusive", action="store_true", help="WASAPI exclusivo (menor latência)")
            s.add_argument("--monitor", default=None, help="saída para ouvir a própria voz (fone)")
            s.add_argument("--no-denoise", action="store_true")
        if name == "bench":
            s.add_argument("--seconds", type=float, default=10.0)
        if name == "render":
            s.add_argument("input"); s.add_argument("output")
    args = ap.parse_args(argv)
    args.f(args)


if __name__ == "__main__":
    main()
