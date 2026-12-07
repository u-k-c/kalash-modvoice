"""Interface desktop (Tkinter, já vem com o Python do Windows).

Grade de vozes por categoria, busca, favoritos (clique direito), microfone/saída/retorno,
volume, mudo, medidor de latência e picotes. Preferências salvas entre sessões.
Atalhos globais (com o jogo em foco): Ctrl+Shift+1..0 favoritos, Ctrl+Shift+N natural, Ctrl+Shift+M mudo.
Na janela: F1..F12 = primeiras vozes visíveis, Esc = natural.
Fase 2: trocar por Tauri/React mantendo a mesma VoiceSession.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .hotkeys import GlobalHotkeys
from .session import VoiceSession, voice_available
from .settings import Settings

BG, CARD, ACCENT, FG, MUTED = "#0f1115", "#1a1d24", "#7c5cff", "#e8e8ef", "#8a8fa3"


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.cfg = Settings.load()
        self.s = VoiceSession(denoise=self.cfg.denoise)
        self.muted = False
        self.s.on_status = lambda msg: root.after(0, self.status.set, msg)
        root.title("KALASH ModVoice")
        root.geometry("980x640")
        root.configure(bg=BG)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=FG, fieldbackground=CARD)
        style.configure("TLabel", background=BG, foreground=FG)
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("TCheckbutton", background=BG, foreground=FG)
        style.configure("Accent.TButton", background=ACCENT, foreground="white")

        self.status = tk.StringVar(value="parado")
        self.latency = tk.StringVar(value="–")
        self.search = tk.StringVar()
        self.search.trace_add("write", lambda *_: self.render_voices())
        self._build_side()
        self._build_main()
        self.render_voices()
        root.bind("<Escape>", lambda e: self.pick("natural"))
        for i in range(12):
            root.bind(f"<F{i + 1}>", lambda e, i=i: self._hotkey(i))
        self.hotkeys = GlobalHotkeys(
            on_favorite=lambda i: root.after(0, self._favorite, i),
            on_natural=lambda: root.after(0, self.pick, "natural"),
            on_mute=lambda: root.after(0, self.toggle_mute)) if self.cfg.global_hotkeys else None
        self.set_gain(self.cfg.output_gain_db)
        if self.cfg.voice in self.s.voices and voice_available(self.s.voices[self.cfg.voice]):
            self.s.select(self.cfg.voice)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._tick()

    # -- painel lateral ---------------------------------------------------------------
    def _build_side(self):
        side = tk.Frame(self.root, bg=CARD, width=280, padx=14, pady=14)
        side.pack(side="left", fill="y")
        tk.Label(side, text="KALASH ModVoice", bg=CARD, fg=FG, font=("Segoe UI", 15, "bold")).pack(anchor="w")
        tk.Label(side, text="alterador de voz em tempo real", bg=CARD, fg=MUTED).pack(anchor="w", pady=(0, 12))
        ins, outs = self._devices()
        pick = lambda saved, opts, fb: saved if saved in opts else fb  # noqa: E731
        self.in_dev = self._combo(side, "Microfone", ins, default=pick(self.cfg.input, ins, ins[0] if ins else ""))
        cable = next((o for o in outs if "cable input" in o.lower()), outs[0] if outs else "")
        self.out_dev = self._combo(side, "Saída (microfone virtual)", outs, default=pick(self.cfg.output, outs, cable))
        self.mon_dev = self._combo(side, "Ouvir minha voz em", ["-"] + outs, default=pick(self.cfg.monitor, outs, "-"))
        self.denoise = tk.BooleanVar(value=self.cfg.denoise)
        self.exclusive = tk.BooleanVar(value=self.cfg.exclusive)
        ttk.Checkbutton(side, text="Remover ruído (RNNoise)", variable=self.denoise).pack(anchor="w", pady=(10, 0))
        ttk.Checkbutton(side, text="WASAPI exclusivo (menos atraso)", variable=self.exclusive).pack(anchor="w")
        tk.Label(side, text="Volume da saída", bg=CARD, fg=MUTED).pack(anchor="w", pady=(10, 0))
        self.gain = tk.DoubleVar(value=self.cfg.output_gain_db)
        ttk.Scale(side, from_=-12, to=12, variable=self.gain, command=lambda v: self.set_gain(float(v))).pack(fill="x")
        self.btn = ttk.Button(side, text="▶  Ligar", style="Accent.TButton", command=self.toggle)
        self.btn.pack(fill="x", pady=(14, 4))
        self.mute_btn = ttk.Button(side, text="Mudo", command=self.toggle_mute)
        self.mute_btn.pack(fill="x", pady=(0, 10))
        tk.Label(side, text="Latência estimada", bg=CARD, fg=MUTED).pack(anchor="w")
        tk.Label(side, textvariable=self.latency, bg=CARD, fg=FG, font=("Segoe UI", 12, "bold")).pack(anchor="w")
        tk.Label(side, textvariable=self.status, bg=CARD, fg=MUTED, wraplength=250, justify="left").pack(anchor="w", pady=(10, 0))
        tk.Label(side, text="No Discord/OBS/jogo escolha\n“CABLE Output” como microfone.\n"
                 "Clique direito numa voz = favorito\nCtrl+Shift+1…0 favoritos · Ctrl+Shift+N natural\nCtrl+Shift+M mudo",
                 bg=CARD, fg=MUTED, justify="left").pack(side="bottom", anchor="w")

    def _combo(self, parent, label, values, default):
        tk.Label(parent, text=label, bg=CARD, fg=MUTED).pack(anchor="w", pady=(8, 2))
        var = tk.StringVar(value=default)
        ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=34).pack(anchor="w")
        return var

    def _devices(self):
        try:
            from .audio.devices import list_devices
            ds = list_devices("WASAPI")
            return [d.name for d in ds if d.max_in > 0], [d.name for d in ds if d.max_out > 0]
        except Exception as e:  # noqa: BLE001
            self.status.set(f"sem áudio: {e}")
            return [], []

    # -- grade de vozes ----------------------------------------------------------------
    def _build_main(self):
        main = tk.Frame(self.root, bg=BG, padx=16, pady=14)
        main.pack(side="left", fill="both", expand=True)
        top = tk.Frame(main, bg=BG)
        top.pack(fill="x")
        tk.Label(top, text="Vozes", bg=BG, fg=FG, font=("Segoe UI", 14, "bold")).pack(side="left")
        ttk.Entry(top, textvariable=self.search, width=30).pack(side="right")
        tk.Label(top, text="buscar", bg=BG, fg=MUTED).pack(side="right", padx=6)
        canvas = tk.Canvas(main, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(main, orient="vertical", command=canvas.yview)
        self.grid = tk.Frame(canvas, bg=BG)
        self.grid.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.grid, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True, pady=10)
        sb.pack(side="right", fill="y")
        canvas.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))

    def visible_voices(self):
        q = self.search.get().lower().strip()
        out = []
        for v in self.s.voices.values():
            hay = " ".join([v.name, v.category, *v.tags]).lower()
            if (not q or q in hay) and voice_available(v):
                out.append(v)
        return out

    def render_voices(self):
        for w in self.grid.winfo_children():
            w.destroy()
        cats: dict[str, list] = {}
        vis = self.visible_voices()
        favs = [self.s.voices[f] for f in self.cfg.favorites if f in self.s.voices and self.s.voices[f] in vis]
        if favs:
            cats["★ favoritos"] = favs
        for v in vis:
            cats.setdefault(v.category, []).append(v)
        r = 0
        missing = sum(1 for v in self.s.voices.values() if not voice_available(v))
        if missing:
            tk.Label(self.grid, text=f"{missing} vozes neurais aparecem depois de rodar tools/build_voices.py",
                     bg=BG, fg=MUTED).grid(row=r, column=0, columnspan=4, sticky="w")
            r += 1
        for cat, vs in cats.items():
            tk.Label(self.grid, text=cat.upper(), bg=BG, fg=MUTED, font=("Segoe UI", 9, "bold")).grid(
                row=r, column=0, columnspan=4, sticky="w", pady=(10, 4))
            r += 1
            for i, v in enumerate(vs):
                sel = v.id == self.s.current_id
                star = "★ " if v.id in self.cfg.favorites else ""
                b = tk.Button(self.grid, text=f"{star}{v.name}\n{' · '.join(v.tags[:2])}", width=20, height=3,
                              bg=ACCENT if sel else CARD, fg=FG, activebackground=ACCENT, relief="flat",
                              command=lambda vid=v.id: self.pick(vid))
                b.bind("<Button-3>", lambda e, vid=v.id: self.toggle_favorite(vid))
                b.grid(row=r + i // 4, column=i % 4, padx=4, pady=4, sticky="nsew")
            r += (len(vs) + 3) // 4

    def pick(self, vid):
        if vid not in self.s.voices:
            return
        self.s.select(vid)
        self.cfg.voice = vid
        self.root.after(300, self.render_voices)

    def toggle_favorite(self, vid):
        if vid in self.cfg.favorites:
            self.cfg.favorites.remove(vid)
        elif len(self.cfg.favorites) < 10:
            self.cfg.favorites.append(vid)
        else:
            self.status.set("Máximo de 10 favoritos (Ctrl+Shift+1…0).")
        self.cfg.save()
        self.render_voices()

    def _favorite(self, i):
        if i < len(self.cfg.favorites):
            self.pick(self.cfg.favorites[i])

    def set_gain(self, db: float):
        self.cfg.output_gain_db = db
        if not self.muted:
            self.s.pipeline.output_gain = 10 ** (db / 20)

    def toggle_mute(self):
        self.muted = not self.muted
        self.s.pipeline.output_gain = 0.0 if self.muted else 10 ** (self.cfg.output_gain_db / 20)
        self.mute_btn.configure(text="🔇 Mudo (ligado)" if self.muted else "Mudo")

    def close(self):
        self.cfg.input, self.cfg.output, self.cfg.monitor = self.in_dev.get(), self.out_dev.get(), self.mon_dev.get()
        self.cfg.denoise, self.cfg.exclusive = self.denoise.get(), self.exclusive.get()
        self.cfg.save()
        if self.hotkeys:
            self.hotkeys.close()
        self.s.stop()
        self.root.destroy()

    def _hotkey(self, i):
        vs = self.visible_voices()
        if i < len(vs):
            self.pick(vs[i].id)

    # -- ligar/desligar ------------------------------------------------------------------
    def toggle(self):
        if self.s.stream:
            self.s.stop()
            self.btn.configure(text="▶  Ligar")
            return
        self.s.denoise = self.denoise.get()
        self.s.pipeline._denoise = self.s.denoise
        self.s.pipeline.swap_backend(self.s.pipeline.backend)
        try:
            self.s.start(self.in_dev.get(), self.out_dev.get(), self.mon_dev.get(), exclusive=self.exclusive.get())
            self.btn.configure(text="■  Desligar")
        except Exception as e:  # noqa: BLE001
            self.status.set(f"erro ao abrir áudio: {e}")

    def _tick(self):
        if self.s.stream:
            self.latency.set(self.s.latency_text())
        self.root.after(500, self._tick)


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
