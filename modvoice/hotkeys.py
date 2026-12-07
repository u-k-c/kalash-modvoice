"""Atalhos globais (funcionam com o jogo em foco). Opcional: precisa do pacote `keyboard`.

Ctrl+Shift+1..9,0 = favoritos 1..10 · Ctrl+Shift+N = voz natural · Ctrl+Shift+M = mudo
"""
from __future__ import annotations

from typing import Callable


class GlobalHotkeys:
    def __init__(self, on_favorite: Callable[[int], None], on_natural: Callable[[], None],
                 on_mute: Callable[[], None]):
        self.ok = False
        try:
            import keyboard
        except ImportError:
            return
        self.kb = keyboard
        keys = "1234567890"
        for i, k in enumerate(keys):
            keyboard.add_hotkey(f"ctrl+shift+{k}", on_favorite, args=(i,))
        keyboard.add_hotkey("ctrl+shift+n", on_natural)
        keyboard.add_hotkey("ctrl+shift+m", on_mute)
        self.ok = True

    def close(self):
        if self.ok:
            self.kb.unhook_all_hotkeys()
