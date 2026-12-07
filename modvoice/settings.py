"""Preferências do usuário em %APPDATA%\\KALASH ModVoice\\settings.json."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


def settings_path() -> Path:
    base = os.environ.get("APPDATA") or str(Path.home() / ".config")
    return Path(base) / "KALASH ModVoice" / "settings.json"


@dataclass
class Settings:
    input: str = ""
    output: str = ""
    monitor: str = "-"
    denoise: bool = True
    exclusive: bool = False
    voice: str = "natural"
    output_gain_db: float = 0.0
    favorites: list[str] = field(default_factory=list)  # Ctrl+Shift+1..0
    global_hotkeys: bool = True

    @classmethod
    def load(cls) -> "Settings":
        try:
            data = json.loads(settings_path().read_text(encoding="utf-8"))
            return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        except Exception:  # noqa: BLE001  (primeiro uso ou arquivo corrompido)
            return cls()

    def save(self):
        p = settings_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(p)
