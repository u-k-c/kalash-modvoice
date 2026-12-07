"""Descoberta de dispositivos. No Windows priorizamos WASAPI (menor latência que MME/DirectSound)."""
from __future__ import annotations

from dataclasses import dataclass

VIRTUAL_MIC_HINTS = ("CABLE Input", "VB-Audio", "ModVoice Virtual")


@dataclass
class Device:
    index: int
    name: str
    hostapi: str
    max_in: int
    max_out: int
    default_sr: float

    @property
    def is_virtual_mic_sink(self) -> bool:
        """Saída que alimenta um microfone virtual (ex.: 'CABLE Input' do VB-CABLE)."""
        return self.max_out > 0 and any(h.lower() in self.name.lower() for h in VIRTUAL_MIC_HINTS)


def list_devices(hostapi_filter: str | None = "WASAPI") -> list[Device]:
    import sounddevice as sd

    apis = sd.query_hostapis()
    out = []
    for i, d in enumerate(sd.query_devices()):
        api = apis[d["hostapi"]]["name"]
        if hostapi_filter and hostapi_filter.lower() not in api.lower():
            continue
        out.append(Device(i, d["name"], api, d["max_input_channels"], d["max_output_channels"], d["default_samplerate"]))
    return out


def find_device(name_or_index: str | int, kind: str, hostapi_filter: str | None = "WASAPI") -> int:
    if isinstance(name_or_index, int) or str(name_or_index).isdigit():
        return int(name_or_index)
    for d in list_devices(hostapi_filter):
        ok = d.max_in > 0 if kind == "input" else d.max_out > 0
        if ok and str(name_or_index).lower() in d.name.lower():
            return d.index
    raise LookupError(f"Dispositivo de {kind} não encontrado: {name_or_index!r} (host API {hostapi_filter})")
