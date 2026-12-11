"""tmiv_tools.py – where the TMIV programs are (config.json "tmiv", the colleague's key names).

Mapping: encoder_exe → encoder, mux_exe → multiplexer, decoder_exe → decoder,
renderer_exe → renderer, vvenc_exe → vvenc. vvencFFapp (the encoder TMIV's own encode.py uses)
and the CTC/VVenC config folders are found next to it: <install>/bin and <install>/share/config.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from shared.install_paths import resolve

KEYS = {"encoder": "encoder_exe", "multiplexer": "mux_exe", "decoder": "decoder_exe",
        "renderer": "renderer_exe", "vvenc": "vvenc_exe"}


@dataclass
class TmivToolPaths:
    encoder: Path | None
    multiplexer: Path | None
    decoder: Path | None
    renderer: Path | None
    vvenc: Path | None

    @classmethod
    def from_config(cls, config: dict) -> "TmivToolPaths":
        section = config.get("tmiv") or {}
        return cls(**{field: resolve(section[key]) if section.get(key) else None for field, key in KEYS.items()})

    @property
    def bin_folder(self) -> Path | None:
        known = next((p for p in (self.encoder, self.renderer, self.vvenc) if p is not None), None)
        return known.parent if known else None

    @property
    def vvenc_ff(self) -> Path | None:
        return self.bin_folder / "vvencFFapp.exe" if self.bin_folder else None

    @property
    def config_folder(self) -> Path | None:
        """<install>/share/config (ctc/, vvenc/)."""
        return self.bin_folder.parent / "share" / "config" if self.bin_folder else None

    def missing(self) -> list[str]:
        paths = {**{f: getattr(self, f) for f in KEYS}, "vvencFFapp": self.vvenc_ff, "config folder": self.config_folder}
        return [f"{name}: {path}" for name, path in paths.items() if path is None or not Path(path).exists()]
