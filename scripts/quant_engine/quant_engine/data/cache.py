"""Folders of the downloaded files.

Downloads are cached in `data/raw/`, which Git ignores; QUANT_ENGINE_DATA_DIR changes the folder.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

USER_AGENT = (
    "quant-engine/0.1 (research scripts; https://github.com/paolo993788/Quantitative-finance)"
)


def repository_root() -> Path:
    """The folder that contains scripts/quant_engine."""
    for base in (Path.cwd(), *Path.cwd().parents):
        if (base / "scripts" / "quant_engine").is_dir():
            return base
    return Path(__file__).resolve().parents[4]


def cache_dir(source: str) -> Path:
    """Folder of the files of one source, created if needed."""
    env = os.environ.get("QUANT_ENGINE_DATA_DIR")
    path = (Path(env) if env else repository_root() / "data" / "raw") / source
    path.mkdir(parents=True, exist_ok=True)
    return path


def download(url: str, destination: Path, timeout: float = 60.0) -> Path:
    """Save a file, which appears at its destination only when it is complete."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    tmp = destination.with_suffix(destination.suffix + ".part")
    tmp.write_bytes(payload)
    tmp.replace(destination)
    return destination
