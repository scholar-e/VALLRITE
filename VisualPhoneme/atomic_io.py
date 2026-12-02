"""Crash-safe file writes: write a sibling temporary file, then rename over the target."""
from __future__ import annotations

import os
from pathlib import Path


def _temporary(path: Path) -> Path:
    return path.with_name(f"{path.name}.{os.getpid()}.tmp")


def atomic_save(value, path: Path) -> None:
    """``torch.save`` that never leaves a truncated file at ``path``."""
    import torch  # lazy: keeps this module importable without torch
    path = Path(path)
    temporary = _temporary(path)
    torch.save(value, temporary)
    temporary.replace(path)


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    temporary = _temporary(path)
    temporary.write_text(text)
    temporary.replace(path)
