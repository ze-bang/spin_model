"""The example library (docs/spec.md §9; epic §6 of the hub's spin-models design): one lattice-form file per model,
each with a default cluster of at most 16 sites for the cross-code gate."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def names() -> list:
    return sorted(p.stem for p in HERE.glob("*.json"))


def path(name: str) -> Path:
    p = HERE / f"{name}.json"
    if not p.exists():
        raise KeyError(f"no example {name!r}; have {names()}")
    return p


def document(name: str) -> dict:
    """The example's document (a fresh copy)."""
    return json.loads(path(name).read_text())


def load(name: str, cluster: dict | None = None):
    """The example as an explicit Model (``cluster`` replaces the default cluster)."""
    from .. import from_dict
    return from_dict(document(name), cluster)
