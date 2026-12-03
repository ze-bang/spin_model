"""spin_model: one model file for every in-house spin code, and its reference reader (docs/spec.md).

    import spin_model as sm
    m = sm.load("model.json")                  # lattice or explicit form -> explicit Model
    m.hash                                     # the model hash (SHA-256 of the canonical explicit form)
    sm.check(m)                                # Hermiticity (raises if not) and symmetry hints
    sm.ed.ground_energy(m)                     # reference sparse ED, any S
    sm.classical_energy(m, spins)              # classical limit of one configuration
    sm.sign_certificate(m)                     # QMC sign certificate
    sm.examples.names(); sm.examples.load("xxz_chain")
"""
from __future__ import annotations

import json
from pathlib import Path

from . import checks, ed, examples
from .checks import check, report
from .classical import classical_energy
from .core import FORMAT, Model, ModelError, model_from_explicit, tile, two_s
from .lattice import expand, with_cluster
from .sign import certificate as sign_certificate

__version__ = "1.0.0"
__all__ = ["FORMAT", "Model", "ModelError", "load", "from_dict", "check", "report", "classical_energy",
           "sign_certificate", "tile", "two_s", "expand", "with_cluster", "ed", "checks", "examples", "commit",
           "__version__"]


def from_dict(doc: dict, cluster: dict | None = None) -> Model:
    """A Model from a spin_model/1 document (lattice form expanded; ``cluster`` replaces a lattice-form cluster)."""
    if not isinstance(doc, dict):
        raise ModelError("a spin_model document is a JSON object")
    if doc.get("format") != FORMAT:
        raise ModelError(f"not a {FORMAT} document (format = {doc.get('format')!r})")
    if "lattice" in doc:
        if "N" in doc or "S" in doc:
            raise ModelError("a document has either 'lattice' (lattice form) or 'N' and 'S' (explicit form)")
        return expand(with_cluster(doc, cluster) if cluster is not None else doc)
    if cluster is not None:
        raise ModelError("'cluster' applies to the lattice form only")
    return model_from_explicit(doc)


def load(path_or_doc, cluster: dict | None = None) -> Model:
    """A Model from a file path, a JSON string or a dict."""
    if isinstance(path_or_doc, dict):
        return from_dict(path_or_doc, cluster)
    s = str(path_or_doc)
    if s.lstrip().startswith("{"):
        return from_dict(json.loads(s), cluster)
    return from_dict(json.loads(Path(s).read_text()), cluster)


def commit() -> str:
    """The spin_model commit: from _build_info.json of a source freeze; from the "commit:" line of VENDORED.txt when
    another repository vendors this package (suffix " (vendored)"); from git when this is spin_model's own checkout;
    else 'unknown'."""
    import subprocess
    here = Path(__file__).resolve().parent
    info = here / "_build_info.json"
    if info.exists():
        return json.loads(info.read_text()).get("commit", "unknown")
    vend = here.parent / "VENDORED.txt"
    if vend.exists():
        for line in vend.read_text().splitlines():
            if line.startswith("commit:"):
                return line.split(":", 1)[1].strip() + " (vendored)"
        return "unknown (vendored)"
    try:
        def git(*a):
            return subprocess.run(["git", "-C", str(here.parent), *a], capture_output=True, text=True,
                                  timeout=10).stdout.strip()
        if Path(git("rev-parse", "--show-toplevel") or "/nonexistent").resolve() != here.parent:
            return "unknown"
        return git("rev-parse", "HEAD") or "unknown"
    except Exception:
        return "unknown"
