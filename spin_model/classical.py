"""Classical limit (docs/spec.md §7, requirement F8): every spin becomes a vector of fixed length and a product of
operators becomes the product of their components: S^a -> l_s n^a_s, S^+ -> l_s (n^x + i n^y), S^- -> l_s (n^x - i n^y),
Id -> 1, with n_s a unit vector in the site's local frame and l_s = S_s (``length="S"``, the default) or
sqrt(S_s (S_s + 1)) (``length="quantum"``). Products on one site multiply too, so e.g. D (S^z)^2 -> D l^2 (n^z)^2,
which is a constant for the quantum S = 1/2 but not classically; codes state which length they use."""
from __future__ import annotations

import numpy as np

from .core import Model, ModelError


def lengths(model: Model, length="S") -> np.ndarray:
    S = np.array([model.twoS_of(s) / 2 for s in range(model.N)])
    if length == "S":
        return S
    if length == "quantum":
        return np.sqrt(S * (S + 1))
    raise ModelError("length must be 'S' or 'quantum'")


def classical_energy(model: Model, spins, length="S", frame="global") -> float:
    """The classical energy of one configuration: ``spins`` is an (N, 3) array of directions (normalised here) in
    global coordinates (``frame="global"``, rotated into each site's frame) or in the sites' own frames
    (``frame="local"``). Finite models only. ModelError if the energy is not real (H not Hermitian)."""
    if model.infinite:
        raise ModelError("classical_energy: finite models only (tile an infinite model first)")
    n = np.array(spins, dtype=float)
    if n.shape != (model.N, 3):
        raise ModelError(f"spins: expected shape ({model.N}, 3), got {n.shape}")
    norms = np.linalg.norm(n, axis=1)
    if np.any(norms < 1e-12):
        raise ModelError("spins: zero vector")
    n = n / norms[:, None]
    if frame == "global":
        if model.frames is not None:
            n = np.einsum("sab,sb->sa", np.asarray(model.frames, dtype=float), n)
    elif frame != "local":
        raise ModelError("frame must be 'global' or 'local'")
    v = n * lengths(model, length)[:, None]
    comp = {"Sx": v[:, 0].astype(complex), "Sy": v[:, 1].astype(complex), "Sz": v[:, 2].astype(complex),
            "Sp": v[:, 0] + 1j * v[:, 1], "Sm": v[:, 0] - 1j * v[:, 1], "Id": np.ones(model.N, dtype=complex)}
    E = complex(model.constant)
    for c, ops in model.terms:
        p = complex(c)
        for o, s in ops:
            p *= comp[o][s]
        E += p
    scale = 1.0 + sum(abs(c) for c, _ in model.terms) * float(np.max(lengths(model, length))) ** 2
    if abs(E.imag) > 1e-9 * scale:
        raise ModelError(f"classical energy has an imaginary part {E.imag:.3e}: H is not Hermitian")
    return float(E.real)
