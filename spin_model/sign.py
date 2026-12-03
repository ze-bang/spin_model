"""Sign certificate for QMC (docs/spec.md §6, requirement F7).

Quantum Monte Carlo in the S^z basis of the sites' own frames is free of the sign problem when every off-diagonal
matrix element of H is real and <= 0 (then -H has non-negative weights; diagonal terms only shift energies). The
gauges tried are the pi rotations about the local z axis of any set of sites, U = prod_{s in G} exp(i pi S^z_s): it
multiplies the element of a transition that changes m_s by Delta m_s by (-1)^(sum_{s in G} Delta m_s). Rotating every
other spin of a bipartite lattice (the Marshall sign rule) is one such gauge, and the local frames of the file are the
other standard choice (written in the file, e.g. the pyrochlore local frames). The search is complete within this
family: each transition gives one linear equation over GF(2), solved by elimination.

Result: ``{"sign_free": True, "gauge": [sites rotated], "gauge_text": ...}`` or ``{"sign_free": False, "carriers":
[...]}`` naming the transitions that carry the sign (complex, of both signs, or a frustrated set of equations).
"""
from __future__ import annotations

import itertools

import numpy as np

from .checks import TOL, _scale, expansion, key_str
from .core import Model

MAX_SPECTATOR_STATES = 100_000


def _transitions(model: Model, X):
    """{E-pattern: [(coef, D-factors)]}: the products of the expansion grouped by their off-diagonal part."""
    out = {}
    for key, a in X.items():
        E = tuple((s, lab[1], lab[2]) for s, lab in key if lab[0] == "E")
        if not E:
            continue
        D = tuple((s, lab[1]) for s, lab in key if lab[0] == "D")
        out.setdefault(E, []).append((complex(a), D))
    return out


def _values(model: Model, contribs):
    """Every matrix element of one transition over the states of its spectator sites (those with D factors)."""
    spect = sorted({s for _, D in contribs for s, _ in D})
    dims = [model.twoS_of(s) + 1 for s in spect]
    if np.prod(dims, dtype=float) > MAX_SPECTATOR_STATES:
        return None
    idx = {s: k for k, s in enumerate(spect)}
    vals = []
    for digits in itertools.product(*[range(d) for d in dims]):
        v = 0j
        for a, D in contribs:
            f = a
            for s, k in D:
                dg = digits[idx[s]]
                f *= (1.0 if dg == k else 0.0) - (1.0 if dg == 0 else 0.0)
            v += f
        vals.append(v)
    return vals


def certificate(model: Model, tol=TOL) -> dict:
    """The sign certificate of a model in the S^z basis of its sites' frames (module docstring)."""
    X = expansion(model)
    sc = _scale(X)
    N = model.N
    carriers, eqs = [], []          # eqs: (parity mask over sites mod N, rhs bit, pattern)
    for E, contribs in sorted(_transitions(model, X).items()):
        vals = _values(model, contribs)
        text = key_str(model, tuple((s, ("E", r, c)) for s, r, c in E))
        if vals is None:
            carriers.append({"transition": text, "why": "too many spectator states to check"})
            continue
        vals = [v for v in vals if abs(v) > tol * sc]
        if not vals:
            continue
        if any(abs(v.imag) > tol * sc for v in vals):
            carriers.append({"transition": text, "why": "complex matrix elements", "values": _fmt(vals)})
            continue
        pos = any(v.real > 0 for v in vals)
        neg = any(v.real < 0 for v in vals)
        if pos and neg:
            carriers.append({"transition": text, "why": "elements of both signs (depend on spectator spins)",
                             "values": _fmt(vals)})
            continue
        mask = 0
        for s, r, c in E:
            if (c - r) % 2:
                mask ^= 1 << (s % N)
        eqs.append((mask, 1 if pos else 0, text, _fmt(vals)))
    # Gaussian elimination over GF(2), tracking which equations combine
    pivots = {}
    conflicts = []
    for k, (mask, rhs, text, vals) in enumerate(eqs):
        comb = 1 << k
        while mask:
            v = mask.bit_length() - 1
            if v not in pivots:
                pivots[v] = (mask, rhs, comb)
                break
            pm, pr, pc = pivots[v]
            mask, rhs, comb = mask ^ pm, rhs ^ pr, comb ^ pc
        if not mask and rhs:
            conflicts.append(comb)
    if conflicts:
        comb = min(conflicts, key=lambda c: bin(c).count("1"))
        group = [eqs[k] for k in range(len(eqs)) if comb >> k & 1]
        carriers.append({"why": "frustrated: no pi rotation about local z makes these transitions all <= 0 at once",
                         "transitions": [{"transition": t, "values": v} for _, _, t, v in group[:12]],
                         "n_transitions": len(group), "n_conflicts": len(conflicts)})
    if carriers:
        return {"sign_free": False, "basis": "S^z of each site's frame", "carriers": carriers}
    x = 0
    for v in sorted(pivots):
        mask, rhs, _ = pivots[v]
        rest = mask & ~(1 << v)
        x |= (rhs ^ (bin(rest & x).count("1") & 1)) << v
    rot = [s for s in range(N) if x >> s & 1]
    text = "identity (the file's own frames)" if not rot else \
        f"pi rotation about the local z axis on {len(rot)} of {N} sites"
    return {"sign_free": True, "basis": "S^z of each site's frame", "gauge": rot, "gauge_text": text,
            "n_transitions": len(eqs)}


def _fmt(vals):
    out = sorted({round(v.real, 12) if abs(v.imag) < 1e-15 else complex(round(v.real, 12), round(v.imag, 12))
                  for v in vals}, key=lambda z: (abs(z), str(z)))
    return [str(v) for v in out[:6]]
