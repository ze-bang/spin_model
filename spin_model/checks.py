"""Checks of the reference reader (docs/spec.md §5): Hermiticity and the symmetry hints (total S^z, full spin rotation,
translations, a real matrix in the S^z basis).

The checks work on a unique expansion of H in a product operator basis. On a site of spin S (d = 2S + 1 states,
digit k <-> m = S - k) the basis is the identity, D_k = |k><k| - |0><0| (k = 1 .. d-1) and E_rc = |r><c| (r != c).
Any matrix M is t Id + sum_k (M_kk - t) D_k + sum_{r != c} M_rc E_rc with t = tr M / d, uniquely. Every term of H
becomes a sum of products of basis elements; dropping the identity factors gives a unique key per product, so two
operators are equal exactly when their expansions are (to rounding). The canonical form used for the hash keeps
products of factors on one site as written; this expansion does not, so a Hermitian H written with any operator
identities on a site is recognised as Hermitian.
"""
from __future__ import annotations

import numpy as np

from .core import Model, ModelError, local_matrix, spin_matrices

TOL = 1e-10      # relative to the largest coefficient of the expansion


def _basis_matrix(label, d):
    M = np.zeros((d, d))
    if label[0] == "D":
        M[label[1], label[1]], M[0, 0] = 1.0, -1.0
    else:
        M[label[1], label[2]] = 1.0
    return M


def decompose(M: np.ndarray, rtol: float = 1e-14) -> list:
    """[(label, coefficient)] of a local matrix: label ("I",), ("D", k) or ("E", r, c); zeros dropped."""
    d = M.shape[0]
    scale = max(1.0, float(np.abs(M).max()))
    out = []
    t = np.trace(M) / d
    if abs(t) > rtol * scale:
        out.append((("I",), t))
    for k in range(1, d):
        v = M[k, k] - t
        if abs(v) > rtol * scale:
            out.append((("D", k), v))
    for r in range(d):
        for c in range(d):
            if r != c and abs(M[r, c]) > rtol * scale:
                out.append((("E", r, c), M[r, c]))
    return out


def expansion(model: Model) -> dict:
    """{key: coefficient} with key = ((site, label), ...) sorted by site (identity factors left out; the constant
    under the key ())."""
    terms, const = model.canonical()
    X = {(): complex(const)} if const else {}
    for c, ops in terms:
        groups = {}
        for o, s in ops:
            groups.setdefault(s, []).append(o)
        parts = [((),  complex(c))]
        for s in sorted(groups):
            dec = decompose(local_matrix(model.twoS_of(s), groups[s]))
            parts = [(key + (() if lab == ("I",) else ((s, lab),)), a * v) for key, a in parts for lab, v in dec]
        for key, a in parts:
            X[key] = X.get(key, 0.0) + a
    return X


def _scale(X):
    return max([abs(v) for v in X.values()] + [1e-300])


def _adjoint_key(key):
    return tuple((s, lab if lab[0] != "E" else ("E", lab[2], lab[1])) for s, lab in key)


def hermiticity_defects(model: Model, X=None, tol=TOL) -> list:
    """Products whose coefficient differs from the conjugate of their adjoint's: [(key, c, conj c_adjoint)]."""
    X = expansion(model) if X is None else X
    sc = _scale(X)
    out = []
    for key in set(X) | {_adjoint_key(k) for k in X}:
        a, b = X.get(key, 0.0), np.conj(X.get(_adjoint_key(key), 0.0))
        if abs(a - b) > tol * sc:
            out.append((key, complex(a), complex(b)))
    out.sort(key=lambda t: str(t[0]))
    return out


def key_str(model: Model, key) -> str:
    """A product of basis elements in words: |m_r><m_c|_s, (|m><m| - |S><S|)_s; S+ and S- for spin 1/2."""
    if not key:
        return "1"
    out = []
    for s, lab in key:
        S = model.twoS_of(s) / 2

        def m(k):
            v = S - k
            return f"{v:+g}" if v == int(v) else f"{'+' if v > 0 else '-'}{abs(round(2 * v))}/2"
        if lab[0] == "E":
            if model.twoS_of(s) == 1:
                out.append(("S+" if lab[1] == 0 else "S-") + f"_{s}")
            else:
                out.append(f"|{m(lab[1])}><{m(lab[2])}|_{s}")
        else:
            out.append(f"(|{m(lab[1])}><{m(lab[1])}| - |{m(0)}><{m(0)}|)_{s}")
    return " ".join(out)


def delta_sz(key) -> int:
    """Change of 2 S^z_total by a product: each E_rc raises S^z by (c - r)."""
    return sum(2 * (lab[2] - lab[1]) for _, lab in key if lab[0] == "E")


def conserves_sz(model: Model, X=None, tol=TOL) -> bool:
    X = expansion(model) if X is None else X
    sc = _scale(X)
    return all(delta_sz(k) == 0 for k, v in X.items() if abs(v) > tol * sc)


def su2_invariant(model: Model, X=None, tol=TOL) -> bool:
    """[H, S^z_tot] = 0 and [H, S^+_tot] = 0 (then [H, S^-_tot] = 0 too, H being Hermitian)."""
    X = expansion(model) if X is None else X
    if not conserves_sz(model, X, tol):
        return False
    sc = _scale(X)
    C = {}
    for key, a in X.items():
        if abs(a) <= tol * sc * 1e-3:
            continue
        for pos, (s, lab) in enumerate(key):
            d = model.twoS_of(s) + 1
            Sp = spin_matrices(d - 1)["Sp"]
            B = _basis_matrix(lab, d)
            for lab2, v in decompose(B @ Sp - Sp @ B):
                new = key[:pos] + (() if lab2 == ("I",) else ((s, lab2),)) + key[pos + 1:]
                C[new] = C.get(new, 0.0) + a * v
    return all(abs(v) <= tol * sc for v in C.values())


def translation_symmetries(model: Model, X=None, tol=TOL) -> dict:
    """{name: bool} for every site permutation in geometry["translations"]: H invariant under it."""
    X = expansion(model) if X is None else X
    sc = _scale(X)
    out = {}
    N = model.N
    for name, perm in (model.geometry.get("translations") or {}).items():
        perm = list(perm)
        if sorted(perm) != list(range(N)) or any(model.twoS[perm[s]] != model.twoS[s] for s in range(N)):
            out[name] = False
            continue

        def mp(s):
            return (s // N) * N + perm[s % N]
        ok = True
        Y = {}
        for key, a in X.items():
            nk = tuple(sorted(((mp(s), lab) for s, lab in key), key=lambda t: t[0]))
            if model.infinite and nk and nk[0][0] >= N:      # keep the smallest site in the unit cell
                q = nk[0][0] // N
                nk = tuple((s - q * N, lab) for s, lab in nk)
            Y[nk] = Y.get(nk, 0.0) + a
        for k in set(X) | set(Y):
            if abs(X.get(k, 0.0) - Y.get(k, 0.0)) > tol * sc:
                ok = False
                break
        out[name] = ok
    return out


def report(model: Model, tol=TOL) -> dict:
    """Everything the reader checks: {"hash", "N", "S", "hermitian", "hermiticity_defects" (up to 10, in words),
    "hints": {"U1:Sz", "SU2", "real", "translations"}, "n_canonical_terms", "aliases"}."""
    model.validate()
    X = expansion(model)
    defects = hermiticity_defects(model, X, tol)
    sc = _scale(X)
    real = all(abs(np.imag(v)) <= tol * sc for v in X.values())
    u1 = conserves_sz(model, X, tol)
    return {"hash": model.hash, "N": model.N, "S": model.S, "bc": model.bc,
            "hermitian": not defects,
            "hermiticity_defects": [f"{key_str(model, k)}: {a:.6g} but conj of its adjoint {b:.6g}"
                                    for k, a, b in defects[:10]],
            "hints": {"U1:Sz": u1, "SU2": u1 and su2_invariant(model, X, tol), "real": real,
                      "translations": translation_symmetries(model, X, tol)},
            "n_canonical_terms": len(model.canonical()[0]),
            "aliases": model.geometry.get("aliases", [])}


def check(model: Model, tol=TOL) -> dict:
    """``report``, raising ModelError when H is not Hermitian (spec §5.2: a code never runs a non-Hermitian H)."""
    r = report(model, tol)
    if not r["hermitian"]:
        raise ModelError("H is not Hermitian: " + "; ".join(r["hermiticity_defects"][:5]))
    return r
