"""Reference exact diagonalization (docs/spec.md §5.3): sparse, any S on each site, finite models up to about 10^6
states (the default limit is 2 x 10^6). Every code is checked against it.

Basis states are mixed-radix integers: code = sum_s k_s P_s with digit k_s in [0, 2 S_s], k_s <-> m_s = S_s - k_s,
and P_0 = 1, P_{s+1} = P_s (2 S_s + 1). A sector of total S^z keeps the codes with sum_s m_s = S^z.
"""
from __future__ import annotations

import math

import numpy as np

from .core import Model, ModelError, spin_matrices

# scipy is imported inside the functions that need it, so that the rest of spin_model runs on numpy alone

MAX_STATES = 2_000_000
DENSE_MAX = 3000


class SectorError(ModelError):
    """A term leaves the requested S^z sector (total S^z is not conserved)."""


def _radix(model: Model):
    d = np.array([t + 1 for t in model.twoS], dtype=np.int64)
    pw = np.ones(model.N, dtype=np.int64)
    for s in range(1, model.N):
        pw[s] = pw[s - 1] * d[s - 1]
    return d, pw


def sector_dim(model: Model, twoSz=None) -> int:
    """Number of states of the sector (twoSz = 2 S^z_total), or of the whole space."""
    if twoSz is None:
        return model.hilbert_dim()
    K2 = sum(model.twoS) - twoSz
    if K2 % 2 or K2 < 0 or K2 > 2 * sum(model.twoS):
        return 0
    K = K2 // 2
    ways = np.zeros(K + 1, dtype=object)
    ways[0] = 1
    for t in model.twoS:
        new = np.zeros(K + 1, dtype=object)
        for k in range(t + 1):
            new[k:] += ways[:K + 1 - k]
        ways = new
    return int(ways[K])


def basis(model: Model, twoSz=None, max_states=MAX_STATES) -> np.ndarray:
    """Sorted codes of the sector (twoSz = 2 S^z_total) or of the whole space (twoSz None)."""
    if model.infinite:
        raise ModelError("ed: an infinite model has no finite basis; tile it onto a ring first (spin_model.tile)")
    n = sector_dim(model, twoSz)
    if n == 0:
        raise SectorError(f"no states with 2 S^z = {twoSz}")
    if n > max_states:
        raise ModelError(f"ed: {n} states exceed the limit {max_states} (raise max_states if memory allows)")
    d, pw = _radix(model)
    if twoSz is None:
        return np.arange(n, dtype=np.int64)
    K = (sum(model.twoS) - twoSz) // 2
    rem = np.concatenate([np.cumsum((d - 1)[::-1])[::-1][1:], [0]])    # digits still available after site s
    codes = np.zeros(1, dtype=np.int64)
    sums = np.zeros(1, dtype=np.int64)
    for s in range(model.N):
        cs, ss = [], []
        for k in range(int(d[s])):
            ok = (sums + k <= K) & (sums + k + rem[s] >= K)
            cs.append(codes[ok] + k * pw[s])
            ss.append(sums[ok] + k)
        codes, sums = np.concatenate(cs), np.concatenate(ss)
    codes.sort()
    return codes


def hamiltonian(model: Model, twoSz=None, states=None, max_states=MAX_STATES):
    """(H, states): sparse H on the sector (twoSz), the whole space (None), or a given sorted list of codes that the
    terms must map into itself. Real when every matrix element is real."""
    import scipy.sparse as sp
    terms, const = model.canonical()
    if states is None:
        states = basis(model, twoSz, max_states)
        closed = twoSz is not None
    else:
        states = np.asarray(states, dtype=np.int64)
        if np.any(np.diff(states) <= 0):
            raise ModelError("ed: states must be sorted and distinct")
        closed = True
    d, pw = _radix(model)
    S = np.array([t / 2 for t in model.twoS])
    n = len(states)
    H = sp.csr_matrix((n, n), dtype=complex)
    rows, cols, vals, held = [], [], [], 0

    def flush():
        nonlocal H, rows, cols, vals, held
        if rows:
            H = H + sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                  shape=(n, n)).tocsr()
        rows, cols, vals, held = [], [], [], 0

    for c, ops in terms:
        cur = states.copy()
        amp = np.full(n, complex(c))
        for o, s in reversed(ops):               # the rightmost factor acts first
            m = (cur // pw[s]) % d[s]
            sz = S[s] - m
            if o == "Sz":
                amp = amp * sz
            elif o == "Sp":
                ok = m > 0
                amp = np.where(ok, amp * np.sqrt(np.maximum(S[s] * (S[s] + 1) - sz * (sz + 1), 0.0)), 0.0)
                cur = np.where(ok, cur - pw[s], cur)
            elif o == "Sm":
                ok = m < d[s] - 1
                amp = np.where(ok, amp * np.sqrt(np.maximum(S[s] * (S[s] + 1) - sz * (sz - 1), 0.0)), 0.0)
                cur = np.where(ok, cur + pw[s], cur)
            else:
                raise ModelError(f"ed: canonical operator expected, got {o!r}")
        keep = np.nonzero(amp != 0)[0]
        if closed:
            tgt = np.searchsorted(states, cur[keep])
            tgt_c = np.minimum(tgt, n - 1)
            if np.any(states[tgt_c] != cur[keep]):
                raise SectorError(f"term {c} {ops} leaves the {'sector' if twoSz is not None else 'given basis'}")
        else:
            tgt = cur[keep]
        rows.append(tgt)
        cols.append(keep)
        vals.append(amp[keep])
        held += len(keep)
        if held > 20_000_000:
            flush()
    flush()
    if const:
        H = H + const * sp.identity(n, format="csr")
    if H.nnz == 0 or np.abs(H.data.imag).max() == 0:
        H = H.real.tocsr()
    return H, states


def eigensystem(H, k=1, vectors=False, tol=1e-13):
    """The k lowest eigenvalues (and vectors) of a sparse Hermitian H: dense below DENSE_MAX states, else Lanczos."""
    import scipy.sparse.linalg as sla
    n = H.shape[0]
    k = min(k, n)
    if n <= DENSE_MAX:
        w, v = np.linalg.eigh(H.toarray())
        w, v = w[:k], v[:, :k]
    else:
        w, v = sla.eigsh(H, k=k, which="SA", tol=tol, ncv=max(30, 2 * k + 1))
        o = np.argsort(w)
        w, v = w[o], v[:, o]
    return (w, v) if vectors else w


def ground_state(model: Model, twoSz=None, k=1, vectors=False, max_states=MAX_STATES):
    """The k lowest levels of a sector (twoSz = 2 S^z_total) or of the whole space (twoSz None). With ``vectors``:
    (energies, vectors, states)."""
    H, states = hamiltonian(model, twoSz, max_states=max_states)
    if vectors:
        w, v = eigensystem(H, k, vectors=True)
        return w, v, states
    return eigensystem(H, k)


def sectors(model: Model) -> list:
    """Every 2 S^z_total value of the model, lowest first."""
    tot = sum(model.twoS)
    return list(range(-tot, tot + 1, 2))


def lowest_by_sector(model: Model, max_states=MAX_STATES) -> dict:
    """{2 S^z: lowest energy} over every sector (the model must conserve total S^z)."""
    out = {}
    for tz in sectors(model):
        out[tz] = float(ground_state(model, tz, max_states=max_states)[0])
    return out


def ground_energy(model: Model, max_states=MAX_STATES) -> dict:
    """The lowest energy of the whole space: {"E0", "twoSz" (sector of the lowest level, None without S^z
    conservation), "by_sector" (if conserved)}. Uses the S^z sectors when total S^z is conserved."""
    from .checks import conserves_sz
    if conserves_sz(model):
        by = lowest_by_sector(model, max_states)
        tz = min(by, key=lambda t: (by[t], abs(t)))
        return {"E0": by[tz], "twoSz": tz, "by_sector": by}
    return {"E0": float(ground_state(model, None, max_states=max_states)[0]), "twoSz": None, "by_sector": None}


def dense_hamiltonian(model: Model) -> np.ndarray:
    """H as a dense matrix built by Kronecker products of the terms as written (not the canonical form): an
    independent check of the canonical form and of ``hamiltonian`` (small models only)."""
    if model.infinite:
        raise ModelError("dense_hamiltonian: finite models only")
    n = model.hilbert_dim()
    if n > 5000:
        raise ModelError("dense_hamiltonian: at most 5000 states")
    H = np.zeros((n, n), dtype=complex)
    for c, ops in model.terms:
        loc = {}
        for o, s in ops:
            loc[s] = loc.get(s, np.eye(model.twoS[s] + 1)) @ spin_matrices(model.twoS[s])[o]
        M = np.ones((1, 1))
        for s in reversed(range(model.N)):            # site 0 is the least significant digit
            M = np.kron(M, loc.get(s, np.eye(model.twoS[s] + 1)))
        H += complex(c) * M
    return H + complex(model.constant) * np.eye(n)


def sz_values(model: Model, states) -> np.ndarray:
    """(N, len(states)) array of S^z_s of each basis state."""
    d, pw = _radix(model)
    return np.stack([model.twoS[s] / 2 - (states // pw[s]) % d[s] for s in range(model.N)])


def expectation_szsz(model: Model, vec, states) -> np.ndarray:
    """<S^z_i S^z_j> of one state given on ``states``."""
    p = np.abs(vec) ** 2
    z = sz_values(model, states)
    return (z * p) @ z.T


def dim_estimate(model: Model) -> int:
    return math.prod(t + 1 for t in model.twoS)
