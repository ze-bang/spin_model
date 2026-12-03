"""The explicit form of a ``spin_model/1`` model: spin operators for any S, the terms, the canonical form and the
model hash. The lattice form (``lattice.py``) expands into this form; docs/spec.md is the specification.

Conventions (docs/spec.md §2): spin operators with hbar = 1, never Pauli matrices; a term is ``c * O_1 O_2 ... O_k``
with the rightmost factor acting first; site s has spin S_s and the basis |S_s, m>, digit k <-> m = S_s - k.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np

FORMAT = "spin_model/1"
OPS = ("Sx", "Sy", "Sz", "Sp", "Sm", "Id")
ADJOINT = {"Sx": "Sx", "Sy": "Sy", "Sz": "Sz", "Sp": "Sm", "Sm": "Sp", "Id": "Id"}
CTOL = 1e-14            # canonical coefficients with |c| <= CTOL are dropped
MAX_TWO_S = 40          # S <= 20
AXES = ("Sx", "Sy", "Sz")
# Sx, Sy in the ladder alphabet; every factor is a power of two or +-i times one, so the expansion is exact
EXPAND = {"Sx": ((0.5, "Sp"), (0.5, "Sm")), "Sy": ((-0.5j, "Sp"), (0.5j, "Sm"))}
TERM_KINDS = ("ops", "exchange", "field", "single_ion", "chirality")
TERM_KEYS = set(TERM_KINDS) | {"c", "hc", "sites", "frame", "on", "basis", "comment"}


class ModelError(ValueError):
    """The document or model is not valid spin_model/1, or a request cannot be met; the message says why."""


# ---- spin values and matrices -----------------------------------------------------------------------------------
def two_s(S) -> int:
    """2S as an integer, from 0.5, 1, 1.5, ... or a string "1/2", "3/2", "1"; ModelError unless S is a positive
    half-integer up to MAX_TWO_S / 2."""
    try:
        if isinstance(S, bool):
            raise TypeError
        if isinstance(S, str):
            a, _, b = S.strip().partition("/")
            val = int(a) / int(b) if b else float(a)
        else:
            val = float(S)
    except (TypeError, ValueError, ZeroDivisionError):
        raise ModelError(f"S = {S!r} is not a number") from None
    t = round(2 * val)
    if not (1 <= t <= MAX_TWO_S) or abs(2 * val - t) > 1e-12:
        raise ModelError(f"S = {S!r} is not a half-integer between 1/2 and {MAX_TWO_S // 2}")
    return int(t)


@functools.lru_cache(maxsize=None)
def spin_matrices(twoS: int) -> dict:
    """{"Sx", "Sy", "Sz", "Sp", "Sm", "Id"}: (2S+1) x (2S+1) matrices for spin S = twoS / 2, basis digit k <-> S^z =
    S - k (k = 0 is m = +S). Read-only arrays."""
    S = twoS / 2
    d = twoS + 1
    m = S - np.arange(d)
    Sp = np.zeros((d, d))
    for k in range(1, d):                       # S+ |m_k> = sqrt(S(S+1) - m_k(m_k+1)) |m_{k-1}>
        Sp[k - 1, k] = math.sqrt(S * (S + 1) - m[k] * (m[k] + 1))
    out = {"Sz": np.diag(m).astype(float), "Sp": Sp, "Sm": Sp.T.copy(), "Id": np.eye(d)}
    out["Sx"] = (out["Sp"] + out["Sm"]) / 2
    out["Sy"] = (out["Sp"] - out["Sm"]) / 2j
    for a in out.values():
        a.setflags(write=False)
    return out


def local_matrix(twoS: int, factors) -> np.ndarray:
    """The matrix of a product of operator names on one site of spin twoS / 2 (written order: the last acts first)."""
    mats = spin_matrices(twoS)
    out = np.eye(twoS + 1, dtype=complex)
    for o in factors:
        out = out @ mats[o]
    return out


def parse_c(c, where="") -> complex:
    """A coefficient: a real number or [re, im]."""
    try:
        if isinstance(c, (list, tuple)):
            if len(c) != 2:
                raise ValueError
            z = complex(float(c[0]), float(c[1]))
        elif isinstance(c, bool):
            raise ValueError
        else:
            z = complex(c)
    except (TypeError, ValueError):
        raise ModelError(f"{where}: coefficient {c!r} is not a number or [re, im]") from None
    if not (math.isfinite(z.real) and math.isfinite(z.imag)):
        raise ModelError(f"{where}: coefficient {c!r} is not finite")
    return z


def _fsum_c(parts) -> complex:
    """Exactly rounded sum of complex numbers (independent of their order); -0.0 written as 0.0."""
    parts = list(parts)
    return complex(math.fsum(p.real for p in parts) + 0.0, math.fsum(p.imag for p in parts) + 0.0)


def _real(x, where, shape=None):
    try:
        a = np.array(x, dtype=float)
    except (TypeError, ValueError):
        raise ModelError(f"{where}: {x!r} is not a real number array") from None
    if not np.all(np.isfinite(a)):
        raise ModelError(f"{where}: values must be finite")
    if shape is not None and a.shape != shape:
        raise ModelError(f"{where}: expected shape {shape}, got {a.shape}")
    return a


# ---- frames -----------------------------------------------------------------------------------------------------
def parse_frame(f, where="frame") -> np.ndarray:
    """A local frame as a 3 x 3 rotation R whose rows are the local x, y, z axes in global coordinates. Accepts the
    full matrix (orthonormal, det +1, within 1e-9) or {"z": [...], "x": [...]} (normalised here; x must be
    perpendicular to z; y = z cross x)."""
    if isinstance(f, dict):
        if set(f) - {"x", "z"} or "z" not in f or "x" not in f:
            raise ModelError(f"{where}: a frame dict has exactly the keys 'z' and 'x'")
        z = _real(f["z"], where + ".z", (3,))
        x = _real(f["x"], where + ".x", (3,))
        if np.linalg.norm(z) < 1e-12 or np.linalg.norm(x) < 1e-12:
            raise ModelError(f"{where}: zero axis")
        z, x = z / np.linalg.norm(z), x / np.linalg.norm(x)
        if abs(z @ x) > 1e-9:
            raise ModelError(f"{where}: x is not perpendicular to z (x.z = {z @ x:.3e})")
        R = np.array([x, np.cross(z, x), z])
    else:
        R = _real(f, where, (3, 3))
    if np.max(np.abs(R @ R.T - np.eye(3))) > 1e-9 or abs(np.linalg.det(R) - 1) > 1e-9:
        raise ModelError(f"{where}: rows must be an orthonormal right-handed frame (local x, y, z)")
    return R


# ---- terms ------------------------------------------------------------------------------------------------------
def adjoint_product(c: complex, ops) -> tuple:
    """(conj(c), ops^dagger): factors reversed, Sp <-> Sm."""
    return complex(c).conjugate(), tuple((ADJOINT[o], s) for o, s in reversed(ops))


def _matrix3(x, where, scalar="identity"):
    """A 3 x 3 real coupling from a scalar (times the identity, or times zz for scalar='zz'), a 3-list (diagonal) or
    a 3 x 3 nested list."""
    a = _real(x, where)
    if a.shape == ():
        if scalar == "identity":
            return float(a) * np.eye(3)
        out = np.zeros((3, 3))
        out[2, 2] = float(a)
        return out
    if a.shape == (3,):
        return np.diag(a)
    if a.shape == (3, 3):
        return a
    raise ModelError(f"{where}: expected a number, 3 numbers or a 3 x 3 matrix, got shape {a.shape}")


_EPS = np.zeros((3, 3, 3))
for _a, _b, _c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    _EPS[_a, _b, _c], _EPS[_a, _c, _b] = 1.0, -1.0


def term_products(t: dict, sites, frames, where: str, explicit: bool) -> list:
    """One term of a document applied to concrete sites -> [(c, ((op, site), ...))] in the ops alphabet.

    ``sites``: the sites of the term's members (bond: [from, to]; plaquette: its members; site term: [site]); in the
    explicit form the term's own "sites" (shortcuts) or the sites in "ops". ``frames``: callable site -> R or None.
    Shortcuts written with "frame": "global" are rotated into the sites' frames (spec §3.3)."""
    if not isinstance(t, dict):
        raise ModelError(f"{where}: a term is a JSON object")
    bad = set(t) - TERM_KEYS
    if bad:
        raise ModelError(f"{where}: unknown keys {sorted(bad)} (allowed: {sorted(TERM_KEYS)})")
    kinds = [k for k in TERM_KINDS if k in t]
    if len(kinds) != 1:
        raise ModelError(f"{where}: a term has exactly one of {TERM_KINDS}, found {kinds}")
    kind = kinds[0]
    frame = t.get("frame", "local")
    if frame not in ("local", "global"):
        raise ModelError(f"{where}: frame must be 'local' or 'global'")
    if kind != "ops" and "c" in t:
        raise ModelError(f"{where}: 'c' belongs to 'ops' terms; a shortcut carries its own couplings")
    if "hc" in t and kind != "ops":
        raise ModelError(f"{where}: 'hc' belongs to 'ops' terms")
    if kind == "ops" and frame == "global":
        raise ModelError(f"{where}: 'ops' terms act in the sites' own frames; 'frame': 'global' is for shortcuts")
    if explicit:
        if kind == "ops":
            if "sites" in t:
                raise ModelError(f"{where}: an explicit 'ops' term names its sites inside 'ops'")
        else:
            if "sites" not in t:
                raise ModelError(f"{where}: an explicit {kind!r} term needs 'sites'")
            sites = [_site_index(s, where) for s in t["sites"]]

    def R(k):
        return np.eye(3) if frames is None else frames(sites[k])

    def need(n):
        if len(sites) != n:
            raise ModelError(f"{where}: {kind!r} acts on {n} sites, got {len(sites)}")
        if len(set(sites)) != n:
            raise ModelError(f"{where}: {kind!r} needs {n} distinct sites, got {list(sites)} (on a small periodic "
                             f"cluster a bond can wrap onto one site)")

    out = []
    if kind == "ops":
        c = parse_c(t.get("c", 1.0), where)
        ops = t["ops"]
        if not isinstance(ops, list) or not ops:
            raise ModelError(f"{where}: 'ops' is a non-empty list of [op, index]")
        prod = []
        for k, f in enumerate(ops):
            if not isinstance(f, (list, tuple)) or len(f) != 2:
                raise ModelError(f"{where}: ops[{k}] = {f!r} is not [op, index]")
            o, idx = f
            if o not in OPS:
                raise ModelError(f"{where}: unknown operator {o!r}; allowed {OPS}")
            idx = _site_index(idx, where)
            if explicit:
                prod.append((o, idx))
            else:
                if idx >= len(sites):
                    raise ModelError(f"{where}: member index {idx} but the term's group has {len(sites)} members")
                prod.append((o, sites[idx]))
        out.append((c, tuple(prod)))
        if t.get("hc", False):
            out.append(adjoint_product(c, prod))
        elif "hc" in t and t["hc"] is not False:
            raise ModelError(f"{where}: 'hc' is true or false")
        return out
    if kind == "exchange":
        need(2)
        J = _matrix3(t["exchange"], where + ".exchange")
        if frame == "global":
            J = R(0) @ J @ R(1).T
        for a in range(3):
            for b in range(3):
                if J[a, b] != 0.0:
                    out.append((complex(J[a, b]), ((AXES[a], sites[0]), (AXES[b], sites[1]))))
    elif kind == "field":
        need(1)
        h = _real(t["field"], where + ".field", (3,))
        if frame == "global":
            h = R(0) @ h
        out = [(complex(h[a]), ((AXES[a], sites[0]),)) for a in range(3) if h[a] != 0.0]
    elif kind == "single_ion":
        need(1)
        D = _matrix3(t["single_ion"], where + ".single_ion", scalar="zz")
        if frame == "global":
            D = R(0) @ D @ R(0).T
        out = [(complex(D[a, b]), ((AXES[a], sites[0]), (AXES[b], sites[0])))
               for a in range(3) for b in range(3) if D[a, b] != 0.0]
    elif kind == "chirality":
        need(3)
        chi = float(_real(t["chirality"], where + ".chirality", ()))
        T = _EPS
        if frame == "global":
            T = np.einsum("abc,ia,jb,kc->ijk", _EPS, R(0), R(1), R(2))
        out = [(complex(chi * T[a, b, c]), ((AXES[a], sites[0]), (AXES[b], sites[1]), (AXES[c], sites[2])))
               for a in range(3) for b in range(3) for c in range(3) if chi * T[a, b, c] != 0.0]
    return out


def _site_index(s, where):
    if isinstance(s, bool) or not isinstance(s, (int, np.integer)) or s < 0:
        raise ModelError(f"{where}: index {s!r} is not a non-negative integer")
    return int(s)


# ---- the model --------------------------------------------------------------------------------------------------
@dataclass
class Model:
    """A model in explicit form. ``terms``: [(complex c, ((op, site), ...))] as written (shortcuts expanded), the
    rightmost factor acting first. ``twoS``: 2S per site (per unit-cell site when ``bc == "infinite"``: then
    H = sum over every translation by a multiple of N of the terms, a term's smallest site lies in [0, N) and its
    others may lie beyond, site s having the spin of s mod N). ``constant``: the energy shift, written explicitly
    (per unit cell when infinite). ``frames``: None or one 3 x 3 rotation per site (rows: local x, y, z axes in
    global coordinates); operators act in their site's frame. ``geometry`` and ``meta`` are carried along, not
    hashed."""
    N: int
    twoS: list
    terms: list
    constant: complex = 0j
    bc: str = "finite"
    name: str = ""
    energy_unit: str = ""
    frames: list | None = None
    geometry: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    # ---- basic properties -----------------------------------------------------------------------------------------
    @property
    def infinite(self) -> bool:
        return self.bc == "infinite"

    @property
    def S(self) -> list:
        return [t / 2 for t in self.twoS]

    @property
    def uniform_S(self):
        """S when every site has the same S, else None."""
        return self.twoS[0] / 2 if len(set(self.twoS)) == 1 else None

    def twoS_of(self, site: int) -> int:
        return self.twoS[site % self.N]

    def frame(self, site: int) -> np.ndarray:
        return np.eye(3) if self.frames is None else np.asarray(self.frames[site % self.N])

    def hilbert_dim(self) -> int:
        return math.prod(t + 1 for t in self.twoS)

    # ---- checks -----------------------------------------------------------------------------------------------------
    def validate(self):
        """Indices, S values, operators and frames (spec §5.1). Hermiticity and the symmetry hints are in checks.py."""
        if isinstance(self.N, bool) or not isinstance(self.N, (int, np.integer)) or self.N < 1:
            raise ModelError(f"N = {self.N!r} must be a positive integer")
        if len(self.twoS) != self.N:
            raise ModelError(f"{len(self.twoS)} spin values for N = {self.N} sites")
        for k, t in enumerate(self.twoS):
            if not (isinstance(t, (int, np.integer)) and 1 <= t <= MAX_TWO_S):
                raise ModelError(f"site {k}: 2S = {t!r} must be an integer in [1, {MAX_TWO_S}]")
        if self.bc not in ("finite", "infinite"):
            raise ModelError(f"bc must be 'finite' or 'infinite', not {self.bc!r}")
        for c, ops in self.terms:
            if not (math.isfinite(complex(c).real) and math.isfinite(complex(c).imag)):
                raise ModelError(f"term {c} {ops}: coefficient not finite")
            for o, s in ops:
                if o not in OPS:
                    raise ModelError(f"term {c} {ops}: unknown operator {o!r}; allowed {OPS}")
                if isinstance(s, bool) or not isinstance(s, (int, np.integer)) or s < 0:
                    raise ModelError(f"term {c} {ops}: site {s!r} is not a non-negative integer")
                if not self.infinite and s >= self.N:
                    raise ModelError(f"term {c} {ops}: site {s} out of range for N = {self.N}")
            if self.infinite and ops and min(s for _, s in ops) >= self.N:
                raise ModelError(f"term {c} {ops}: in an infinite model a term's smallest site lies in [0, {self.N})")
        if self.frames is not None:
            if len(self.frames) != self.N:
                raise ModelError(f"{len(self.frames)} frames for N = {self.N} sites")
            for k, f in enumerate(self.frames):
                parse_frame(np.asarray(f).tolist(), f"frames[{k}]")

    # ---- canonical form and hash ----------------------------------------------------------------------------------
    def canonical(self):
        """(terms, constant): Sx, Sy expanded into Sp, Sm; Id dropped; factors ordered by site (factors on one site
        keep their order); products that vanish on a site (e.g. S+ S+ at S = 1/2) dropped; equal terms merged with
        an exactly rounded sum; |c| <= 1e-14 dropped; terms sorted by (sites, operators). Terms are
        [(complex, ((op, site), ...))] with op in Sz, Sp, Sm. Independent of the order of terms and of factors on
        different sites (spec §4)."""
        self.validate()
        acc = {}
        const = [complex(self.constant)]
        for c, ops in self.terms:
            partial = [(complex(c), ())]
            for o, s in ops:
                if o == "Id":
                    continue
                choices = EXPAND.get(o, ((1.0, o),))
                partial = [(pc * f, pl + ((oo, int(s)),)) for pc, pl in partial for f, oo in choices]
            for pc, pl in partial:
                key = tuple(sorted(pl, key=lambda t: t[1]))      # stable: same-site order kept
                if not key:
                    const.append(pc)
                elif not self._vanishes(key):
                    acc.setdefault(key, []).append(pc)
        terms = []
        for key, parts in acc.items():
            c = _fsum_c(parts)
            if abs(c) > CTOL:
                terms.append((c, key))
        terms.sort(key=lambda t: ([s for _, s in t[1]], [o for o, _ in t[1]]))
        return terms, _fsum_c(const)

    def _vanishes(self, key) -> bool:
        groups = {}
        for o, s in key:
            groups.setdefault(s, []).append(o)
        for s, fac in groups.items():
            if len(fac) > 1 and not np.any(local_matrix(self.twoS_of(s), fac)):
                return True
        return False

    def canonical_json(self) -> str:
        """The canonical explicit form whose SHA-256 is the model hash (spec §4): format, N, 2S per site, bc,
        constant and canonical terms; not the name, units, frames, geometry or meta."""
        terms, const = self.canonical()
        doc = {"format": FORMAT, "N": int(self.N), "twoS": [int(t) for t in self.twoS], "bc": self.bc,
               "constant": [const.real, const.imag],
               "terms": [[c.real, c.imag, [[o, int(s)] for o, s in ops]] for c, ops in terms]}
        return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)

    @property
    def hash(self) -> str:
        """The model hash: SHA-256 of ``canonical_json()``."""
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()

    # ---- serialisation ----------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        """The explicit-form document (terms as written; loading it back gives the same hash)."""
        S = self.uniform_S
        d = {"format": FORMAT, "name": self.name, "energy_unit": self.energy_unit, "N": int(self.N),
             "S": S if S is not None else [t / 2 for t in self.twoS],
             "terms": [{"c": [complex(c).real, complex(c).imag], "ops": [[o, int(s)] for o, s in ops]}
                       for c, ops in self.terms],
             "constant": [complex(self.constant).real, complex(self.constant).imag]}
        if self.infinite:
            d["bc"] = "infinite"
        if self.frames is not None:
            d["frames"] = [np.asarray(f).tolist() for f in self.frames]
        if self.geometry:
            d["geometry"] = self.geometry
        if self.meta:
            d["meta"] = self.meta
        return d

    def to_json(self, indent=None) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def save(self, path, indent=1):
        with open(path, "w") as f:
            f.write(self.to_json(indent=indent))


DOC_KEYS_EXPLICIT = {"format", "name", "energy_unit", "description", "meta", "N", "S", "bc", "frames", "terms",
                     "constant", "geometry"}


def model_from_explicit(doc: dict) -> Model:
    """A Model from an explicit-form document (spec §3.1)."""
    bad = set(doc) - DOC_KEYS_EXPLICIT
    if bad:
        raise ModelError(f"unknown top-level keys {sorted(bad)} for the explicit form")
    N = doc.get("N")
    if isinstance(N, bool) or not isinstance(N, int) or N < 1:
        raise ModelError(f"N = {N!r} must be a positive integer")
    S = doc.get("S", 0.5)
    if isinstance(S, list):
        if len(S) != N:
            raise ModelError(f"S has {len(S)} entries for N = {N}")
        twoS = [two_s(x) for x in S]
    else:
        twoS = [two_s(S)] * N
    bc = doc.get("bc", "finite")
    frames = None
    if doc.get("frames") is not None:
        if len(doc["frames"]) != N:
            raise ModelError(f"frames has {len(doc['frames'])} entries for N = {N}")
        frames = [parse_frame(f, f"frames[{k}]") for k, f in enumerate(doc["frames"])]
    if not isinstance(doc.get("terms", []), list):
        raise ModelError("'terms' is a list")
    terms = []
    for k, t in enumerate(doc.get("terms", [])):
        if isinstance(t, dict) and "on" in t:
            raise ModelError(f"terms[{k}]: 'on' belongs to the lattice form")
        terms += term_products(t, None, (lambda s: frames[s % N]) if frames else None, f"terms[{k}]",
                               explicit=True)
    m = Model(N=N, twoS=twoS, terms=terms, constant=parse_c(doc.get("constant", 0.0), "constant"), bc=bc,
              name=str(doc.get("name", "")), energy_unit=str(doc.get("energy_unit", "")),
              frames=[f.tolist() for f in frames] if frames else None, geometry=dict(doc.get("geometry", {})),
              meta=dict(doc.get("meta", {})))
    m.validate()
    return m


def tile(model: Model, ncells: int, boundary: str = "ring", name: str | None = None) -> Model:
    """The finite model of ``ncells`` unit cells of an infinite model, on a ring (sites modulo ncells * N; for exact
    diagonalization of the same terms) or an open strip (terms leaving the strip dropped)."""
    if not model.infinite:
        raise ModelError("tile: the model is not infinite")
    Ntot = ncells * model.N
    terms = []
    for k in range(ncells):
        for c, ops in model.terms:
            sites = [s + k * model.N for _, s in ops]
            if boundary == "ring":
                if len({s % Ntot for (o, _), s in zip(ops, sites) if o != "Id"}) < \
                        len({s for (o, s) in ops if o != "Id"}):
                    raise ModelError(f"tile: term {ops} wraps onto itself on a ring of {ncells} cells")
                sites = [s % Ntot for s in sites]
            elif boundary == "open":
                if max(sites) >= Ntot:
                    continue
            else:
                raise ModelError("boundary must be 'ring' or 'open'")
            terms.append((c, tuple((o, s) for (o, _), s in zip(ops, sites))))
    frames = None if model.frames is None else [model.frames[s % model.N] for s in range(Ntot)]
    return Model(N=Ntot, twoS=[model.twoS[s % model.N] for s in range(Ntot)], terms=terms,
                 constant=complex(model.constant) * ncells, bc="finite", name=name or f"{model.name}_x{ncells}",
                 energy_unit=model.energy_unit, frames=frames,
                 geometry={"tiled": {"ncells": ncells, "boundary": boundary}}, meta=dict(model.meta))
