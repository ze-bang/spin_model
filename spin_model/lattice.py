"""The lattice form of a ``spin_model/1`` document and its expansion into the explicit form (docs/spec.md §3.2).

A lattice is a unit cell (primitive vectors, basis sites each with S and an optional local frame) in 1, 2 or 3
dimensions. A cluster is either ``L`` cells along each primitive vector, each direction open, periodic or (direction 0
only) infinite, or an integer ``supercell`` (fully periodic). Bonds are pairs of basis sites with a cell displacement,
or a neighbour shell of the infinite lattice; plaquettes are lists of (basis site, cell offset); terms attach to bond
types, plaquette types or sites.

Site order (spec §3.2.4): cells in lexicographic order of their integer coordinates, direction ``order[0]`` outermost
(default 0, 1, 2), the basis index innermost: site = cell_index * n_basis + b. For a supercell the cells are the
integer points with fractional supercell coordinates in [0, 1), sorted lexicographically. With an infinite direction
0, the MPS unit cell is the ``L[0]`` columns 0 .. L[0]-1 and site s + q N lies in the q-th later cell.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .core import FORMAT, Model, ModelError, parse_c, parse_frame, term_products, two_s

DOC_KEYS_LATTICE = {"format", "name", "energy_unit", "description", "meta", "lattice", "cluster", "bonds",
                    "plaquettes", "terms", "constant"}
BCS = ("open", "periodic", "infinite")
DTOL = 1e-6     # two distances are one shell when they differ by less than DTOL times the nearest-neighbour distance


class _Lattice:
    def __init__(self, lat: dict):
        if not isinstance(lat, dict) or set(lat) - {"vectors", "basis", "comment"}:
            raise ModelError("'lattice' has the keys 'vectors' and 'basis'")
        A = np.array(lat.get("vectors"), dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] not in (1, 2, 3):
            raise ModelError(f"lattice.vectors: expected 1, 2 or 3 vectors of that dimension, got shape {A.shape}")
        if abs(np.linalg.det(A)) < 1e-12:
            raise ModelError("lattice.vectors are linearly dependent")
        self.A, self.dim = A, A.shape[0]
        basis = lat.get("basis")
        if not isinstance(basis, list) or not basis:
            raise ModelError("lattice.basis is a non-empty list of sites")
        self.pos, self.twoS, self.frames, self.labels = [], [], [], []
        for k, b in enumerate(basis):
            if not isinstance(b, dict) or set(b) - {"pos", "S", "frame", "label"} or "pos" not in b:
                raise ModelError(f"lattice.basis[{k}]: keys 'pos' (required), 'S', 'frame', 'label'")
            p = np.array(b["pos"], dtype=float)
            if p.shape != (self.dim,):
                raise ModelError(f"lattice.basis[{k}].pos must have {self.dim} components")
            self.pos.append(p)
            self.twoS.append(two_s(b.get("S", 0.5)))
            self.frames.append(None if b.get("frame") is None else parse_frame(b["frame"],
                                                                                 f"lattice.basis[{k}].frame"))
            self.labels.append(str(b.get("label", k)))
        self.nb = len(basis)
        self._radii = None

    def r(self, b, d):
        return np.asarray(d, float) @ self.A + self.pos[b]

    def shell_pairs(self, k: int):
        """Bonds of the k-th neighbour shell of the infinite lattice as (b1, b2, d), each unordered pair once:
        b1 < b2, or b1 == b2 with d lexicographically positive. Returns (pairs, radius)."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ModelError(f"shell {k!r} must be a positive integer")
        smin = float(np.linalg.svd(self.A, compute_uv=False).min())
        span = max(float(np.linalg.norm(p - q)) for p in self.pos for q in self.pos)
        R = 2
        while True:
            dists = []
            for b1, b2 in itertools.product(range(self.nb), repeat=2):
                for d in itertools.product(range(-R, R + 1), repeat=self.dim):
                    dist = float(np.linalg.norm(self.r(b2, d) - self.pos[b1]))
                    if dist > 1e-9:
                        dists.append(dist)
            dists.sort()
            radii = []
            for x in dists:
                if not radii or x - radii[-1] > DTOL * dists[0]:
                    radii.append(x)
            # complete when the box reaches beyond the k-th radius in every direction
            if len(radii) >= k and (R - 1) * smin > radii[k - 1] + span:
                break
            R += 1
            if R > 40:
                raise ModelError(f"shell {k}: not found within 40 cells")
        rad = radii[k - 1]
        pairs = []
        for b1, b2 in itertools.product(range(self.nb), repeat=2):
            for d in itertools.product(range(-R, R + 1), repeat=self.dim):
                dist = float(np.linalg.norm(self.r(b2, d) - self.pos[b1]))
                if abs(dist - rad) <= DTOL * dists[0] and (b1 < b2 or (b1 == b2 and d > (0,) * self.dim)):
                    pairs.append((b1, b2, tuple(d)))
        return pairs, rad


class _Cluster:
    def __init__(self, cl: dict, dim: int, nb: int):
        if not isinstance(cl, dict) or set(cl) - {"L", "bc", "supercell", "order", "allow_alias", "comment"}:
            raise ModelError("'cluster' has the keys 'L' and 'bc', or 'supercell', and optional 'order', "
                             "'allow_alias'")
        self.dim, self.nb = dim, nb
        self.allow_alias = bool(cl.get("allow_alias", False))
        if ("L" in cl) == ("supercell" in cl):
            raise ModelError("cluster: give exactly one of 'L' and 'supercell'")
        if "L" in cl:
            L = cl["L"]
            if not isinstance(L, list) or len(L) != dim or any(isinstance(x, bool) or not isinstance(x, int)
                                                                or x < 1 for x in L):
                raise ModelError(f"cluster.L: {dim} positive integers")
            bc = cl.get("bc", "open")
            bc = [bc] * dim if isinstance(bc, str) else bc
            if not isinstance(bc, list) or len(bc) != dim or any(b not in BCS for b in bc):
                raise ModelError(f"cluster.bc: one of {BCS} per direction")
            if any(b == "infinite" for b in bc[1:]):
                raise ModelError("cluster.bc: only direction 0 may be infinite (the MPS direction)")
            order = cl.get("order", list(range(dim)))
            if sorted(order) != list(range(dim)):
                raise ModelError(f"cluster.order: a permutation of {list(range(dim))}")
            if bc[0] == "infinite" and order[0] != 0:
                raise ModelError("cluster.order: the infinite direction 0 must be outermost")
            self.L, self.bc, self.order, self.M = list(L), list(bc), list(order), None
            ranges = [range(L[o]) for o in order]
            cells = []
            for t in itertools.product(*ranges):
                n = [0] * dim
                for o, x in zip(order, t):
                    n[o] = x
                cells.append(tuple(n))
        else:
            if "bc" in cl and cl["bc"] not in ("periodic", ["periodic"] * dim):
                raise ModelError("cluster: a supercell is periodic in every direction")
            if "order" in cl:
                raise ModelError("cluster: 'order' applies to 'L' clusters")
            M = np.array(cl["supercell"])
            if M.shape != (dim, dim) or not np.issubdtype(M.dtype, np.integer):
                raise ModelError(f"cluster.supercell: a {dim} x {dim} integer matrix (rows: supercell vectors)")
            det = round(abs(np.linalg.det(M)))
            if det < 1:
                raise ModelError("cluster.supercell is singular")
            self.M, self.Minv, self.L, self.bc, self.order = M, np.linalg.inv(M), None, ["periodic"] * dim, None
            corners = np.array([np.array(s) @ M for s in itertools.product((0, 1), repeat=dim)])
            lo, hi = corners.min(axis=0), corners.max(axis=0)
            cells = []
            for n in itertools.product(*[range(int(a), int(b) + 1) for a, b in zip(lo, hi)]):
                f = np.array(n) @ self.Minv
                if np.all(f > -1e-9) and np.all(f < 1 - 1e-9):
                    cells.append(tuple(int(x) for x in n))
            cells.sort()
            if len(cells) != det:
                raise ModelError(f"cluster.supercell: found {len(cells)} cells, expected |det| = {det}")
        self.cells = cells
        self.index = {c: k for k, c in enumerate(cells)}
        self.ncells = len(cells)
        self.N = self.ncells * nb
        self.infinite = self.bc[0] == "infinite"

    def wrap(self, n):
        """The cell's representative inside the cluster, or None if it lies beyond an open edge (infinite direction
        0: kept as is)."""
        n = list(n)
        if self.M is not None:
            f = np.floor(np.array(n) @ self.Minv + 1e-9)
            return tuple(int(x) for x in np.array(n) - np.rint(f @ self.M).astype(int))
        for k in range(self.dim):
            if self.bc[k] == "periodic":
                n[k] %= self.L[k]
            elif self.bc[k] == "open" and not 0 <= n[k] < self.L[k]:
                return None
        return tuple(n)

    def place(self, members):
        """Sites of a group of members [(b, cell)] anchored in the cluster: None if one falls off an open edge. For an
        infinite direction the group is shifted by a multiple of L[0] so that its smallest column lies in the MPS
        unit cell (each physical group then appears once per unit cell)."""
        cells = [self.wrap(n) for _, n in members]
        if any(c is None for c in cells):
            return None
        if self.infinite:
            q = min(c[0] for c in cells) // self.L[0]
            cells = [(c[0] - q * self.L[0],) + tuple(c[1:]) for c in cells]
        out = []
        for (b, _), c in zip(members, cells):
            if self.infinite:
                q, x = divmod(c[0], self.L[0])
                out.append(q * self.N + self.index[(x,) + tuple(c[1:])] * self.nb + b)
            else:
                out.append(self.index[c] * self.nb + b)
        return out


def expand(doc: dict) -> Model:
    """The explicit-form Model of a lattice-form document (spec §3.2)."""
    bad = set(doc) - DOC_KEYS_LATTICE
    if bad:
        raise ModelError(f"unknown top-level keys {sorted(bad)} for the lattice form")
    lat = _Lattice(doc.get("lattice"))
    if "cluster" not in doc:
        raise ModelError("the lattice form needs a 'cluster'")
    cl = _Cluster(doc["cluster"], lat.dim, lat.nb)
    N = cl.N

    def frame_of(s):
        f = lat.frames[s % N % lat.nb]
        return np.eye(3) if f is None else f

    # bond types and plaquette types -> member templates [(b, d), ...]
    groups, shells = {}, {}
    for name, bd in (doc.get("bonds") or {}).items():
        if name == "sites" or name in (doc.get("plaquettes") or {}):
            raise ModelError(f"bond type {name!r}: the name is taken")
        if not isinstance(bd, dict) or len(set(bd) - {"comment"}) != 1 or not ({"shell", "pairs"} & set(bd)):
            raise ModelError(f"bonds.{name}: exactly one of 'shell' or 'pairs'")
        if "shell" in bd:
            pairs, rad = lat.shell_pairs(bd["shell"])
            shells[name] = (bd["shell"], rad)
        else:
            pairs = []
            for k, p in enumerate(bd["pairs"]):
                if not isinstance(p, list) or len(p) != 3:
                    raise ModelError(f"bonds.{name}.pairs[{k}]: [from basis, to basis, cell displacement]")
                b1, b2, d = p
                if not all(isinstance(b, int) and 0 <= b < lat.nb for b in (b1, b2)):
                    raise ModelError(f"bonds.{name}.pairs[{k}]: basis index out of range")
                if not isinstance(d, list) or len(d) != lat.dim or not all(isinstance(x, int) for x in d):
                    raise ModelError(f"bonds.{name}.pairs[{k}]: displacement has {lat.dim} integers")
                pairs.append((b1, b2, tuple(d)))
        groups[name] = [[(b1, (0,) * lat.dim), (b2, d)] for b1, b2, d in pairs]
    for name, mem in (doc.get("plaquettes") or {}).items():
        if name == "sites":
            raise ModelError("plaquette type 'sites': the name is taken")
        if not isinstance(mem, list) or len(mem) < 2:
            raise ModelError(f"plaquettes.{name}: a list of at least two members [basis, cell offset]")
        tpl = []
        for k, m in enumerate(mem):
            if not isinstance(m, list) or len(m) != 2 or not isinstance(m[0], int) or not 0 <= m[0] < lat.nb \
                    or not isinstance(m[1], list) or len(m[1]) != lat.dim:
                raise ModelError(f"plaquettes.{name}[{k}]: [basis index, cell offset of {lat.dim} integers]")
            tpl.append((m[0], tuple(m[1])))
        groups[name] = [tpl]

    # instances of every group on the cluster; problems are refusals only for the groups that terms use
    used = {t.get("on") for t in doc.get("terms", []) if isinstance(t, dict)}
    inst, aliases, unused_problems = {}, [], {}
    for name, tpls in groups.items():
        seen = {}
        out = []
        for n in cl.cells:
            for tpl in tpls:
                sites = cl.place([(b, tuple(x + y for x, y in zip(n, d))) for b, d in tpl])
                if sites is None:
                    continue
                if len(set(sites)) < len(sites):
                    if name in used:
                        raise ModelError(f"{name}: an instance at cell {n} visits a site twice ({sites}): the "
                                         f"cluster is too small along a periodic direction")
                    unused_problems[name] = "visits a site twice"
                    continue
                key = frozenset(sites)
                if key in seen:
                    if name in used:
                        aliases.append((name, sorted(sites)))
                    else:
                        unused_problems[name] = "alias"
                seen[key] = True
                out.append(sites)
        inst[name] = out
    shell_pairs = {}
    for name in shells:
        if name in used:
            for s in inst[name]:
                shell_pairs.setdefault(frozenset(s), []).append(name)
    aliases += [("shells " + "+".join(v), sorted(k)) for k, v in shell_pairs.items() if len(set(v)) > 1]
    if aliases and not cl.allow_alias:
        raise ModelError(f"{len(aliases)} groups of sites are joined more than once on this cluster (an image wraps "
                         f"around a small periodic direction), e.g. {aliases[:3]}; use a larger cluster or set "
                         f"cluster.allow_alias = true to keep every image")
    site_inst = [[s] for s in range(N)]

    terms = []
    if not isinstance(doc.get("terms", []), list):
        raise ModelError("'terms' is a list")
    for k, t in enumerate(doc.get("terms", [])):
        where = f"terms[{k}]"
        if not isinstance(t, dict) or "on" not in t:
            raise ModelError(f"{where}: a lattice-form term names its group in 'on' (a bond type, a plaquette type "
                             f"or 'sites')")
        if "sites" in t:
            raise ModelError(f"{where}: 'sites' belongs to the explicit form; lattice terms use 'on'")
        on = t["on"]
        if on == "sites":
            basis = t.get("basis", list(range(lat.nb)))
            if not isinstance(basis, list) or any(not isinstance(b, int) or not 0 <= b < lat.nb for b in basis):
                raise ModelError(f"{where}: 'basis' lists basis indices")
            group = [s for s in site_inst if s[0] % lat.nb in set(basis)]
        else:
            if "basis" in t:
                raise ModelError(f"{where}: 'basis' selects sites of 'on': 'sites' terms")
            if on not in inst:
                raise ModelError(f"{where}: unknown group {on!r}; have {sorted(inst)} and 'sites'")
            group = inst[on]
        for sites in group:
            terms += term_products(t, sites, frame_of, where, explicit=False)

    any_frame = any(f is not None for f in lat.frames)
    frames = [frame_of(s).tolist() for s in range(N)] if any_frame else None
    positions = [lat.r(b, n).tolist() for n in cl.cells for b in range(lat.nb)]
    trans = {}
    for k in range(lat.dim):
        if cl.bc[k] != "periodic":
            continue
        e = tuple(1 if j == k else 0 for j in range(lat.dim))
        perm = []
        for n in cl.cells:
            m = cl.wrap(tuple(x + y for x, y in zip(n, e)))
            perm += [cl.index[m] * lat.nb + b for b in range(lat.nb)]
        trans[f"T{k + 1}"] = perm
    geometry = {"form": "lattice", "dim": lat.dim, "vectors": lat.A.tolist(), "n_basis": lat.nb,
                "cluster": {"L": cl.L, "bc": cl.bc, "order": cl.order,
                            "supercell": None if cl.M is None else cl.M.tolist(), "ncells": cl.ncells},
                "positions": positions, "translations": trans,
                "groups": {name: len(v) for name, v in inst.items()},
                "shells": {name: {"shell": s, "radius": r} for name, (s, r) in shells.items()},
                "aliases": [[a, s] for a, s in aliases], "unused_group_problems": unused_problems}
    if cl.infinite:
        geometry["sites_per_column"] = N // cl.L[0]
    c0 = parse_c(doc.get("constant", 0.0), "constant") * cl.ncells
    m = Model(N=N, twoS=[lat.twoS[s % lat.nb] for s in range(N)], terms=terms, constant=c0,
              bc="infinite" if cl.infinite else "finite", name=str(doc.get("name", "")),
              energy_unit=str(doc.get("energy_unit", "")), frames=frames, geometry=geometry,
              meta=dict(doc.get("meta", {})))
    m.validate()
    return m


def with_cluster(doc: dict, cluster: dict) -> dict:
    """A copy of a lattice-form document with another cluster."""
    if "lattice" not in doc:
        raise ModelError("with_cluster: not a lattice-form document")
    out = dict(doc)
    out["cluster"] = cluster
    return out
