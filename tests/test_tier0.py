"""Tier 0 of spin_model (docs/spec.md): expansion counts, the hash and its invariances, refusals, Hermiticity, symmetry
hints, the reference ED against exact results and an independent dense build, the classical limit and the sign
certificate. Pure numpy/scipy; about a minute on one core."""
import json
import math
import random

import numpy as np
import pytest

import spin_model as sm
from spin_model import ModelError, checks, ed, examples
from spin_model.qed_export import qed_terms

pytestmark = pytest.mark.tier0
S3 = math.sqrt(3.0)


def chain(L, bc="periodic", S=0.5, terms=None, **kw):
    doc = {"format": "spin_model/1", "name": "chain", "lattice": {"vectors": [[1.0]], "basis": [{"pos": [0.0], "S": S}]},
           "cluster": {"L": [L], "bc": bc, **kw}, "bonds": {"nn": {"shell": 1}, "nnn": {"shell": 2}},
           "terms": terms if terms is not None else [{"on": "nn", "exchange": 1.0}]}
    return doc


# ---- expansion counts ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name,N,groups", [
    ("xxz_chain", 16, {"nn": 16}),
    ("square_j1j2", 16, {"J1": 32, "J2": 32}),
    ("triangular_xxz", 16, {"nn": 48}),
    ("honeycomb_khg", 16, {"x": 8, "y": 8, "z": 8}),
    ("kagome_heisenberg", 12, {"nn": 24}),
    ("pyrochlore_xxz_local", 16, {"nn": 48}),
    ("square_ring_exchange", 16, {"nn": 32, "sq": 16}),
    ("triangular_chirality", 12, {"nn": 36, "up": 12, "down": 12}),
    ("spin32_chain", 8, {"nn": 7}),
    ("mixed_spin_chain", 12, {"nn": 12}),
])
def test_example_expansion_counts(name, N, groups):
    m = examples.load(name)
    assert m.N == N
    assert m.geometry["groups"] == groups
    assert not m.geometry["aliases"]


def test_shell_radii_and_counts():
    sq = sm.load({**examples.document("square_j1j2"), "bonds": {f"s{k}": {"shell": k} for k in (1, 2, 3)},
                  "terms": []})
    assert [round(sq.geometry["shells"][f"s{k}"]["radius"], 12) for k in (1, 2, 3)] == [1.0, round(math.sqrt(2), 12), 2.0]
    tri = examples.load("triangular_xxz", cluster={"L": [6, 6], "bc": "periodic"})
    assert tri.geometry["groups"]["nn"] == 3 * 36
    kag = sm.load({**examples.document("kagome_heisenberg"), "bonds": {f"s{k}": {"shell": k} for k in (1, 2, 3)},
                   "terms": [], "cluster": {"L": [4, 4], "bc": "periodic"}})
    assert [round(kag.geometry["shells"][f"s{k}"]["radius"], 9) for k in (1, 2, 3)] == [1.0, round(S3, 9), 2.0]
    assert kag.geometry["groups"] == {"s1": 96, "s2": 96, "s3": 144}         # 4, 4 and 6 neighbours per site
    py = examples.load("pyrochlore_xxz_local")
    assert abs(py.geometry["shells"]["nn"]["radius"] - math.sqrt(2) / 4) < 1e-12
    # every pyrochlore site has 6 neighbours
    deg = np.zeros(16, int)
    nb = {frozenset(s for _, s in ops) for c, ops in py.terms}
    for p in nb:
        for s in p:
            deg[s] += 1
    assert list(deg) == [6] * 16


def test_open_and_infinite_clusters():
    assert sm.load(chain(8, "open")).geometry["groups"] == {"nn": 7, "nnn": 6}
    inf = sm.load(chain(2, "infinite", terms=[{"on": "nn", "exchange": 1.0}, {"on": "nnn", "exchange": 0.5}]))
    assert inf.bc == "infinite" and inf.N == 2
    assert sorted({tuple(s for _, s in ops) for _, ops in inf.canonical()[0]}) == [(0, 1), (0, 2), (1, 2), (1, 3)]
    # a 2D cylinder infinite along a1: one column of Ly sites per cell, terms reaching the next column
    doc = examples.document("triangular_xxz")
    cyl = sm.load(doc, cluster={"L": [1, 4], "bc": ["infinite", "periodic"]})
    assert cyl.N == 4 and cyl.geometry["groups"]["nn"] == 12
    assert all(min(s for _, s in ops) < 4 for _, ops in cyl.canonical()[0])
    ring8 = sm.tile(cyl, 4)
    full = sm.load(doc, cluster={"L": [4, 4], "bc": "periodic"})
    assert ring8.hash == full.hash          # tiling the infinite cylinder = the torus with the same columns


def test_supercell_cubic_pyrochlore_translations():
    m = examples.load("pyrochlore_xxz_local")
    assert m.geometry["cluster"]["ncells"] == 4 and set(m.geometry["translations"]) == {"T1", "T2", "T3"}
    r = checks.report(m)
    assert r["hints"]["translations"] == {"T1": True, "T2": True, "T3": True}
    assert r["hints"]["U1:Sz"] and not r["hints"]["SU2"]


# ---- hash ----------------------------------------------------------------------------------------------------------
def test_hash_unchanged_when_terms_reordered():
    m = examples.load("honeycomb_khg")
    rng = random.Random(3)
    terms = list(m.terms)
    rng.shuffle(terms)
    terms = [(c, tuple(reversed(ops)) if len({s for _, s in ops}) == len(ops) else ops) for c, ops in terms]
    shuffled = sm.Model(N=m.N, twoS=m.twoS, terms=terms, constant=m.constant)
    assert shuffled.hash == m.hash
    # a term split into two halves is merged back exactly
    split = [(c / 2, ops) for c, ops in m.terms] * 2
    assert sm.Model(N=m.N, twoS=m.twoS, terms=split).hash == m.hash
    # the lattice form: reorder terms, bond types and the pair list
    doc = examples.document("triangular_chirality")
    doc2 = json.loads(json.dumps(doc))
    doc2["terms"] = doc2["terms"][::-1]
    doc2["bonds"] = dict(reversed(list(doc2["bonds"].items())))
    assert sm.load(doc2).hash == sm.load(doc).hash
    # name, unit, meta and geometry are not hashed; a coefficient is
    doc3 = json.loads(json.dumps(doc))
    doc3["name"], doc3["energy_unit"], doc3["meta"] = "other", "meV", {"x": 1}
    assert sm.load(doc3).hash == sm.load(doc).hash
    doc3["terms"][0]["exchange"] = 1.0 + 1e-12
    assert sm.load(doc3).hash != sm.load(doc).hash


def test_explicit_roundtrip_and_sx_sy_expansion():
    for name in examples.names():
        m = examples.load(name)
        back = sm.load(m.to_dict())
        assert back.hash == m.hash, name
        assert sm.load(m.to_json()).hash == m.hash
    a = sm.load({"format": "spin_model/1", "N": 2, "S": 0.5,
                 "terms": [{"c": 1.0, "ops": [["Sx", 0], ["Sx", 1]]}, {"c": 1.0, "ops": [["Sy", 0], ["Sy", 1]]}]})
    b = sm.load({"format": "spin_model/1", "N": 2, "S": 0.5,
                 "terms": [{"c": 0.5, "ops": [["Sp", 0], ["Sm", 1]]}, {"c": 0.5, "ops": [["Sm", 0], ["Sp", 1]]}]})
    assert a.hash == b.hash
    c = sm.load({"format": "spin_model/1", "N": 2, "S": 0.5, "terms": [{"exchange": [1, 1, 0], "sites": [0, 1]}]})
    assert c.hash == a.hash
    # S+ S+ on one spin-1/2 vanishes and is dropped; at S = 1 it stays
    z = sm.load({"format": "spin_model/1", "N": 1, "S": 0.5, "terms": [{"c": 1, "ops": [["Sp", 0], ["Sp", 0]]}]})
    assert z.canonical()[0] == []
    o = sm.load({"format": "spin_model/1", "N": 1, "S": 1, "terms": [{"c": 1, "ops": [["Sp", 0], ["Sp", 0]]}]})
    assert len(o.canonical()[0]) == 1


def test_qed_terms_spin_half_only():
    t, const = qed_terms(examples.load("square_ring_exchange"))
    assert {len(o) for _, o, _ in t} == {2, 4} and set("".join(o for _, o, _ in t)) == set("+-z") and const == 0
    assert all(len(set(s)) == len(s) for _, _, s in t)
    with pytest.raises(ModelError, match="spin 1/2"):
        qed_terms(examples.load("spin1_chain_d"))


# ---- refusals ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("doc,msg", [
    ({"format": "spin_model/1", "N": 2, "S": 0.7, "terms": []}, "half-integer"),
    ({"format": "spin_model/1", "N": 2, "S": 0.5, "terms": [{"c": 1, "ops": [["Sz", 2]]}]}, "out of range"),
    ({"format": "spin_model/1", "N": 2, "S": 0.5, "terms": [{"c": 1, "ops": [["Sq", 0]]}]}, "unknown operator"),
    ({"format": "spin_model/1", "N": 2, "S": 0.5, "terms": [{"c": 1, "opz": [["Sz", 0]]}]}, "unknown keys"),
    ({"format": "spin_model/1", "N": 2, "S": 0.5, "terms": [{"exchange": 1.0, "sites": [1, 1]}]}, "distinct"),
    ({"format": "spin_model/1", "N": 2, "S": [0.5], "terms": []}, "entries"),
    ({"format": "spin_model/2", "N": 2, "terms": []}, "not a spin_model/1"),
    ({"format": "spin_model/1", "N": 2, "S": 0.5, "Nx": 3, "terms": []}, "unknown top-level"),
    ({"format": "spin_model/1", "N": 2, "bc": "infinite", "terms": [{"c": 1, "ops": [["Sz", 2], ["Sz", 3]]}]},
     "smallest site"),
    ({"format": "spin_model/1", "N": 1, "frames": [[[1, 0, 0], [0, 1, 0], [0, 0, -1]]], "terms": []}, "right-handed"),
])
def test_refusals(doc, msg):
    with pytest.raises(ModelError, match=msg):
        sm.load(doc)


def test_lattice_refusals():
    with pytest.raises(ModelError, match="joined more than once"):
        sm.load(chain(2))                                   # a 2-site ring joins 0-1 twice
    assert sm.load(chain(2, allow_alias=True)).geometry["groups"]["nn"] == 2
    with pytest.raises(ModelError, match="visits a site twice"):
        sm.load(chain(1))                                   # a 1-site ring bonds a site to itself
    with pytest.raises(ModelError, match="joined more than once"):
        sm.load(chain(4, terms=[{"on": "nn", "exchange": 1.0}, {"on": "nnn", "exchange": 0.5}]))  # 0-2 twice at L=4
    with pytest.raises(ModelError, match="unknown group"):
        sm.load(chain(6, terms=[{"on": "bonds", "exchange": 1.0}]))
    with pytest.raises(ModelError, match="only direction 0"):
        sm.load({**examples.document("square_j1j2"), "cluster": {"L": [4, 4], "bc": ["periodic", "infinite"]}})
    with pytest.raises(ModelError, match="perpendicular"):
        sm.load({**examples.document("xxz_chain"), "lattice": {"vectors": [[1.0]], "basis": [
            {"pos": [0.0], "frame": {"z": [0, 0, 1], "x": [0, 1, 1]}}]}})


# ---- Hermiticity and hints -----------------------------------------------------------------------------------------
def test_hermiticity():
    def m(terms, N=2, S=0.5):
        return sm.load({"format": "spin_model/1", "N": N, "S": S, "terms": terms})
    with pytest.raises(ModelError, match="not Hermitian"):
        sm.check(m([{"c": 1, "ops": [["Sp", 0], ["Sm", 1]]}]))
    with pytest.raises(ModelError, match="not Hermitian"):
        sm.check(m([{"c": [0, 1], "ops": [["Sz", 0], ["Sz", 1]]}]))
    sm.check(m([{"c": [0.3, 0.4], "ops": [["Sp", 0], ["Sm", 1]], "hc": True}]))
    # Hermitian although written with different products on one site: Sz Sp + Sm Sz = (Sp Sz + Sz Sm) + (Sp - Sm)?
    # use Sz Sp + Sp^dagger Sz^dagger = Sz Sp + Sm Sz, then rewrite Sm Sz = Sz Sm + Sm (from [Sz, Sm] = -Sm)
    sm.check(m([{"c": 1, "ops": [["Sz", 0], ["Sp", 0]]}, {"c": 1, "ops": [["Sz", 0], ["Sm", 0]]},
                {"c": 1, "ops": [["Sm", 0]]}], N=1, S=1))
    with pytest.raises(ModelError, match="not Hermitian"):
        sm.check(m([{"c": 1, "ops": [["Sz", 0], ["Sp", 0]]}, {"c": 1, "ops": [["Sz", 0], ["Sm", 0]]}], N=1, S=1))
    for name in examples.names():
        sm.check(examples.load(name))


@pytest.mark.parametrize("name,u1,su2,real", [
    ("xxz_chain", True, False, True), ("xxz_chain_field", True, False, True), ("tfim_chain", False, False, True),
    ("square_j1j2", True, True, True), ("honeycomb_khg", False, False, False), ("kagome_heisenberg", True, True, True),
    ("square_ring_exchange", True, False, True), ("triangular_chirality", True, True, False),
    ("spin1_chain_d", True, False, True), ("mixed_spin_chain", True, True, True),
])
def test_symmetry_hints(name, u1, su2, real):
    h = checks.report(examples.load(name))["hints"]
    assert (h["U1:Sz"], h["SU2"], h["real"]) == (u1, su2, real)
    assert h["translations"] and all(h["translations"].values())


def test_su2_multispin_terms():
    # (S_i . S_j)^2 for spin 1 (AKLT) is SU(2) invariant; an XXZ-like squared term is not
    ss = [(1.0, "Sz", "Sz"), (0.5, "Sp", "Sm"), (0.5, "Sm", "Sp")]
    terms = [{"c": a * b, "ops": [[oa, 0], [ob, 1], [oc, 0], [od, 1]]} for a, oa, ob in ss for b, oc, od in ss]
    assert checks.report(sm.load({"format": "spin_model/1", "N": 2, "S": 1, "terms": terms}))["hints"]["SU2"]
    terms[0]["c"] = 2.0
    assert not checks.report(sm.load({"format": "spin_model/1", "N": 2, "S": 1, "terms": terms}))["hints"]["SU2"]


# ---- reference ED --------------------------------------------------------------------------------------------------
def test_ed_exact_values():
    assert abs(ed.ground_energy(sm.load(chain(4)))["E0"] + 2.0) < 1e-12              # 4-site Heisenberg ring: -2 J
    for S, t in ((0.5, 1), (1, 2), (1.5, 3)):                                          # two spins: -S(S+1)
        two = sm.load({"format": "spin_model/1", "N": 2, "S": S, "terms": [{"exchange": 1.0, "sites": [0, 1]}]})
        assert abs(ed.ground_energy(two)["E0"] + S * (S + 1)) < 1e-12
    mix = sm.load({"format": "spin_model/1", "N": 2, "S": [0.5, 1], "terms": [{"exchange": 1.0, "sites": [0, 1]}]})
    assert abs(ed.ground_energy(mix)["E0"] + 1.0) < 1e-12                            # S_tot = 1/2: -1
    for S in (0.5, 1, 1.5, 2):                                                         # free spin in a field: -h S
        f = sm.load({"format": "spin_model/1", "N": 1, "S": S, "terms": [{"field": [0.3, 0.0, 0.4], "sites": [0]}]})
        assert abs(ed.ground_energy(f)["E0"] + 0.5 * S) < 1e-12
    # spin-1 AKLT chain, open, L = 6: E0 = -(2/3)(L - 1)
    L = 6
    ss = [(1.0, "Sz", "Sz"), (0.5, "Sp", "Sm"), (0.5, "Sm", "Sp")]
    terms = []
    for i in range(L - 1):
        terms += [{"c": a, "ops": [[oa, i], [ob, i + 1]]} for a, oa, ob in ss]
        terms += [{"c": a * b / 3, "ops": [[oa, i], [ob, i + 1], [oc, i], [od, i + 1]]}
                  for a, oa, ob in ss for b, oc, od in ss]
    aklt = sm.load({"format": "spin_model/1", "N": L, "S": 1, "terms": terms})
    assert abs(ed.ground_energy(aklt)["E0"] + 2 / 3 * (L - 1)) < 1e-10
    # constant and sector structure
    c = sm.load({**chain(6), "constant": 0.25})
    assert abs(ed.ground_energy(c)["E0"] - ed.ground_energy(sm.load(chain(6)))["E0"] - 6 * 0.25) < 1e-12
    assert ed.sector_dim(sm.load(chain(8, S=1.5)), 0) == len(ed.basis(sm.load(chain(8, S=1.5)), 0))


@pytest.mark.parametrize("seed", range(4))
def test_sparse_ed_equals_independent_dense_build(seed):
    """Random complex Hermitian models on mixed spins (Sx, Sy, products on one site): the sparse ED of the canonical
    form equals a dense Kronecker build of the terms as written."""
    rng = np.random.default_rng(seed)
    N = 4
    S = [0.5, 1, 1.5, 0.5][: N] if seed % 2 else [1, 0.5, 1, 0.5]
    ops = ["Sx", "Sy", "Sz", "Sp", "Sm"]
    terms = []
    for _ in range(12):
        k = int(rng.integers(1, 4))
        sites = [int(s) for s in rng.integers(0, N, size=k)]
        f = [[ops[int(rng.integers(0, 5))], s] for s in sites]
        terms.append({"c": [float(rng.normal()), float(rng.normal())], "ops": f, "hc": True})
    A = rng.normal(size=(3, 3))
    terms.append({"single_ion": ((A + A.T) / 2).tolist(), "sites": [0], "frame": "local"})
    m = sm.load({"format": "spin_model/1", "N": N, "S": S, "terms": terms, "constant": 0.7})
    sm.check(m)
    Hs, _ = ed.hamiltonian(m)
    Hd = ed.dense_hamiltonian(m)
    assert np.max(np.abs(Hs.toarray() - Hd)) < 1e-12
    w = np.linalg.eigvalsh(Hd)
    assert abs(ed.ground_energy(m)["E0"] - w[0]) < 1e-10


def test_ed_sector_refusal():
    with pytest.raises(ed.SectorError, match="leaves"):
        ed.hamiltonian(examples.load("tfim_chain", cluster={"L": [6], "bc": "periodic"}), twoSz=0)
    with pytest.raises(ModelError, match="tile"):
        ed.basis(sm.load(chain(2, "infinite")))


# ---- classical limit -----------------------------------------------------------------------------------------------
def test_classical_energies():
    L = 8
    m = sm.load(chain(L, S=1))
    up = np.tile([0, 0, 1.0], (L, 1))
    neel = np.array([[0, 0, (-1) ** i] for i in range(L)], float)
    assert abs(sm.classical_energy(m, up) - L * 1.0) < 1e-12
    assert abs(sm.classical_energy(m, neel) + L * 1.0) < 1e-12
    assert abs(sm.classical_energy(m, up, length="quantum") - L * 2.0) < 1e-12
    # 120-degree state on a triangle, chirality of three orthogonal spins, single-ion and field
    tri = sm.load({"format": "spin_model/1", "N": 3, "S": 0.5,
                   "terms": [{"exchange": 1.0, "sites": [0, 1]}, {"exchange": 1.0, "sites": [1, 2]},
                             {"exchange": 1.0, "sites": [0, 2]}, {"chirality": 2.0, "sites": [0, 1, 2]}]})
    ang = [0, 2 * np.pi / 3, 4 * np.pi / 3]
    spins = [[np.cos(a), np.sin(a), 0] for a in ang]
    assert abs(sm.classical_energy(tri, spins) - 3 * 0.25 * (-0.5)) < 1e-12
    assert abs(sm.classical_energy(tri, np.eye(3)) - 2.0 * 0.125) < 1e-12
    one = sm.load({"format": "spin_model/1", "N": 1, "S": 1.5,
                   "terms": [{"single_ion": 0.7, "sites": [0]}, {"field": [0.2, 0, -0.1], "sites": [0]}]})
    th = 0.3
    n = [np.sin(th), 0, np.cos(th)]
    assert abs(sm.classical_energy(one, [n]) - (0.7 * 2.25 * np.cos(th) ** 2 + 1.5 * (0.2 * np.sin(th) - 0.1 * np.cos(th)))) < 1e-12
    # local frames: the all-in configuration of the pyrochlore example, given in global coordinates
    py = examples.load("pyrochlore_xxz_local")
    allin = np.array([py.frame(s)[2] for s in range(py.N)])
    assert abs(sm.classical_energy(py, allin) - 48 * 0.25) < 1e-12
    assert abs(sm.classical_energy(py, np.tile([0, 0, 1.0], (16, 1)), frame="local") - 48 * 0.25) < 1e-12


# ---- sign certificate ----------------------------------------------------------------------------------------------
def test_sign_certificate():
    c = sm.sign_certificate(sm.load(chain(8)))
    assert c["sign_free"] and sorted(c["gauge"]) in ([1, 3, 5, 7], [0, 2, 4, 6])      # the Marshall rotation
    assert not sm.sign_certificate(sm.load(chain(5)))["sign_free"]                   # odd ring: frustrated
    tri = sm.sign_certificate(examples.load("triangular_xxz"))
    assert not tri["sign_free"] and "frustrated" in tri["carriers"][0]["why"]
    ferro = sm.load(chain(5, terms=[{"on": "nn", "exchange": -1.0}]))
    assert sm.sign_certificate(ferro) == {**sm.sign_certificate(ferro), "sign_free": True, "gauge": []}
    assert sm.sign_certificate(examples.load("tfim_chain"))["gauge"] == []
    flipped = examples.document("tfim_chain")
    flipped["terms"][1]["field"] = [0.5, 0.0, 0.0]
    assert len(sm.sign_certificate(sm.load(flipped))["gauge"]) == 16                   # rotate every spin
    assert sm.sign_certificate(examples.load("pyrochlore_xxz_local"))["gauge"] == []
    ring = sm.sign_certificate(examples.load("square_ring_exchange"))
    assert ring["sign_free"] and len(ring["gauge"]) == 8
    kit = sm.sign_certificate(examples.load("honeycomb_khg"))
    assert not kit["sign_free"]
    chi = sm.sign_certificate(examples.load("triangular_chirality"))
    assert not chi["sign_free"] and any("complex" in c.get("why", "") for c in chi["carriers"])
    assert sm.sign_certificate(examples.load("spin1_chain_d"))["sign_free"]


def test_examples_library():
    names = examples.names()
    assert len(names) >= 10
    for n in names:
        m = examples.load(n)
        assert m.N <= 16 and m.name == n and examples.document(n)["description"]
    assert {examples.load(n).uniform_S for n in names} >= {0.5, 1.0, 1.5, None}
