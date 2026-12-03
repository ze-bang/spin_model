# spin_model

One model file for spin codes. A user describes a spin model once, as a `spin_model/1` JSON file. Every code
(exact diagonalization, DMRG, quantum and classical Monte Carlo, NLCE, PEPS) reads that file. Each code refuses,
with the reason, anything it cannot treat.

This package is the reference reader. It is pure Python with numpy; scipy is needed only for the reference ED.
It:
- expands the lattice form (a unit cell, bonds, plaquettes and a cluster) into the explicit form;
- computes the canonical form and the **model hash**;
- checks indices, S and Hermiticity, and finds the conserved quantities;
- provides a sparse **reference exact diagonalization** for any spin length S on each site;
- gives the **classical energy** of a spin configuration;
- gives the **QMC sign certificate**;
- exports spin-1/2 models to QED_Spin.

The specification is `docs/spec.md`. The JSON schema is `spin_model/schema.json`.

```python
import spin_model as sm
m = sm.examples.load("square_j1j2")          # or sm.load("my_model.json")
print(m.N, m.hash)
print(sm.check(m)["hints"])                  # {"U1:Sz": True, "SU2": True, "real": True, "translations": {...}}
print(sm.ed.ground_energy(m)["E0"])
print(sm.sign_certificate(m)["sign_free"])   # False: J2 frustrates the Marshall sign
```

## Example library

The 13 models in `spin_model/examples/` are the cross-code gate. They are spin-1/2 chains (XXZ, a field along z, a
field across z), the square J1-J2, triangular XXZ, honeycomb Kitaev-Heisenberg-Gamma and kagome Heisenberg models,
the pyrochlore XXZ model in local frames, square-lattice ring exchange, the triangular lattice with scalar
chirality, a spin-1 chain with single-ion anisotropy, a spin-3/2 chain and a mixed spin-1/2 / spin-1 chain. Each
has a default cluster of at most 16 sites.

## Tests

`python -m pytest tests` runs tier 0: expansion counts, hash invariance, refusals, Hermiticity, symmetry hints,
ED against exact results and against an independent dense build, the classical limit and the sign certificate.
`validation/t2_gate.py` compares the reference ED with QED_Spin on every spin-1/2 example.
