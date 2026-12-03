# The `spin_model/1` model file

Version 1 of one model file for every spin code: exact diagonalization, DMRG, quantum and classical Monte Carlo,
NLCE and PEPS. A user writes a spin model once. Each code reads the file, translates it into its own input, and
refuses, with the reason, anything it cannot treat. `spin_model` (this package) is the reference reader. It
expands the file, computes the model hash, runs the checks, and gives the reference exact diagonalization, the
classical energy and the QMC sign certificate. The JSON schema is `spin_model/schema.json`.

## 1. What a model is

- **Sites.** N sites; site s carries a spin of length S_s = 1/2, 1, 3/2, ... (up to 20). Sites may differ in S.
- **Hamiltonian.** A sum of terms H = constant + sum_t c_t O_t. Each O_t is a product of single-site spin operators
  on any set of sites. Each coefficient c_t is a real or complex number.
- **Infinite models.** With `"bc": "infinite"`, the N sites are the unit cell of an infinite chain of cells (the
  unit cell of an infinite MPS). H is the sum of every term translated by every multiple of N. A term's smallest
  site lies in [0, N); its other sites may lie beyond: site s + qN is site s of the q-th next cell.

## 2. Fixed conventions

- **Spin operators, never Pauli matrices.** `Sx`, `Sy`, `Sz` (S^x, S^y, S^z), `Sp` = S^+ = S^x + i S^y,
  `Sm` = S^- = S^x - i S^y, `Id` (the identity), with hbar = 1. For S = 1/2, S^z has eigenvalues +-1/2.
- **Basis.** On site s the states are |S_s, m>, m = S_s, S_s - 1, ..., -S_s. Basis digit k corresponds to
  m = S_s - k, so k = 0 is m = +S_s. S^+|m> = sqrt(S(S+1) - m(m+1)) |m+1>.
- **Products.** A product is written left to right, and the rightmost factor acts first. Factors on different
  sites commute. Factors on one site keep their written order, so `[["Sz",0],["Sp",0]]` means S^z_0 S^+_0.
- **Coefficients** are numbers or `[re, im]`. H must be Hermitian; the reader checks it (§5.2).
- **The constant energy shift** is written explicitly in `"constant"`. Nothing is added silently.
- **Energy unit.** The coupling in units of which every coefficient is written (for example `"J"` or `"meV"`). It
  is recorded in `"energy_unit"`, and codes report energies in that unit.
- **Frames.** A site may carry a local frame: a rotation whose rows are its local x, y, z axes in global
  coordinates. Every operator of a site acts in that site's frame; the S^z basis is the local-z basis. Without
  frames, local = global.

## 3. The document

Every document is a JSON object with `"format": "spin_model/1"`. It may also have `"name"`, `"energy_unit"`,
`"description"` and `"meta"` (free-form, never read by a code). It then takes one of two forms. Unknown keys are
errors, so a misspelt key is never ignored.

### 3.1 Explicit form

```json
{"format": "spin_model/1", "name": "two_spins", "energy_unit": "J",
 "N": 2, "S": 0.5,
 "terms": [{"c": 1.0, "ops": [["Sz", 0], ["Sz", 1]]},
           {"c": [0.5, 0.0], "ops": [["Sp", 0], ["Sm", 1]], "hc": true},
           {"exchange": [[0, 0.1, 0], [-0.1, 0, 0], [0, 0, 0]], "sites": [0, 1]},
           {"field": [0, 0, -0.2], "sites": [0]}],
 "constant": 0.0}
```

| key | meaning |
|---|---|
| `N` | number of sites (the unit cell for `bc` infinite) |
| `S` | one value for every site, or a list of N values: numbers (0.5, 1, 1.5) or strings ("3/2") |
| `bc` | `"finite"` (default) or `"infinite"` (§1) |
| `frames` | optional, one frame per site: a 3 x 3 matrix (rows: local x, y, z) or `{"z": [...], "x": [...]}` (normalised; x must be perpendicular to z; y = z x x) |
| `terms` | list of terms (§3.3); in `ops` the second entry of each factor is a site index; shortcuts take `"sites"` |
| `constant` | the energy shift (per unit cell when infinite), default 0 |
| `geometry` | optional, carried along unread: positions, translations (site permutations), the lattice it came from |

This form is `dmrg_suite.model/1` generalised to any S: its `N` and `terms` read unchanged.

### 3.2 Lattice form

```json
{"format": "spin_model/1", "name": "square_j1j2", "energy_unit": "J1",
 "lattice": {"vectors": [[1, 0], [0, 1]], "basis": [{"pos": [0, 0], "S": 0.5}]},
 "cluster": {"L": [4, 4], "bc": "periodic"},
 "bonds": {"J1": {"shell": 1}, "J2": {"shell": 2}},
 "plaquettes": {"sq": [[0, [0, 0]], [0, [1, 0]], [0, [1, 1]], [0, [0, 1]]]},
 "terms": [{"on": "J1", "exchange": 1.0}, {"on": "J2", "exchange": 0.5},
           {"on": "sq", "ops": [["Sp", 0], ["Sm", 1], ["Sp", 2], ["Sm", 3]], "c": -0.1, "hc": true},
           {"on": "sites", "field": [0, 0, -0.1]}],
 "constant": 0.0}
```

**3.2.1 Lattice.** `vectors`: d primitive vectors of dimension d (d = 1, 2, 3). `basis`: the sites of the unit cell, each
`{"pos": [...], "S": ..., "frame": ..., "label": ...}`. Only `pos` is required; S defaults to 1/2.

**3.2.2 Cluster.** One of two kinds.
- `{"L": [L_0, ..., L_{d-1}], "bc": ...}`: L_k cells along vector k. `bc` is one value or one per direction:
  `"open"`, `"periodic"`, or `"infinite"`. Only direction 0 may be infinite; then L_0 is the number of cells
  (columns) in the MPS unit cell. Optional `"order"` lists the directions from outermost to innermost in the site
  order (default 0, 1, 2; an infinite direction 0 stays outermost).
- `{"supercell": [[...], ...]}`: an integer d x d matrix whose rows are the supercell vectors in units of the
  primitive vectors, periodic in every direction (for example the conventional cubic cell of an FCC lattice).

`"allow_alias": true` keeps every image when a small periodic cluster joins two sites more than once (§3.2.5).

**3.2.3 Bonds and plaquettes.**
- `bonds`: named bond types. Each is either `{"shell": k}`, the k-th shell of distinct distances in the infinite
  lattice, or `{"pairs": [[b_from, b_to, [d_0, ...]], ...]}`, from basis site b_from in a cell to basis site b_to in
  the cell displaced by d. Shell bonds list each unordered pair once, oriented from the lower basis index, or for
  equal indices along the lexicographically positive displacement. Write orientation-dependent couplings
  (Dzyaloshinskii-Moriya, Kitaev) with `pairs`.
- `plaquettes`: named plaquette types. Each is a list of members `[b, [cell offset]]`, one plaquette per cell, kept
  only when every member lies inside the cluster.

**3.2.4 Expansion and site order.**
- **Cells.** With `L`, the cells come in lexicographic order of their integer coordinates, with direction
  `order[0]` outermost. With a supercell, the cells are the integer points whose fractional supercell coordinates
  lie in [0, 1), sorted lexicographically.
- **Sites.** site = cell_index x n_basis + b, with the basis index b innermost.
- **Terms.** A bond or plaquette term is applied to every instance anchored in a cluster cell. Periodic directions
  wrap. An instance that leaves an open edge is dropped. Along an infinite direction, each instance is shifted by a
  multiple of L_0 so that its smallest column lies in the unit cell.
- **Constant.** `"constant"` in the lattice form is per cell. It is multiplied by the number of cells, or by the
  number of cells per unit cell when the cluster is infinite.
- **Translations.** The translation along each periodic direction k is stored as a site permutation in
  `geometry.translations["T<k+1>"]`. Real-space positions are stored in `geometry.positions`.

**3.2.5 Refusals.** The expansion stops with the reason when:
- a bond or plaquette maps onto a single site;
- one group of sites is joined more than once by one bond type, by one plaquette type or by two neighbour shells
  (an alias: a periodic direction too short for the range), unless `allow_alias` is set;
- a key, index, S or frame is invalid.

### 3.3 Terms

Each term is exactly one of the following. In the lattice form it also names its group in `"on"`: a bond type,
a plaquette type, or `"sites"` (every site, or the basis sites listed in `"basis"`). Member indices count from 0
within the group (a bond: 0 = from, 1 = to).

| kind | written | expands to |
|---|---|---|
| product | `{"c": c, "ops": [[op, i], ...], "hc": false}` | c O_1 O_2 ...; with `"hc": true` the Hermitian conjugate is added |
| exchange | `{"exchange": J}` on 2 members | sum_ab J^ab S^a_i S^b_j, a, b in x, y, z. J is a number (J times the identity: J S_i.S_j), 3 numbers (the diagonal) or a 3 x 3 matrix |
| field | `{"field": [h_x, h_y, h_z]}` on 1 member | h . S_i = sum_a h_a S^a_i, exactly as written: a Zeeman field B is written as field = -g mu_B B |
| single-ion | `{"single_ion": D}` on 1 member | sum_ab D^ab S^a_i S^b_i; a number D means D (S^z_i)^2 |
| chirality | `{"chirality": chi}` on 3 members | chi S_i . (S_j x S_k) |

Shortcuts act in the sites' own frames. With `"frame": "global"`, they are written in global coordinates and
rotated into the local frames: J -> R_i J R_j^T, h -> R_i h, D -> R_i D R_i^T, and chirality likewise.
The operators of a product term always act in the local frames.

## 4. Canonical form and model hash

The canonical explicit form is reached in six steps:
1. S^x and S^y are written as S^x = (S^+ + S^-)/2 and S^y = (S^+ - S^-)/(2i).
2. Identity factors are dropped. A term that is only a number joins the constant.
3. The factors are sorted by site; factors on one site keep their order.
4. A product that vanishes on one site is dropped (for example S^+ S^+ at S = 1/2).
5. Equal products are merged by an exactly rounded sum (`math.fsum`), so the result does not depend on the order
   of the terms.
6. Coefficients with |c| <= 1e-14 are dropped, and the terms are sorted by (sites, operators).

The **model hash** is the SHA-256 of the compact JSON (keys sorted, no spaces) of
`{"format", "N", "twoS" (2S per site), "bc", "constant": [re, im], "terms": [[re, im, [[op, site], ...]], ...]}`.

The hash leaves out the name, the energy unit, the frames, the geometry and the meta. It identifies the
Hamiltonian matrix as written in the sites' frames.

Rewriting a product on one site by an operator identity (for example (S^z)^2 = 1/4 at S = 1/2) changes the hash.
It does not change the checks of §5, which use a unique operator-basis expansion. Every code records the model hash
with every result.

## 5. Checks of the reference reader (`spin_model.check`)

1. **Indices and S.** Sites are in range, every S is a half-integer, operators are known, frames are rotations.
   In an infinite model, a term's smallest site lies in the unit cell.
2. **Hermiticity.** H is expanded uniquely in the operator basis {Id, |k><k| - |0><0|, |r><c|} of each site
   (`checks.py`). H is Hermitian when every product's coefficient is the conjugate of its adjoint's, within 1e-10
   of the largest coefficient. A non-Hermitian H is refused, and the reason lists the products at fault.
3. **Hints.** Conserved quantities that a code may use:
   - `U1:Sz`: total S^z is conserved;
   - `SU2`: total S^z is conserved and [H, S^+_tot] = 0, which gives full spin rotation; any multi-spin
     invariant counts, such as ring exchange or chirality;
   - `real`: H is a real matrix in the S^z basis;
   - `translations`: the stored translations that leave H invariant.

   These are exact up to rounding. A code that uses a hint checks it again in its own terms.
4. **Reference ED** (`spin_model.ed`): a sparse matrix in a total-S^z sector or in the whole space. It handles any
   S on each site, up to 2 x 10^6 states by default. Up to 3000 states it uses dense diagonalization, above that
   Lanczos with tolerance 1e-13. `ed.ground_energy` returns the lowest level over all sectors.

## 6. QMC sign certificate (`spin_model.sign_certificate`)

The certificate works in the local-z basis of each site.
- **Sign-free condition.** QMC has no sign problem when every off-diagonal matrix element is real and <= 0.
- **Gauges tried.** A pi rotation about local z on any set G of sites multiplies the element of a transition that
  changes m_s by Delta m_s by (-1)^(sum over s in G of Delta m_s). This family contains the Marshall rotation of
  every other spin on a bipartite lattice; the file's own frames are the other standard choice.
- **Equations.** Each transition fixes the parity of the rotated sites it touches. Transitions with diagonal
  factors are evaluated over every state of those spectator sites.
- **Solving.** The equations are solved over GF(2). The result is either "sign-free under gauge G" (the rotated
  sites are listed) or the transitions that carry the sign:
  - complex elements;
  - elements of both signs;
  - a frustrated set of transitions, such as the triangles of a triangular antiferromagnet.

## 7. Classical limit (`spin_model.classical_energy`)

- **Spins.** Each spin becomes a vector of length l_s. The default is S_s; `length="quantum"` uses
  sqrt(S_s(S_s+1)). Codes state which length they use.
- **Operators.** Each operator becomes the matching component of the vector in the site's frame: S^a -> l n^a,
  S^+- -> l (n^x +- i n^y), Id -> 1. Products on one site multiply too, so D (S^z)^2 -> D l^2 (n^z)^2.
- **Input.** A configuration is given as N directions, in global coordinates by default.
- **Output.** The classical energy is real for a Hermitian H. It is the reference that classical Monte Carlo is
  checked against.

## 8. Exporters

`spin_model.qed_export` writes a finite spin-1/2 model for QED_Spin (T2). Every canonical product goes to QED_Spin's
`qed.Operator.product(N, "+-z...", sites, c)`, and the products are summed. The constant is returned separately.

## 9. Example library (`spin_model.examples`)

The library holds 13 models in the lattice form. Each has a default cluster of at most 16 sites.

| name | model |
|---|---|
| `xxz_chain` | spin-1/2 XXZ chain |
| `xxz_chain_field` | spin-1/2 Heisenberg chain with a field along z |
| `tfim_chain` | spin-1/2 Ising chain with a field across z |
| `square_j1j2` | spin-1/2 square J1-J2 model |
| `triangular_xxz` | spin-1/2 triangular XXZ model |
| `honeycomb_khg` | spin-1/2 honeycomb Kitaev-Heisenberg-Gamma model |
| `kagome_heisenberg` | spin-1/2 kagome Heisenberg model |
| `pyrochlore_xxz_local` | spin-1/2 pyrochlore XXZ model in local frames |
| `square_ring_exchange` | spin-1/2 square-lattice ring exchange |
| `triangular_chirality` | spin-1/2 triangular lattice with scalar chirality |
| `spin1_chain_d` | spin-1 chain with single-ion anisotropy D |
| `spin32_chain` | spin-3/2 XXZ chain with D |
| `mixed_spin_chain` | alternating spin-1/2 / spin-1 chain |

Each file's `description` gives its Hamiltonian with every symbol defined.

## 10. What a code must do (refusal, never silence)

A code that reads this file publishes three things:
- which term kinds it supports;
- which S values it supports;
- which clusters (finite, infinite, dimension) it supports.

It refuses anything else, and states the reason. It never drops a term silently. It records the model hash, and
the `spin_model` version or commit, with every result.
