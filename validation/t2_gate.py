"""Cross-check of the reference ED against QED_Spin (T2) on every spin-1/2 example, and the spin-1 ring sequence.

    python validation/t2_gate.py ref --out DIR       # reference ED (numpy/scipy only)
    python validation/t2_gate.py t2 --out DIR        # QED_Spin ED of the exported models (needs `import qed`)
    python validation/t2_gate.py compare --ref DIR --t2 DIR --out FILE
    python validation/t2_gate.py rings --out DIR     # spin-1 Heisenberg rings L = 6 .. 14 by reference ED

Rows: the lowest energy of the whole space, and for models that conserve total S^z the lowest energy of every
S^z sector QED_Spin reports. Bar: |E_ref - E_T2| <= 1e-9 (energy units of the model).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import spin_model as sm
from spin_model import checks, ed, examples

BAR = 1e-9


def spin_half_examples():
    return [n for n in examples.names() if examples.load(n).uniform_S == 0.5]


def run_ref(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in spin_half_examples():
        m = examples.load(name)
        t0 = time.time()
        g = ed.ground_energy(m)
        r = {"model": name, "hash": m.hash, "N": m.N, "E0": g["E0"], "twoSz": g["twoSz"],
             "by_sector": g["by_sector"], "hints": {k: v for k, v in checks.report(m)["hints"].items()
                                                     if k != "translations"},
             "wall_s": time.time() - t0, "spin_model_commit": sm.commit(), "spin_model_version": sm.__version__}
        rows.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "by_sector"}), flush=True)
    (out / "ref.json").write_text(json.dumps(rows, indent=1))


def run_t2(out):
    import qed
    from spin_model.qed_export import to_qed_operator
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in spin_half_examples():
        m = examples.load(name)
        t0 = time.time()
        H, const = to_qed_operator(m)
        herm = bool(H.is_hermitian())
        E0 = float(qed.eigs(H, 1).levels[0].energy) + const.real
        by = None
        if checks.report(m)["hints"]["U1:Sz"]:
            by = {}
            for lev in qed.eigs(H, per_block=1).levels:
                tz = 2 * int(lev.n_up) - m.N
                e = float(lev.energy) + const.real
                by[tz] = min(by.get(tz, e), e)
        r = {"model": name, "hash": m.hash, "E0": E0, "by_sector": by, "qed_hermitian": herm,
             "wall_s": time.time() - t0, "qed_version": qed.__version__, "spin_model_commit": sm.commit()}
        rows.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "by_sector"}), flush=True)
    (out / "t2.json").write_text(json.dumps(rows, indent=1))


def compare(ref_dir, t2_dir, out):
    ref = {r["model"]: r for r in json.loads((Path(ref_dir) / "ref.json").read_text())}
    t2 = {r["model"]: r for r in json.loads((Path(t2_dir) / "t2.json").read_text())}
    rows, ok = [], True
    for name in spin_half_examples():
        a, b = ref.get(name), t2.get(name)
        if a is None or b is None or a["hash"] != b["hash"]:
            rows.append({"model": name, "pass": False, "note": "missing or hash mismatch"})
            ok = False
            continue
        dE = a["E0"] - b["E0"]
        row = {"model": name, "hash": a["hash"], "E0_ref": a["E0"], "E0_t2": b["E0"], "dE0": dE,
               "qed_hermitian": b["qed_hermitian"], "pass": abs(dE) <= BAR and b["qed_hermitian"]}
        if a["by_sector"] is not None and b["by_sector"] is not None:
            ds = {tz: a["by_sector"][str(tz)] - e for tz, e in b["by_sector"].items() if str(tz) in a["by_sector"]}
            row["n_sectors"] = len(ds)
            row["max_dE_sector"] = max(abs(v) for v in ds.values()) if ds else None
            row["pass"] = row["pass"] and bool(ds) and row["max_dE_sector"] <= BAR
        ok &= row["pass"]
        rows.append(row)
    Path(out).write_text(json.dumps({"pass": bool(ok), "bar": BAR, "rows": rows}, indent=1))
    print(json.dumps({"pass": bool(ok), "n": len(rows)}))
    return ok


def rings(out, Ls=(6, 8, 10, 12, 14)):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for L in Ls:
        doc = examples.document("spin1_chain_d")
        doc["terms"] = [t for t in doc["terms"] if "single_ion" not in t]          # D = 0: the Haldane chain
        m = sm.load(doc, cluster={"L": [L], "bc": "periodic"})
        t0 = time.time()
        E = float(ed.ground_state(m, 0)[0])
        r = {"L": L, "hash": m.hash, "E0": E, "e_per_site": E / L, "states": ed.sector_dim(m, 0),
             "wall_s": time.time() - t0, "spin_model_commit": sm.commit()}
        rows.append(r)
        print(json.dumps(r), flush=True)
    (out / "spin1_rings.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["ref", "t2", "compare", "rings"])
    p.add_argument("--out", required=True)
    p.add_argument("--ref")
    p.add_argument("--t2")
    a = p.parse_args()
    if a.what == "ref":
        run_ref(a.out)
    elif a.what == "t2":
        run_t2(a.out)
    elif a.what == "rings":
        rings(a.out)
    else:
        raise SystemExit(0 if compare(a.ref, a.t2, a.out) else 1)
