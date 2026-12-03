"""Exporter to QED_Spin (T2), spin 1/2 only (docs/spec.md §8): the canonical terms as products for QED_Spin's public
operator builder ``qed.Operator.product(num_sites, ops, sites, coeff)`` (ops over ``+ - z``, the last factor acting
first, sites may repeat: QED_Spin applies the spin-1/2 algebra exactly), summed with ``+``. The constant is returned
separately and added to QED_Spin's energies by the caller."""
from __future__ import annotations

from .core import Model, ModelError

LETTER = {"Sz": "z", "Sp": "+", "Sm": "-"}


def qed_terms(model: Model) -> tuple:
    """([(coeff, ops string, [sites])], constant) for a finite spin-1/2 model with fewer than 64 sites."""
    if model.infinite:
        raise ModelError("qed export: finite models only (tile an infinite model first)")
    if any(t != 1 for t in model.twoS):
        raise ModelError("qed export: QED_Spin stores one bit per site, so spin 1/2 on every site only")
    if model.N >= 64:
        raise ModelError("qed export: QED_Spin takes fewer than 64 sites")
    terms, const = model.canonical()
    return [(complex(c), "".join(LETTER[o] for o, _ in ops), [int(s) for _, s in ops]) for c, ops in terms], const


def to_qed_operator(model: Model):
    """(qed.Operator, constant): H - constant as a QED_Spin operator. Needs QED_Spin (``import qed``)."""
    import qed
    terms, const = qed_terms(model)
    parts = [qed.Operator.product(model.N, ops, sites, c) for c, ops, sites in terms]
    if not parts:
        raise ModelError("qed export: the model has no terms besides the constant")
    while len(parts) > 1:                       # pairwise sums: each + re-canonicalises both sides
        parts = [parts[k] + parts[k + 1] if k + 1 < len(parts) else parts[k] for k in range(0, len(parts), 2)]
    return parts[0], const
