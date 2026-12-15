"""Generating functional and effective action of a theory with composite fields."""
from .legendre import legendre


def generating_functional(measure, order, composites=None, chi0=None, at=None):
    """W(J, K) for the source term  Σ_f J_f φ_f + Σ_c K_c O_c + ½ Σ_cd K_c χ0_cd K_d .

    [composites] = {name: operator O_c, a polynomial in the fields}; [chi0] is the matrix of the
    Hubbard-Stratonovich term; [at] gives background sources.  The sources are named J_<field> and K_<composite>."""
    ops = composites or {}
    R = measure.source_ring(["J_" + f for f in measure.fields], ["K_" + c for c in ops], order)
    K = [R["K_" + c] for c in ops]
    term = sum(R["J_" + f] * R[f] for f in measure.fields) + sum(k * O.to(R) for k, O in zip(K, ops.values()))
    if chi0 is not None:
        term = term + sum(K[c] * K[d] * (x / 2) for c, row in enumerate(chi0) for d, x in enumerate(row))
    return measure.W(term, at)


def effective_action(W):
    """Γ[φ̄, ψ]: Legendre transform of a [generating_functional] in all its sources.  φ̄ keeps the name of its field
    and ψ the name of its composite."""
    return legendre(W, {s: s[2:] for s in W.ring.bosons + W.ring.fermions})
