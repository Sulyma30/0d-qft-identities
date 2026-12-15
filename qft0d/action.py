"""Generating functional and effective action of a theory with composite fields φ^•[φ].

The bullet stands for the index of the composite field, e.g. • = (2), (3) for φ^(2) = φφ and φ^(3) = φφφ (nPI), or
• = ph, pp, ppb for fermion bilinears.  Series variables are named after their index: the source J_• is "J_(2)", and the
field average φ̄^• is "(2)", so that Γ.d("phi", "phi", "(2)") is the derivative with the lower indices of the paper."""
from .legendre import legendre


def generating_functional(measure, order, composites=None, chi0=None, at=None):
    """W[J_a, J_•] with  exp(-W) = ∫ dφ exp(-S[φ] - J_a φ^a - J_• φ^•[φ] - ½ J_• χ0^•• J_•).

    [composites] = {index •: polynomial φ^•[φ]};  [chi0] = matrix χ0^••  of the Hubbard-Stratonovich term;
    [at] = {"J_...": background value of the source}."""
    composites = composites or {}
    R = measure.source_ring(["J_" + a for a in measure.fields], ["J_" + c for c in composites], order)
    J = [R["J_" + c] for c in composites] #composite source
    term = sum(R["J_" + a] * R[a] for a in measure.fields) + sum(j * p.to(R) for j, p in zip(J, composites.values())) #J_a φ^a + J_• φ^•[φ]
    if chi0 is not None:
        term = term + sum(J[c] * J[d] * (x / 2) for c, row in enumerate(chi0) for d, x in enumerate(row)) #½ J_• χ0^•• J_•
    return measure.W(term, at)


def effective_action(W):
    """Γ[φ̄, φ̄^•], the Legendre transform of a [generating_functional] in all its sources J_a and J_•. The averages
    are named after their index:  "J_phi" -> "phi",  "J_(2)" -> "(2)"."""
    return legendre(W, {s: s[len("J_"):] for s in W.ring.bosons + W.ring.fermions})
