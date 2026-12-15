"""Appendix C: bilinear plus trilinear composite fields (fermion-boson exchange), two-flavour Grassmann theory.

Bilinears φ^α: the densities n_α = f†_α f_α (α = 0, 1) with bosonic sources J_α.
Trilinears φ^{αi}: n_α f_i and n_α f†_i, of which only n_0 f_1, n_1 f_0, n_0 f†_1, n_1 f†_0 are nonzero in 0D.
(C1) is applied to the whole generating functional: J_α -> J_α + J_{αi} f_i (and conjugates), both in the source term and
in the Hubbard-Stratonovich term ½ J_α χ0^αβ J_β.  The trilinear variable is that of (C2), ψ^{αi} = φ̄^{αi} - ψ^α f̄_i.
The coupling χ0^-1 = [[0, -u], [-u, 0]] makes U^α_il (χ0^-1)_αβ U^β_jk f†_j f_k f_l reproduce δS_int/δf†_i term by term,
including the coefficients of the identically vanishing trilinears n_i f_i.

Checks:
 (a) the cancellation identity  δS_int/δf†_i = Σ U^α_il (χ0^-1)_αβ n_β f_l ;
 (b) Eq. (1): at the stationary point the composite action reproduces the exact 1PI vertices;
 (c) the structure (C4)-(C5):  Γ[φ̄, ψ] = S_0[φ̄] + (terms linear in ψ with polynomial φ̄ coefficients) + Λ[ψ].  Every other
     Taylor coefficient containing φ̄ must vanish, in particular the residual four-fermion vertex at fixed ψ.
Usage: python3 appendixC.py [order]    (total degree of the truncation, default 5, which includes all five-leg vertices)"""
import sys
import numpy as np
from qft0d import effective_action, change_variables, solve
from common import Checker
from fermions import FermionModel, antisymmetrised

ORDER = int(sys.argv[1]) if len(sys.argv) > 1 else 5
U = 0.8
CHI0_INV = np.array([[0, -U], [-U, 0]])
TRILINEARS = {"n0f1": (0, "f1"), "n1f0": (1, "f0"), "n0fd1": (0, "fd1"), "n1fd0": (1, "fd0")}    # n_a times a field

check = Checker(tol=1e-10)
model = FermionModel([[0.4, 0.25], [0.25, -0.6]], antisymmetrised(2, {(0, 1, 0, 1): U}))
density = [model.FD[a] * model.F[a] for a in (0, 1)]
largest = lambda coefficients: max(map(abs, coefficients), default=0.0)


def composite_action(order):
    """Γ[φ̄, ψ^•] with • = α (bilinears, ψ^α = φ̄^α) and • = αi (trilinears, ψ^{αi} of (C2))."""
    grassmann = [*model.fields, *TRILINEARS]
    R = model.measure.source_ring(["J_" + x for x in grassmann], ["J_n0", "J_n1"], order, count_grassmann=True)
    J = [R["J_n0"], R["J_n1"]]
    for t, (a, field) in TRILINEARS.items():
        J[a] = J[a] + R["J_" + t] * R[field]                                 # (C1)
    chi0 = np.linalg.inv(CHI0_INV)
    W = model.measure.W(sum(R["J_" + x] * R[x] for x in model.fields)
                        + sum(J[a] * density[a].to(R) for a in (0, 1))
                        + sum(J[a] * J[b] * (chi0[a, b] / 2) for a in (0, 1) for b in (0, 1)))
    Gamma = effective_action(W)
    phib = Gamma.ring.absolute
    return change_variables(Gamma, {t: ("psi_" + t, phib(t) - phib(f"n{a}") * phib(field))          # (C2)
                                    for t, (a, field) in TRILINEARS.items()})


print("=== (a) cancellation identity: dS_int/df+_i = sum_ab U^a_il (chi0^-1)_ab n_b f_l ===")
for i in (0, 1):                                                             # densities: U^a_il = δ_ai δ_il
    rhs = sum(density[b] * model.F[i] * CHI0_INV[i, b] for b in (0, 1))
    check(f"operator identity for f+_{i}: max|difference| of coefficients",
          largest((model.S_int.diff(f"fd{i}") - rhs).c.values()), 0)

Gamma = composite_action(ORDER)
R = Gamma.ring

print("\n=== (b) Eq. (1): Gamma_1PI[phibar] = Gamma[phibar, psi_phibar] ===")
Gamma_1PI = effective_action(model.W())
composites = [x for x in R.bosons + R.fermions if x not in model.fields]
on_line = Gamma.subs(solve([Gamma.diff(c) for c in composites], composites))
for a in model.fd:
    for b in model.f:
        check(f"self-energy Gamma_ab, (a,b) = ({a},{b})", on_line.d(a, b), Gamma_1PI.d(a, b))
legs = model.fd + model.f
check("four-point vertex Gamma_{f+0 f+1 f0 f1}", on_line.d(*legs), Gamma_1PI.d(*legs))

print("\n=== (c) structure (C4)-(C5) in the variables of (C2) ===")
ALLOWED = {(2, 0, 0), (2, 0, 1), (1, 1, 0)}                                  # degrees in (φ̄, ψ_T, ψ_B) of terms with φ̄
largest_coefficient = {}
for (bosons, generators), x in Gamma.c.items():
    present = [a for i, a in enumerate(R.fermions) if generators >> i & 1]
    n_phi = sum(a in model.fields for a in present)
    degrees = (n_phi, len(present) - n_phi, sum(bosons))
    if n_phi:
        largest_coefficient[degrees] = max(largest_coefficient.get(degrees, 0.0), abs(x))
check("residual four-fermion vertex at fixed psi: max|coefficient|", largest_coefficient.get((4, 0, 0), 0.0), 0)
check(f"all forbidden coefficients up to total degree {ORDER}: max|coefficient|",
      largest(x for degrees, x in largest_coefficient.items() if degrees not in ALLOWED), 0)
print("     allowed couplings present, (deg phibar, deg psi_T, deg psi_B): max|coefficient| =",
      {degrees: round(float(x), 6) for degrees, x in sorted(largest_coefficient.items()) if degrees in ALLOWED})
check.finish()
