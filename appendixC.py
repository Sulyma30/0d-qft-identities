"""Appendix C: bilinear plus trilinear composite fields (fermion-boson exchange), two-flavour Grassmann theory.

Bilinears: the densities n_a = f†_a f_a (a = 0, 1) with bosonic sources K_a.
Trilinears: n_a f_i and n_a f†_i, of which only n_0 f_1, n_1 f_0, n_0 f†_1, n_1 f†_0 are nonzero in 0D.
(C1) is applied to the whole generating functional: K_a -> K_a[f] = K_a + J_T f (or f†), both in the source term and in
the Hubbard-Stratonovich term ½ K χ0 K.  The trilinear variable is that of (C2), ψ^{ai} = φ̄^{ai} - ψ^a f̄_i.
The coupling χ0^-1 = [[0, -u], [-u, 0]] makes U^a_il (χ0^-1)_ab U^b_jk f†_j f_k f_l reproduce δS_int/δf†_i term by term,
including the coefficients of the identically vanishing trilinears n_i f_i.

Checks:
 (a) the cancellation identity  δS_int/δf†_i = Σ U^a_il (χ0^-1)_ab n_b f_l ;
 (b) Eq. (1): at the stationary point the composite action reproduces the exact 1PI vertices;
 (c) the structure (C4)-(C5):  Γ[φ̄, ψ] = S_0[φ̄] + (terms linear in ψ with polynomial φ̄ coefficients) + Λ[ψ].  Every other
     Taylor coefficient containing φ̄ must vanish, in particular the residual four-fermion vertex at fixed ψ.
Usage: python3 appendixC.py [order]    (total degree of the truncation, default 5, which includes all five-leg vertices)"""
import sys
import numpy as np
from qft0d import effective_action, legendre, change_variables, solve
from common import Checker
from fermions import FermionModel, antisymmetrised

ORDER = int(sys.argv[1]) if len(sys.argv) > 1 else 5
U = 0.8
CHI0_INV = np.array([[0, -U], [-U, 0]])
TRILINEARS = {"t0_f1": (0, "f1"), "t1_f0": (1, "f0"), "t0_fd1": (0, "fd1"), "t1_fd0": (1, "fd0")}    # n_a times a field

check = Checker(tol=1e-10)
model = FermionModel([[0.4, 0.25], [0.25, -0.6]], antisymmetrised(2, {(0, 1, 0, 1): U}))
density = [model.FD[a] * model.F[a] for a in (0, 1)]
largest = lambda coefficients: max(map(abs, coefficients), default=0.0)


def composite_action(order):
    """Γ[φ̄, n, t] with the fields, the bilinears n_a and the trilinears, in the variables of (C2)."""
    J = {"J_" + x: x for x in [*model.fields, *TRILINEARS]}                  # Grassmann sources -> conjugate fields
    R = model.measure.source_ring(J, ["K_n0", "K_n1"], order, count_grassmann=True)
    K = [R["K_n0"], R["K_n1"]]
    for t, (a, field) in TRILINEARS.items():
        K[a] = K[a] + R["J_" + t] * R[field]                                 # (C1)
    chi0 = np.linalg.inv(CHI0_INV)
    W = model.measure.W(sum(R["J_" + x] * R[x] for x in model.fields)
                        + sum(K[a] * density[a].to(R) for a in (0, 1))
                        + sum(K[a] * K[b] * (chi0[a, b] / 2) for a in (0, 1) for b in (0, 1)))
    Gamma = legendre(W, {**J, "K_n0": "n0", "K_n1": "n1"})
    x = Gamma.ring.absolute
    return change_variables(Gamma, {t: ("psi_" + t, x(t) - x(f"n{a}") * x(field))                   # (C2)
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
