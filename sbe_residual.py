"""Residual (interaction-irreducible) vertex of the SBE construction, Sec. III C, in the two-flavour Hubbard model
with composite fields that satisfy the cancellation conditions after Eq. (86):
  particle-hole (four components):  U^α_il (χ0^-1)_αβ U^β_jk = - U^α_jl (χ0^-1)_αβ U^β_ik = u_ijkl ,
  pairing:                          U^ppb_ij (χ0^pp)^-1 U^pp_kl = u_ijkl .
Checks:
  1. the cancellation conditions;
  2. leading orders: Γ_ijkl = -2 u_ijkl + 0 u² + ...  (bare vertex Γ1PI = +u);
  3. Eq. (87) to all orders,  Γ_ijkl = -2 u_ijkl - ½ u_i'j'k'l δ/δf̄†_i δ/δf̄†_j δ/δf̄_k G_ψ^{i'j'k'} ,
     with G_ψ^{abc} the connected three-point function of the theory with sources fixed by (φ̄, ψ)."""
from itertools import product
import numpy as np
from qft0d import effective_action
from common import Checker
from fermions import FermionModel, antisymmetrised, bilinear

check = Checker(tol=1e-10)
H = [[0.9, 0.3], [0.3, -1.1]]                                                # spin-mixing quadratic part
# particle-hole composites: charge and the spin components, with the eigenvalues of u_(il)(jk) in units of u
Uph = np.array([[[1, 0], [0, 1]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, 1], [-1, 0]]]) / np.sqrt(2)
EIGENVALUES = np.array([-1, 1, 1, -1])
Upp = Uppb = np.array([[0.0, 1.0], [-1.0, 0.0]])


def hubbard(u0):
    """The model with u_0101 = u0, its composite fields φ^•, • = ph0 ... ph3, pp, ppb, and the matrix χ0^••."""
    model = FermionModel(H, antisymmetrised(2, {(0, 1, 0, 1): u0}))
    composites = {f"ph{a}": bilinear(model.FD, U, model.F) for a, U in enumerate(Uph)}
    composites["pp"] = bilinear(model.F, Upp, model.F) / 2
    composites["ppb"] = bilinear(model.FD, Uppb, model.FD) / 2
    chi0 = np.diag([*1 / EIGENVALUES, 0, 0])
    chi0[4, 5] = chi0[5, 4] = 1
    return model, composites, chi0 / u0


print("=== 1. Cancellation conditions after Eq. (86) (u = 1), maximal deviation ===")
model, _, chi0 = hubbard(1.0)
chi0inv = np.linalg.inv(chi0)
deviation = lambda x: abs(x - model.u).max()
ph = np.einsum("ail,ab,bjk->ijkl", Uph, chi0inv[:4, :4], Uph)
check("ph:  U chi0^-1 U = u", deviation(ph), 0, tol=1e-12)
check("ph: -U chi0^-1 U (crossed) = u", deviation(-ph.transpose(1, 0, 2, 3)), 0, tol=1e-12)
check("pp:  Ubar chi0^-1 U = u", deviation(np.einsum("ij,kl->ijkl", Uppb, Upp) * chi0inv[5, 4]), 0, tol=1e-12)

print("\n=== 2. Leading orders of the residual vertex (component 0101) ===")
couplings = np.array([0.002, 0.004, 0.006, 0.008])
vertices = []
for u0 in couplings:
    model, composites, chi0 = hubbard(u0)
    vertices.append([effective_action(W).d("fd0", "fd1", "f0", "f1") for W in (model.W(2, composites, chi0), model.W())])
residual, full = np.linalg.solve(couplings[:, None] ** [1, 2, 3, 4], np.array(vertices)).T    # Taylor coefficients
check("residual vertex, coefficient of u", residual[0], -2, tol=1e-6)
check("residual vertex, coefficient of u^2 (must vanish)", residual[1], 0, tol=1e-4)
check("full 1PI vertex, coefficient of u", full[0], 1, tol=1e-6)

print("\n=== 3. Eq. (87) to all orders ===")
for u0 in (0.01, 0.3, 1.0, 3.0):
    model, composites, chi0 = hubbard(u0)
    W = model.W(2, composites, chi0)
    Gamma = effective_action(W)
    f, fd = model.f, model.fd
    # the sources that fix (φ̄, ψ):  J_a = δΓ/δφ̄^a (ζ = -1)  and  J_• = -δΓ/δψ^•
    sources = {**{"J_" + a: Gamma.diff(a) for a in f + fd}, **{"J_" + c: -Gamma.diff(c) for c in composites}}
    u = model.u
    for i, j, k, l in [(0, 1, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1)]:
        legs = fd[i], fd[j], f[k]
        correction = 0
        for a, b, c in product((0, 1), repeat=3):
            if u[a, b, c, l]:
                G3 = W.diff("J_" + fd[a], "J_" + fd[b], "J_" + f[c]).subs(sources, Gamma.ring)
                correction += u[a, b, c, l] * G3.d(*legs)
        check(f"(87) u = {u0:4.2f}, ijkl = {i}{j}{k}{l}", Gamma.d(*legs, f[l]), -2 * u[i, j, k, l] - correction / 2,
              floor=1e-300)
check.finish()
