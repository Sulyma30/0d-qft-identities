"""Grassmann fields,  S = f†_i h_ij f_j + ¼ u_ijkl f†_i f†_j f_k f_l :  the fermionic relation (11), the SBE decomposition
(63) and its ζ-signed general form (77), and the Schwinger-Dyson equations (67), (68), for two flavours and for three
flavours with a generic interaction.

The composite fields φ^α, α = ph, pp, ppb (for pp with a bar), are those of Eq. (60),
  φ^ph = U^ph_ij f†_i f_j ,   φ^pp = ½ U^pp_ij f_i f_j ,   φ^ppb = ½ U^ppb_ij f†_i f†_j ,
with U^ph Hermitian and U^pp, U^ppb antisymmetric, and the Hubbard-Stratonovich term (61) is
  ½ J_ph χ0^ph J_ph + J_pp χ0^pp J_ppb .
The composite variable of the effective action is ψ^α = φ̄^α, and the Yukawa vertices are I^α_ij."""
from itertools import product
import numpy as np
from qft0d import Ring, GrassmannIntegral, generating_functional, effective_action
from common import Checker, Composite, tensor

ZETA = -1


class FermionModel:
    """Action and fields of the model; f† is called fd."""

    def __init__(self, h, u):
        self.nf, self.u = len(h), u
        self.f = [f"f{i}" for i in range(self.nf)]
        self.fd = [f"fd{i}" for i in range(self.nf)]
        self.fields = self.f + self.fd
        R = Ring(fermions=self.fields, numbers=float)
        self.F, self.FD = [R[a] for a in self.f], [R[a] for a in self.fd]
        self.S_int = sum(self.FD[i] * self.FD[j] * self.F[k] * self.F[l] * (x / 4)
                         for (i, j, k, l), x in np.ndenumerate(u))
        self.measure = GrassmannIntegral(bilinear(self.FD, h, self.F) + self.S_int)

    def W(self, order=0, composites=None, chi0=None):
        """Generating functional, truncated at [order] in the (bosonic) composite sources J_α only."""
        return generating_functional(self.measure, order, composites, chi0)


def bilinear(A, M, B):
    """A_i M_ij B_j"""
    return sum(A[i] * B[j] * x for (i, j), x in np.ndenumerate(np.array(M)))


def antisymmetrised(nf, values):
    """u_ijkl antisymmetrised in (ij) and in (kl), from its independent components {(i, j, k, l): value}."""
    u = np.zeros((nf,) * 4)
    for (i, j, k, l), x in values.items():
        u[i, j, k, l] += x
    u = u - u.transpose(1, 0, 2, 3)
    return u - u.transpose(0, 1, 3, 2)


def sbe_checks(check, tag, order, h, u, Uph, Upp, Uppb, chi0ph, chi0pp):
    model = FermionModel(h, u)
    nf, f, fd, fields = model.nf, model.f, model.fd, model.fields
    W = model.W()
    Gamma = effective_action(W)
    composites = {"ph": bilinear(model.FD, Uph, model.F), "pp": bilinear(model.F, Upp, model.F) / 2,
                  "ppb": bilinear(model.FD, Uppb, model.FD) / 2}
    chi0 = [[chi0ph, 0, 0], [0, 0, chi0pp], [0, chi0pp, 0]]
    W_composite = model.W(order, composites, chi0)
    C = Composite(effective_action(W_composite), W_composite, fields, {c: ["J_" + c] for c in composites})

    J = ["J_" + a for a in fields]
    G = tensor(W, J, J)
    GGamma = G @ tensor(Gamma, fields, fields)
    for a, c in product(range(2 * nf), repeat=2):
        check(f"[{tag}] (11) sum_b G^ab Gamma_bc = -zeta delta  [a={a},c={c}]", GGamma[a, c], -ZETA * (a == c))

    Gam4, residual = tensor(Gamma, fd, fd, f, f), tensor(C.Gamma, fd, fd, f, f)
    chi, I = C.chi, tensor(C.I, fields, fields, C.composites)                # χ^αβ and I^α_ab, stored as I[a, b, α]
    ph, pp, ppb = 0, 1, 2
    Iph, Ipp, Ippb = I[nf:, :nf, ph], I[nf:, nf:, pp], I[:nf, :nf, ppb]       # I^ph_ij, I^pp_ij, I^ppb_ij
    for n, k, l, m in product(range(nf), repeat=4):
        channels = [Ipp[n, k] * chi[pp, ppb] * Ippb[l, m], Iph[k, l] * chi[ph, ph] * Iph[n, m],
                    -Iph[n, l] * chi[ph, ph] * Iph[k, m]]
        if (n, k, l, m) == (0, 1, 0, 1):
            print("     residual vertex and channel terms of (63):", residual[n, k, l, m], *channels)
        check(f"[{tag}] (63) SBE decomposition Gamma1PI_nklm, nklm={n}{k}{l}{m}", Gam4[n, k, l, m],
              residual[n, k, l, m] + sum(channels))
        a, b, c, d = nf + n, nf + k, l, m
        check(f"[{tag}] (77) general form with zeta-signed P_3, nklm={n}{k}{l}{m}", Gam4[n, k, l, m],
              residual[n, k, l, m] + I[a, b] @ chi @ I[c, d] + ZETA * I[a, c] @ chi @ I[b, d] + I[a, d] @ chi @ I[b, c])

    g = G[:nf, nf:]                                                          # propagator G^{f_i f†_j}
    I0 = -np.array(Uph) / chi0ph
    Pi = np.trace(I0 @ g @ Iph @ g)
    check(f"[{tag}] (67) chi^ph = chi0 + chi0 Pi chi^ph", chi[ph, ph], chi0ph + chi0ph * Pi * chi[ph, ph])
    for k, l in product(range(nf), repeat=2):
        T = np.array([[Gam4[n, k, l, m] - I[nf + k, l] @ chi @ I[nf + n, m] for m in range(nf)] for n in range(nf)])
        check(f"[{tag}] (68) Yukawa vertex I^ph_kl, kl={k}{l}", Iph[k, l], I0[k, l] + np.trace(T @ g @ I0 @ g))


TWO_FLAVOURS = dict(h=[[0.3, 0.2], [0.2, -0.5]], u=antisymmetrised(2, {(0, 1, 0, 1): 1.1}),
                    Uph=[[0.7, 0.3], [0.3, -0.4]], Upp=[[0, 0.9], [-0.9, 0]], Uppb=[[0, 0.6], [-0.6, 0]],
                    chi0ph=0.5, chi0pp=0.8)


def three_flavours():
    """Generic Hermitian interaction: u_(ij)(kl) is symmetric under exchange of the pairs."""
    rng = np.random.default_rng(1)
    random = lambda: rng.normal(size=(3, 3))
    pairs = [(0, 1), (0, 2), (1, 2)]
    A, Uph, Upp, Uppb = random() * 0.6, random(), random(), random()
    return dict(h=np.diag([1.0, -0.8, 1.3]) + 0.25 * np.array([[0, 1, -0.6], [1, 0, 0.8], [-0.6, 0.8, 0]]),
                u=antisymmetrised(3, {p + q: (A + A.T)[i, j] / 2
                                      for i, p in enumerate(pairs) for j, q in enumerate(pairs)}),
                Uph=(Uph + Uph.T) / 2, Upp=Upp - Upp.T, Uppb=Uppb - Uppb.T, chi0ph=0.6, chi0pp=0.9)


if __name__ == "__main__":
    check = Checker(tol=1e-10)
    print("=== Two flavours ===")
    sbe_checks(check, "2 flavours", order=3, **TWO_FLAVOURS)
    print("\n=== Two flavours, truncated at second order in the composite sources (sufficient for these equations) ===")
    sbe_checks(check, "2 flavours, order 2", order=2, **TWO_FLAVOURS)
    print("\n=== Three flavours, generic interaction ===")
    sbe_checks(check, "3 flavours", order=2, **three_flavours())
    check.finish()
