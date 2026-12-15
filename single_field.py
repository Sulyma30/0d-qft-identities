"""One real field,  S = m/2 φ² + g/6 φ³ + λ/24 φ⁴,  with (g ≠ 0) and without cubic term."""
from math import factorial
import mpmath as mp
from qft0d import Ring, Measure, generating_functional, effective_action, change_variables, legendre
from common import Checker, Composite, tensor

mp.mp.dps = 40
check = Checker(tol=mp.mpf("1e-20"))
phi = Ring("phi")["phi"]


class Theory:
    def __init__(self, m, g, lam):
        self.m, self.g, self.lam = mp.mpf(m), mp.mpf(g), mp.mpf(lam)
        self.S = self.m * phi**2 / 2 + self.g * phi**3 / 6 + self.lam * phi**4 / 24
        self.measure = Measure(self.S)

    def dS(self, n, x):
        """S_n[x], the n-th derivative of the action at φ = x."""
        return self.S.subs({"phi": phi + x}).d(phi=n)

    def W(self, J, order, composites=None, chi0=None):
        return generating_functional(self.measure, order, composites, chi0, at={"J_phi": J})


odd, even = Theory(1, "0.7", "1.2"), Theory(1, 0, "1.2")


def derivatives(W, n_max):
    """Γ_n = δⁿΓ/δφ̄ⁿ of the 1PI action and Gⁿ = δⁿW/δJⁿ, n = 0 ... n_max."""
    Gamma = effective_action(W)
    return [Gamma.d(phi=n) for n in range(n_max + 1)], [W.d(J_phi=n) for n in range(n_max + 1)]


def pairings(n, k):
    """Number of ways to choose k unordered pairs out of n indices."""
    return factorial(n) // (2**k * factorial(k) * factorial(n - 2 * k))


def vertex_correlators(theory, J, G, order=6):
    """G^m_(2)^k_l = (-1)^(m+k+l-1) <φ^m R^k Q^l>_c  with  R = ½ S_4 φφ  and  Q = δS_int/δφ - Σφ."""
    Sigma = -1 / G - theory.m
    R = theory.lam * phi**2 / 2
    Q = theory.g * phi**2 / 2 + theory.lam * phi**3 / 6 - Sigma * phi
    W = theory.W(J, order, {"R": R, "Q": Q})
    return lambda m, k, l: W.d(J_phi=m, J_R=k, J_Q=l)


# ============================================================================================================
print("\n=== A. Background-field structure, Eqs. (2a) and (21) ===")
phib = mp.mpf("0.3")
J = odd.measure.source_for_mean(phib)
Gam, G = derivatives(odd.W(J, 4), 4)
shifted = Theory(odd.dS(2, phib), odd.dS(3, phib), odd.lam)           # theory of the fluctuations around φ̄
Omega, _ = derivatives(shifted.W(shifted.measure.source_for_mean(0), 2), 0)
check("(2a): Gamma1PI(phib) - S(phib) = Omega(S2[phib],S3[phib])", Gam[0] - odd.dS(0, phib), Omega[0])
check("(21): Gamma_1 = S_1 - 1/2 S_3[phib] G + 1/6 S_4 G^3", Gam[1],
      odd.dS(1, phib) - odd.dS(3, phib) * G[2] / 2 + odd.lam * G[3] / 6)


# ============================================================================================================
print("\n=== B. Symmetric estimators, Eqs. (114)-(119) and the rule of Sec. IV B ===")


def estimator_checks(theory, J, tag):
    W = theory.W(J, 6)
    phib = W.d("J_phi")
    Gam, G = derivatives(W, 6)
    Gi = 1 / G[2]
    Gmkl = vertex_correlators(theory, J, G[2])

    def L(m, n):
        """m external propagators and n amputated legs, distributed over R (two legs) and Q (one leg)."""
        return sum(pairings(n, k) * Gmkl(m, k, n - 2 * k) for k in range(n // 2 + 1))

    L12, L13, L14, L21, L22, L30 = L(1, 2), L(1, 3), L(1, 4), L(2, 1), L(2, 2), L(3, 0)
    check(f"[{tag}] (119) Gamma_2 = S_2 + L_2 - 1/2 S_4 phib^2", Gam[2],
          theory.dS(2, phib) + L(0, 2) - theory.lam * phib**2 / 2)
    check(f"[{tag}] (114) Gamma_3 = S_3 + L_3", Gam[3], theory.dS(3, phib) + L(0, 3))
    check(f"[{tag}] (115) Gamma_4 = S_4 + L_4 - 3 L12 G^-1 L12", Gam[4], theory.lam + L(0, 4) - 3 * L12 * Gi * L12)
    check(f"[{tag}] rule, n=5: L5 - 10 L13 G^-1 L12 + 15 L12 G^-1 L21 G^-1 L12", Gam[5],
          L(0, 5) - 10 * L13 * Gi * L12 + 15 * L12 * Gi * L21 * Gi * L12)
    check(f"[{tag}] rule, n=6 (full tree incl. odd terms)", Gam[6],
          L(0, 6) - 15 * L14 * Gi * L12 - 10 * L13 * Gi * L13 + 60 * L13 * Gi * L21 * Gi * L12
          + 45 * L12 * Gi * L22 * Gi * L12 - 15 * L30 * (Gi * L12)**3 - 90 * L12 * Gi * L21 * Gi * L21 * Gi * L12)
    if theory is even:
        check(f"[{tag}] (118) Gamma_6 = L6 - 10 L13 G^-1 L13 (even)", Gam[6], L(0, 6) - 10 * L13 * Gi * L13)


J_zero = odd.measure.source_for_mean(0)                               # source with φ̄ = 0
estimator_checks(odd, mp.mpf("0.15"), "odd, phib!=0")
estimator_checks(odd, J_zero, "odd, phib=0")
estimator_checks(even, 0, "even")


# ============================================================================================================
print("\n=== C. Omega[S2,S3] and asymptotic classes, Eqs. (98)-(113) ===")
# Ω as a function of S• = (-S_2/2, S_3/6): the shifts s2, s3 of S• are the sources of -φ² and φ³
Omega = legendre(odd.W(J_zero, 6, {"s2": -phi**2, "s3": phi**3}), {"J_phi": "phi"})
Gam, G = derivatives(odd.W(J_zero, 6), 6)
check("dOmega/dS_2 = G^2", Omega.d("J_s2"), G[2])
check("dOmega/dS_3 = G^3", Omega.d("J_s3"), G[3])

# along S• = x S•' + y S•'' (derivatives of S•[φ̄] at φ̄ = 0), ∂/∂x and ∂/∂y contract one leg of δ^mΩ/δS•^m
XY = Ring("x y", order=6)
x, y, S3, S4 = XY["x"], XY["y"], odd.g, odd.lam
Omega_xy = Omega.subs({"phi": 0, "J_s2": -(x * S3 + y * S4) / 2, "J_s3": x * S4 / 6}, XY)


def K(m, n):
    """Asymptotic class K^m_n = (S•'')^(n-m-1) (S•')^(2m+2-n) δ^(m+1)Ω/δS•^(m+1), Eq. (99a)."""
    return Omega_xy.d(x=2 * m + 2 - n, y=n - m - 1)


for n in range(3, 7):
    check(f"(98) Gamma_{n} = S_{n} + sum_m P K^(m-1)_{n}", Gam[n],
          odd.dS(n, 0) + sum(pairings(n, n - m) * K(m - 1, n) for m in range((n + 1) // 2, n + 1)))

Gi = 1 / G[2]
Gmkl = vertex_correlators(odd, J_zero, G[2])
check("(104) K^1_2 = G_2", K(1, 2), Gmkl(0, 0, 2))
check("(106) K^2_3 = G_3", K(2, 3), Gmkl(0, 0, 3))
check("(112) K^1_3 = G_(2)1", K(1, 3), Gmkl(0, 1, 1))
check("(109) K^3_4 = G_4 - 3 G^1_2 G^-1 G^1_2", K(3, 4), Gmkl(0, 0, 4) - 3 * Gmkl(1, 0, 2) * Gi * Gmkl(1, 0, 2))
check("(113) K^1_4 = G_(2)(2) - G^1_(2) G^-1 G^1_(2)", K(1, 4), Gmkl(0, 2, 0) - Gmkl(1, 1, 0) * Gi * Gmkl(1, 1, 0))
check("(113) K^2_4 = G_(2)2 - G^1_(2) G^-1 G^1_2", K(2, 4), Gmkl(0, 1, 2) - Gmkl(1, 1, 0) * Gi * Gmkl(1, 0, 2))
check("core class K^4_5 = tree of G^m_n (n=5)", K(4, 5), Gmkl(0, 0, 5) - 10 * Gmkl(1, 0, 3) * Gi * Gmkl(1, 0, 2)
      + 15 * Gmkl(1, 0, 2) * Gi * Gmkl(2, 0, 1) * Gi * Gmkl(1, 0, 2))


# ============================================================================================================
# Composite effective actions Γ[φ̄, ψ•], truncated at total degree 5


def two_pi(theory, J):
    """2PI: • = (2) with φ^(2) = φ², and ψ^(2) = G² = φ̄² - φ̄^(2)."""
    W = theory.W(J, 5, {"(2)": phi**2})
    Gamma = effective_action(W)
    phib, phib2 = (Gamma.ring.absolute(v) for v in ("phi", "(2)"))
    Gamma = change_variables(Gamma, {"(2)": ("G2", phib**2 - phib2)})
    return Composite(Gamma, W, ["phi"], {"G2": ["J_phi"] * 2})


def three_pi(theory, J):
    """3PI: • = ((2), (3)) with φ^(n) = φ^n, and ψ^(2) = G², ψ^(3) = G³ = φ̄^(3) + 3 φ̄ G² - φ̄³."""
    W = theory.W(J, 5, {"(2)": phi**2, "(3)": phi**3})
    Gamma = effective_action(W)
    phib, phib2, phib3 = (Gamma.ring.absolute(v) for v in ("phi", "(2)", "(3)"))
    G2 = phib**2 - phib2
    G3 = phib3 + 3 * phib * G2 - phib**3
    Gamma = change_variables(Gamma, {"(2)": ("G2", G2), "(3)": ("G3", G3)})
    return Composite(Gamma, W, ["phi"], {"G2": ["J_phi"] * 2, "G3": ["J_phi"] * 3})


def hubbard_stratonovich(theory, J, U, chi0):
    """ψ^• = φ̄^• for the single composite field φ^• = U φ², with the term ½ J_• χ0 J_•."""
    W = theory.W(J, 5, {"HS": mp.mpf(U) * phi**2}, chi0=[[mp.mpf(chi0)]])
    return Composite(effective_action(W), W, ["phi"], {"HS": ["J_HS"]})


def tree_checks(theory, J, C, tag):
    Gam, _ = derivatives(theory.W(J, 5), 5)
    on_line = C.Gamma.subs(C.line)
    for n in (2, 3, 4, 5):
        check(f"[{tag}] (1)  Gamma1PI_{n} = d^{n}/dphib^{n} Gamma[phib, psi_phib]", Gam[n], on_line.d(phi=n))

    def I(n, open_legs=0):
        """I_n with [open_legs] additional composite legs (an array over their components)."""
        return tensor(C.I, *["phi"] * n, *[C.composites] * open_legs)

    chi, I1, I2, I3 = C.chi, I(1, 2), I(2, 1), I(3, 1)
    check(f"[{tag}] (72) Gamma1PI_2 = I_2", Gam[2], I(2))
    check(f"[{tag}] (72) Gamma1PI_3 = I_3", Gam[3], I(3))
    check(f"[{tag}] (77) Gamma_4 = I_4 + P_3 I_2. chi I_2.", Gam[4], I(4) + 3 * I2 @ chi @ I2)
    check(f"[{tag}] (81) Gamma_5 = I_5 + P10 I3.chiI2. + P15 I2.chiI1..chiI2.", Gam[5],
          I(5) + 10 * I3 @ chi @ I2 + 15 * I2 @ chi @ I1 @ chi @ I2)
    dpsi1 = tensor(C.Gamma, "phi", C.composites) @ chi
    dpsi2 = I2 @ chi
    dpsi3 = (I3 + 3 * I2 @ chi @ I1) @ chi
    for i, c in enumerate(C.composites):
        psi = C.line[c]
        check(f"[{tag}] (70) dpsi/dphib = Gamma_(phi .) chi  [comp {i + 1}]", C.response[0, i], dpsi1[i])
        check(f"[{tag}] (76) d2psi/dphib2 = I_2. chi  [comp {i + 1}]", psi.d(phi=2), dpsi2[i])
        check(f"[{tag}] (82) d3psi/dphib3 = (I3. + P3 I2.chiI1..)chi  [comp {i + 1}]", psi.d(phi=3), dpsi3[i])


print("\n=== D. Composite-field tree expansions, Sec. III B (odd theory, phib != 0) ===")
J = mp.mpf("0.15")
C2_odd, C3_odd = two_pi(odd, J), three_pi(odd, J)
tree_checks(odd, J, C2_odd, "psi=G2")
tree_checks(odd, J, C3_odd, "psi=(G2,G3)")
tree_checks(odd, J, hubbard_stratonovich(odd, J, "0.8", "0.5"), "HS, U=0.8, chi0=+0.5")
tree_checks(odd, J, hubbard_stratonovich(odd, J, "1.3", "-0.7"), "HS, U=1.3, chi0=-0.7")


# ============================================================================================================
print("\n=== E. Even theory: Eqs. (32), (33), (37), (38) ===")
C2, C3 = two_pi(even, 0), three_pi(even, 0)
tree_checks(even, 0, C2, "even, psi=G2")
tree_checks(even, 0, C3, "even, psi=(G2,G3)")
Gam, Gn = derivatives(even.W(0, 6), 6)
G, chi22 = Gn[2], C2.chi[0, 0]
I4_2PI, I22_2PI = C2.I.d(phi=4), C2.I.d("G2", phi=2)                                      # I^2PI_4, I^2PI_2(2)
I4, I22, I33, I123 = C3.I.d(phi=4), C3.I.d("G2", phi=2), C3.I.d("G3", phi=3), C3.I.d("phi", "G2", "G3")   # 3PI
check("(32) chi^(2)(2) = G^4 Gamma_4 - 2 G^2", chi22, G**4 * Gam[4] - 2 * G**2)
check("(33) Gamma_4 G G = I^2PI_2(2) chi^(2)(2)", Gam[4] * G**2, I22_2PI * chi22)
check("(37) Gamma_4 = I^2PI_4 + P3 I^2PI_2(2) G G Gamma_4", Gam[4], I4_2PI + 3 * I22_2PI * G**2 * Gam[4])
check("fn.[76] I^2PI_4 = I^3PI_4 (even)", I4_2PI, I4)
check("(38) I^2PI_4 = S_4 + I^3PI_3(3) G G G Gamma_4", I4_2PI, even.lam + I33 * G**3 * Gam[4])


# ============================================================================================================
print("\n=== F. Appendix B formulas ===")
Gam_o, Gn_o = derivatives(odd.W(J, 4), 4)
G_o = Gn_o[2]
dG2, ddG2, ddG3 = C2_odd.line["G2"].d(phi=1), C2_odd.line["G2"].d(phi=2), C3_odd.line["G3"].d(phi=2)
check("(B4) chi^(2)(2) = G'' G G - 2 G G  (odd)", C2_odd.chi[0, 0], ddG2 * G_o**2 - 2 * G_o**2)
check("(B5) G'' = (Gamma4 + 2 Gamma3 G Gamma3) G G  (odd)", ddG2, (Gam_o[4] + 2 * Gam_o[3] * G_o * Gam_o[3]) * G_o**2)
check("(B6) chi^(3)(2) = G3'' G G - P2P3 G G' G  (odd)", C3_odd.chi[1, 0], ddG3 * G_o**2 - 6 * G_o * dG2 * G_o)

ddG2, dddG3 = C3.line["G2"].d(phi=2), C3.line["G3"].d(phi=3)
Gamma22, Gamma33 = C3.Gamma.d(G2=2), C3.Gamma.d(G3=2)
check("(B7) chi^(3)(3) G^-3 = G3''' - P3P3 G'' + 6  (even)", C3.chi[1, 1] / G**3, dddG3 - 9 * ddG2 + 6)
check("(B8) G3''' GGG = G6 - G G'' G G'' G  (even, 0D form)", dddG3 * G**3, Gn[6] - G * ddG2 * G * ddG2 * G)
check("below (B9): I^2PI_2(2) = I^3PI_2(2)|even", I22_2PI, I22)
check("(B9) Gamma_(2)(2) G G = -1/2 I^3PI_2(2) G G + 1/2 delta  (even, 0D form)",
      Gamma22 * G**2, -I22 * G**2 / 2 + mp.mpf(1) / 2)
check("(B11) 3 G Gamma_(3)(3) = -G I_1(2)(3) - 1/3 P3 Gamma_(2)(2)  (even)", 3 * G * Gamma33, -G * I123 - Gamma22)
check("(B12) I^3PI_3(3) + P3 (I_1(2)(3) + 3 Gamma_(3)(3)) G'' = 6 Gamma_(3)(3) + 1/6 P6 G^-3  (even)",
      I33 + 3 * (I123 + 3 * Gamma33) * ddG2, 6 * Gamma33 + 1 / G**3)
check("(B13) G'' I_1(2)(3) = -1/3 P3 Gamma4 G I^2PI_2(2) - 1/2 G'' I^3PI_3(3)  (even)",
      ddG2 * I123, -Gam[4] * G * I22 - ddG2 * I33 / 2)
_, m = even.measure.moments(6)
check("(28) chi^(3)(3) = -<p3 p3> - <p3 p> G^-1 <p p3>  (even)", C3.chi[1, 1], -m[6] - m[4] * (1 / G) * m[4])

check.finish()
