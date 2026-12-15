"""Two real fields with generic couplings, testing the tensor structure of the equations:
S = 1/2 S_ab φ^a φ^b + 1/6 S_abc φ^a φ^b φ^c + 1/24 S_abcd φ^a φ^b φ^c φ^d,  with and without cubic term."""
from itertools import combinations, product
from math import factorial
import numpy as np
import mpmath as mp
from qft0d import Ring, Measure, generating_functional, effective_action, change_variables, inverse
from common import Checker, Composite, tensor

mp.mp.dps = 30
check = Checker(tol=mp.mpf("1e-18"))
PHI = ["phi0", "phi1"]
F = Ring(PHI)
phi = [F[a] for a in PHI]

PAIRS = [(0, 0), (0, 1), (1, 1)]                                      # independent components of G^ab, R_ab
PAIR = np.array([[0, 1], [1, 2]])                                     # position of (a, b) in PAIRS
WEIGHT = np.array([[1, 2], [2, 1]])                                   # ∂/∂G^01 counts both G^01 and G^10


def form(**components):
    """(1/n!) S_ab... φ^a φ^b ... of a symmetric tensor given by its independent components, e.g. S001=0.2."""
    terms = [(name.count("0"), name.count("1"), mp.mpf(str(v))) for name, v in components.items()]
    return sum(phi[0]**i * phi[1]**j * (v / (factorial(i) * factorial(j))) for i, j, v in terms)


S_quadratic = form(S00=1.0, S01=0.3, S11=1.4)
S_cubic = form(S000=0.5, S001=-0.3, S011=0.2, S111=0.4)
S_quartic = form(S0000=1.2, S0001=0.2, S0011=0.5, S0111=-0.15, S1111=1.5)


class Theory:
    def __init__(self, cubic, J):
        self.S_int = cubic + S_quartic
        self.measure = Measure(S_quadratic + self.S_int)
        self.J = {"J_" + a: mp.mpf(x) for a, x in zip(PHI, J)}

    def W(self, order, composites=None):
        return generating_functional(self.measure, order, composites, at=self.J)

    def composite(self, order):
        """2PI: • = (ab) with φ^(ab) = φ^a φ^b, and ψ^(ab) = G^ab = φ̄^a φ̄^b - φ̄^(ab)."""
        W = self.W(order, {f"({a}{b})": phi[a] * phi[b] for a, b in PAIRS})
        Gamma = effective_action(W)
        phib = Gamma.ring.absolute
        Gamma = change_variables(Gamma, {f"({a}{b})": (f"G{a}{b}", phib(PHI[a]) * phib(PHI[b]) - phib(f"({a}{b})"))
                                         for a, b in PAIRS})
        return Composite(Gamma, W, PHI, {f"G{a}{b}": ("J_" + PHI[a], "J_" + PHI[b]) for a, b in PAIRS})


def pairings(idx):
    """The three ways (P_3) to split four indices into two pairs."""
    a, b, c, d = idx
    return [((a, b), (c, d)), ((a, c), (b, d)), ((a, d), (b, c))]


def matchings(idx):
    """All ways to distribute indices over unordered pairs and singles: yields (pairs, singles)."""
    if not idx:
        yield [], []
        return
    a, rest = idx[0], idx[1:]
    for pairs, singles in matchings(rest):
        yield pairs, [a, *singles]
    for i, b in enumerate(rest):
        for pairs, singles in matchings(rest[:i] + rest[i + 1:]):
            yield [(a, b), *pairs], singles


def name(idx):
    return "".join(map(str, idx))


def attach(T, G):
    """T_{...ab} G^ac G^bd: propagators on the last two legs of T."""
    for _ in range(2):
        T = np.tensordot(T, G, (T.ndim - 2, 0))
    return T


# ============================================================================================================
def estimators(theory, tag):
    """Symmetric estimators with  R_ab = ½ S_abcd φ^c φ^d  and  Q_a = δS_int/δφ^a - Σ_ab φ^b."""
    W = theory.W(4)
    Gamma = effective_action(W)
    J = list(theory.J)
    Gi = inverse(tensor(W, J, J))
    Sigma = -Gi - tensor(S_quadratic, PHI, PHI)
    R = {f"R{a}{b}": S_quartic.diff(PHI[a], PHI[b]) for a, b in PAIRS}
    Q = {f"Q{a}": theory.S_int.diff(PHI[a]) - phi[0] * Sigma[a, 0] - phi[1] * Sigma[a, 1] for a in (0, 1)}
    Wc = theory.W(4, {**R, **Q})

    def L(idx, *external):
        """External propagators and amputated legs [idx], distributed over R (two legs) and Q (one leg)."""
        return sum(Wc.d(*[J[e] for e in external], *[f"J_R{min(p)}{max(p)}" for p in pairs],
                        *[f"J_Q{a}" for a in singles]) for pairs, singles in matchings(idx))

    at_phib = {a: F[a] + x for a, x in Gamma.ring.point.items()}
    S, S4_phib = theory.measure.S.subs(at_phib), S_quartic.subs(at_phib)
    for idx in PAIRS:
        ab = [PHI[a] for a in idx]
        check(f"[{tag}] (119) Gamma_{name(idx)}", Gamma.d(*ab), S.d(*ab) + L(idx) - S4_phib.d(*ab))
    for idx in [(0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)]:
        abc = [PHI[a] for a in idx]
        check(f"[{tag}] (114) Gamma_{name(idx)}", Gamma.d(*abc), S.d(*abc) + L(idx))
    L12 = np.array([[[L((a, b), e) for e in (0, 1)] for b in (0, 1)] for a in (0, 1)])
    for idx in [(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 1), (1, 1, 1, 1)]:
        abcd = [PHI[a] for a in idx]
        check(f"[{tag}] (115) Gamma_{name(idx)}", Gamma.d(*abcd),
              S.d(*abcd) + L(idx) - sum(L12[p] @ Gi @ L12[q] for p, q in pairings(idx)))


# ============================================================================================================
def tree_expansion(theory, C, tag):
    """Composite tree expansion (70), (72), (77), (81) with the P_3, P_10 and P_15 index sums."""
    Gamma = effective_action(theory.W(5))
    Gam = lambda idx: Gamma.d(*[PHI[a] for a in idx])
    I = lambda idx: C.I.d(*[PHI[a] for a in idx])
    chi, psi = C.chi, C.composites
    I1, I2, I3 = tensor(C.I, PHI, psi, psi), tensor(C.I, PHI, PHI, psi), tensor(C.I, PHI, PHI, PHI, psi)
    dpsi = tensor(C.Gamma, PHI, psi) @ chi
    for c, (i, (a, b)) in product((0, 1), enumerate(PAIRS)):
        check(f"[{tag}] (70) dG^{a}{b}/dphib_{c} = Gamma_(phi .) chi", C.response[c, i], dpsi[c, i])
    for idx in [(0, 1), (1, 1), (0, 0, 1), (0, 1, 1)]:
        check(f"[{tag}] (72) Gamma_{name(idx)} = I", Gam(idx), I(idx))
    for idx in [(0, 0, 0, 1), (0, 0, 1, 1), (0, 1, 1, 1)]:
        check(f"[{tag}] (77) Gamma_{name(idx)}", Gam(idx), I(idx) + sum(I2[p] @ chi @ I2[q] for p, q in pairings(idx)))
    for idx in [(0, 0, 0, 0, 1), (0, 0, 1, 1, 1), (0, 1, 1, 1, 1)]:
        rest = lambda taken: tuple(idx[i] for i in range(5) if i not in taken)
        P10 = sum(I2[idx[i], idx[j]] @ chi @ I3[rest((i, j))] for i, j in combinations(range(5), 2))
        P15 = sum(I2[p] @ chi @ I1[idx[i]] @ chi @ I2[q] for i in range(5) for p, q in pairings(rest((i,))))
        check(f"[{tag}] (81) Gamma_{name(idx)}", Gam(idx), I(idx) + P10 + P15)


# ============================================================================================================
def parquet_and_appendix_b(theory, C, tag, even):
    """Eqs. (32), (33), (37), (B4), (B5), (B9) as equations between full tensors with ordered index sums."""
    W = theory.W(4)
    Gamma = effective_action(W)
    G = tensor(W, list(theory.J), list(theory.J))
    Gam3, Gam4 = tensor(Gamma, PHI, PHI, PHI), tensor(Gamma, PHI, PHI, PHI, PHI)
    chi = C.chi[PAIR][..., PAIR]                                                       # χ^(ab)(cd)
    ddG = np.array([tensor(C.line[c], PHI, PHI) for c in C.composites])[PAIR]          # δ²G^ab/δφ̄^c δφ̄^d
    GG = np.tensordot(G, G, 0)                                                         # G^ab G^cd
    disconnected = GG.transpose(0, 2, 1, 3) + GG.transpose(0, 2, 3, 1)                 # G^ac G^bd + G^ad G^bc
    exchange = np.tensordot(np.tensordot(Gam3, G, (2, 0)), Gam3, (2, 0))               # Γ_acf G^fe Γ_ebd, as [a,c,b,d]
    exchange = exchange.transpose(0, 2, 1, 3) + exchange.transpose(0, 2, 3, 1)

    B4 = attach(ddG, G) - disconnected
    B5 = attach(Gam4 + exchange, G)
    for (a, b), (c, d) in product(PAIRS, PAIRS):
        check(f"[{tag}] (B4) chi^({a}{b})({c}{d})", chi[a, b, c, d], B4[a, b, c, d])
        check(f"[{tag}] (B5) d2G^{c}{d}/dphib_{a} dphib_{b}", ddG[c, d, a, b], B5[a, b, c, d])
    if not even:
        return

    I2 = tensor(C.I, PHI, PHI, C.composites)[..., PAIR] / WEIGHT                       # I^2PI_ab(cd)
    I2GG = attach(I2, G)
    rhs32 = attach(attach(Gam4, G).transpose(2, 3, 0, 1), G).transpose(2, 3, 0, 1) - disconnected
    lhs33, rhs33 = attach(Gam4, G), np.tensordot(I2, chi, 2)
    for (a, b), (c, d) in product(PAIRS, PAIRS):
        check(f"[{tag}] (32) chi^({a}{b})({c}{d})", chi[a, b, c, d], rhs32[a, b, c, d])
        check(f"[{tag}] (33) BSE, ordered sums, ({a}{b})({c}{d})", lhs33[a, b, c, d], rhs33[a, b, c, d])
    channel = np.tensordot(I2GG, Gam4, 2)
    for idx in [(0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 1)]:
        check(f"[{tag}] (37) parquet, ordered sums, Gamma_{name(idx)}", Gam4[idx],
              C.I.d(*[PHI[a] for a in idx]) + sum(channel[p + q] for p, q in pairings(idx)))

    # (B9): δ²Γ/δG^ab δG^c'd' G^c'c G^d'd = -1/2 I^3PI_ab(c'd') G^c'c G^d'd + 1/2 δ^cd_ab  with the symmetric
    # derivative and δ^cd_ab = 1/2 (δ^c_a δ^d_b + δ^d_a δ^c_b).  In an even theory I^3PI_2(2) = I^2PI_2(2) (checked
    # in single_field.py), so that the 2PI action can be used.
    one = np.tensordot(np.eye(2, dtype=int), np.eye(2, dtype=int), 0)
    delta = (one.transpose(0, 2, 1, 3) + one.transpose(0, 2, 3, 1)) * mp.mpf(1) / 2
    GammaGG = tensor(C.Gamma, C.composites, C.composites)[PAIR][..., PAIR] / WEIGHT / WEIGHT[..., None, None]
    lhs, rhs = attach(GammaGG, G), (delta - I2GG) / 2
    for idx in product((0, 1), repeat=4):
        check(f"[{tag}] (B9) tensor form, a b c d = {name(idx)}", lhs[idx], rhs[idx])


odd, even = Theory(S_cubic, J=("0.1", "-0.2")), Theory(0, J=(0, 0))

print("=== Symmetric estimators (114), (115), (119) with the P_3 and P_6 index sums ===")
estimators(odd, "odd")
estimators(even, "even")

print("\n=== Composite tree expansion (70), (72), (77), (81) for psi = G^ab ===")
C_odd, C_even = odd.composite(order=5), even.composite(order=4)
tree_expansion(odd, C_odd, "odd")

print("\n=== Parquet equations (32), (33), (37) and Appendix B (B4), (B5), (B9) ===")
parquet_and_appendix_b(even, C_even, "even", even=True)
parquet_and_appendix_b(odd, C_odd, "odd", even=False)

check.finish()
