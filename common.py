"""Shared by the check scripts: reporting, tensors of derivatives, and the composite tree expansion."""
import sys
from functools import cached_property
from itertools import product
import numpy as np
import mpmath as mp
from qft0d import inverse, solve


class Checker:
    """Compares both sides of an equation, prints one line per check, and keeps the count."""

    def __init__(self, tol):
        self.tol, self.count, self.failed = tol, 0, []

    def __call__(self, label, lhs, rhs, tol=None, floor=1):
        """Deviation relative to the larger side, or to [floor] if both sides are smaller than that."""
        err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), floor)
        ok = bool(err < (tol or self.tol))
        self.count += 1
        if not ok:
            self.failed.append(label)
        num = lambda x: f"{mp.nstr(mp.mpf(x), 13):>20s}"
        print(f"{'OK  ' if ok else 'FAIL'} {label:72s} {num(lhs)} {num(rhs)}  err={mp.nstr(mp.mpf(err), 2)}", flush=True)

    def finish(self):
        """Print the summary and exit, with status 1 if any check failed."""
        print(f"\n{self.count} checks, {len(self.failed)} failed")
        for label in self.failed:
            print("  FAILED:", label)
        sys.exit(bool(self.failed))


def tensor(F, *axes):
    """Array of derivatives ∂_a ∂_b ... F at the expansion point.  Each axis is a list of variable names, or a
    single name for a fixed index."""
    names = product(*[[a] if isinstance(a, str) else a for a in axes])
    return np.array([F.d(*n) for n in names]).reshape([len(a) for a in axes if not isinstance(a, str)])[()]


class Composite:
    """Composite effective action Γ[φ̄, ψ^•] with the ingredients of its tree expansion (Sec. III B):

    chi        composite propagator χ^•• = -(δ²Γ/δψ^•δψ^•)⁻¹
    response   δψ^•/δφ̄^a, calculated from W alone by the chain rule δ/δφ̄^a = (G⁻¹)_ab δ/δJ_b.  Eq. (70), which expresses
               it by Γ and χ, is not used here but checked against it.
    I          generating series of the vertices I_{ab...•}: Γ with ψ^• shifted by its linear response,
               ψ^• -> ψ^• + φ̄^a δψ^•/δφ̄^a, so that each ∂/∂φ̄^a acts as δ/δφ̄^a + (δψ^•/δφ̄^a) δ/δψ^•
    line       the stationary solution ψ^•(φ̄) of δΓ/δψ^• = 0

    [psi] = {name of ψ^•: sources J whose derivatives of W give it}, e.g. {"G2": ("J_phi", "J_phi")} for G² = δ²W/δJδJ,
    or {"ph": ("J_ph",)} for ψ^ph = φ̄^ph = δW/δJ_ph."""

    def __init__(self, Gamma, W, fields, psi):
        self.Gamma, self.composites, R, J = Gamma, list(psi), Gamma.ring, ["J_" + a for a in fields]
        self.chi = -inverse(tensor(Gamma, self.composites, self.composites))
        dpsi_dJ = np.array([[W.d(j, *sources) for sources in psi.values()] for j in J])
        self.response = inverse(tensor(W, J, J)) @ dpsi_dJ
        self.I = Gamma.subs({c: R[c] + sum(R[a] * x for a, x in zip(fields, self.response[:, i]))
                             for i, c in enumerate(self.composites)})

    @cached_property
    def line(self):
        return solve([self.Gamma.diff(c) for c in self.composites], self.composites)
