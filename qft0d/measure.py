"""Integrating out the fields:  W = -ln ∫ exp(-S - source term),  as a power series in the sources.

Real fields: numerical integration of all moments.  Grassmann fields: exact Berezin integral.
"""
import numpy as np
import mpmath as mp
from .series import Ring, Series, exp, log, berezin


class Measure:
    """The measure exp(-S(φ)) dⁿφ for real fields; the action S is a polynomial in a ring of the fields."""

    def __init__(self, action):
        self.S, self.fields = action, action.ring.bosons

    def source_ring(self, field_sources, composite_sources, order):
        """Ring of the sources (truncated at [order]) and the fields (exact polynomials)."""
        return Ring([*field_sources, *composite_sources, *self.fields], order=order, uncounted=self.fields)

    def _action(self, grid):
        """S on the product grid (Σ_e S_e x^e, one axis at a time)."""
        degree = max(max(e) for e, _ in self.S.c)
        S = np.full((degree + 1,) * len(self.fields), mp.mpf(0))
        for (e, _), v in self.S.c.items():
            S[e] = v
        for _ in self.fields:
            S = np.tensordot(S, np.array([[x ** k for x in grid] for k in range(degree + 1)]), (0, 0))
        return S

    def moments(self, kmax):
        """Z = ∫ exp(-S) and the array of moments ⟨φ_1^k1 φ_2^k2 ...⟩, 0 <= k_i <= kmax.

        The trapezoidal rule converges exponentially in 1/h for these integrands (Trefethen & Weideman,
        SIAM Rev. 56 (2014) 385), i.e. halving the step squares the error: once the change is below the square
        root of the working precision, the finer result is accurate to working precision."""
        n, L = len(self.fields), 30
        S = self._action([mp.mpf(x) for x in range(-L, L + 1)])   # coarse scan: where is exp(-S) negligible?
        cut = S.min() + mp.mp.dps * mp.log(10) + 40 + 3 * kmax
        live = np.argwhere(S < cut) - L
        lo, hi = int(live.min()) - 2, int(live.max()) + 2
        if lo <= -L or hi >= L:
            raise ValueError("Measure.moments: the weight is not negligible at the boundary of the scanned box")

        def estimate(steps):
            grid = [lo + mp.mpf(i) / steps for i in range((hi - lo) * steps + 1)]
            S = self._action(grid)
            weight = np.array([mp.exp(-x) if x < cut else mp.mpf(0) for x in S.flat]).reshape(S.shape)
            powers = np.array([[x ** k for k in range(kmax + 1)] for x in grid])
            mom, scale = weight, weight
            for _ in range(n):
                mom, scale = np.tensordot(mom, powers, (0, 0)), np.tensordot(scale, abs(powers), (0, 0))
            return mom / mp.mpf(steps) ** n, scale / mp.mpf(steps) ** n

        steps, (old, _) = 4, estimate(4)
        while True:
            steps *= 2
            new, scale = estimate(steps)
            if (abs(new - old) <= 64 * mp.sqrt(mp.eps) * scale).all():
                Z = new[(0,) * n]
                return Z, new / Z
            old = new

    def W(self, source_term, at=None):
        """W = -ln ∫ dφ exp(-S - source_term) as a series in the sources around the values [at].  The source
        term, e.g. J_1 φ + J_(2) φ² + ½ χ0 J_(2)², is an element of a [source_ring]."""
        R, at = source_term.ring, at or {}
        source_term = source_term.subs({s: R[s] + x for s, x in at.items()})
        background = Series(R, {k: v for k, v in source_term.c.items() if R.degree(k) == 0})
        fluctuation = exp(background - source_term)
        field_powers = lambda e: tuple(e[R._b[f]] for f in self.fields)
        kmax = max(max(field_powers(e)) for e, _ in fluctuation.c)
        Z, mom = Measure(self.S + background.to(self.S.ring)).moments(kmax)
        average = {}                                             # ⟨...⟩: replace the fields by their moments
        for (e, g), v in fluctuation.c.items():
            k = (e[:-len(self.fields)], g)
            average[k] = average.get(k, 0) + v * mom[field_powers(e)]
        return -log(Series(R.derived(drop=self.fields, point=at), average)) - mp.log(Z)

    def source_for_mean(self, mean):
        """The source J of a single field with ⟨φ⟩_J = mean (Newton's method; d⟨φ⟩/dJ = -⟨φφ⟩_c)."""
        J, step, phi = mp.mpf(0), 1, self.S.ring[self.fields[0]]
        while abs(step) > mp.eps * 2 ** 10:
            _, m = Measure(self.S + J * phi).moments(2)
            step = (m[1] - mean) / (m[2] - m[1] ** 2)
            J += step
        return J


class GrassmannIntegral:
    """The same for Grassmann fields.  The Berezin integral is not a measure but a linear functional, the coefficient of
    the product of all fields (∫ dθ θ = 1).  W is normalised to W = 0 at vanishing sources, so that the normalisation of
    the integral drops out (Z need not be positive)."""

    def __init__(self, action):
        self.S, self.fields = action, action.ring.fermions

    def source_ring(self, field_sources, composite_sources, order, count_grassmann=False):
        """Bosonic sources are truncated at [order]; with [count_grassmann] the total degree in all sources is."""
        uncounted = self.fields if count_grassmann else [*self.fields, *field_sources]
        return Ring(composite_sources, [*self.fields, *field_sources], order, uncounted, numbers=self.S.ring.numbers)

    def W(self, source_term, at=None):
        Z = berezin(exp(-(self.S.to(source_term.ring) + source_term)), self.fields)
        return -log(Z / Z.const)
