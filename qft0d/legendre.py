"""Inversion of power series: Legendre transform, change of variables, implicit functions.  All of them work for
any mix of bosonic and Grassmann variables."""
import numpy as np


def inverse(A):
    """Inverse of a small matrix of numbers (float or mpf) by Gauss-Jordan elimination."""
    n = len(A)
    M = [list(row) + [int(i == j) for j in range(n)] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        M[c] = [x / M[c][c] for x in M[c]]
        for r in range(n):
            if r != c:
                M[r] = [x - M[r][c] * y for x, y in zip(M[r], M[c])]
    return np.array([row[n:] for row in M])


def _invert(f, unknowns, y, ring):
    """Solve  f_a(x) - f_a(0) = y_a  for the variables [unknowns] as series in [ring].

    With f = f(0) + A x + N(x) this is the fixed point of x <- A⁻¹ (y - N(x)); each pass fixes one more degree."""
    R = f[0].ring
    A = [[fa.d(v) for v in unknowns] for fa in f]
    N = [fa - fa.const - sum(R[v] * a for v, a in zip(unknowns, row)) for fa, row in zip(f, A)]
    Ainv = inverse(A)
    x = [ring.const(0) for _ in y]
    for _ in range(R.order + sum(g in R.uncounted for g in R.fermions)):
        image = dict(zip(unknowns, x))
        r = [ya - Na.subs(image, ring) for ya, Na in zip(y, N)]
        x = [sum(rb * a for rb, a in zip(r, row)) for row in Ainv]
    return dict(zip(unknowns, x))


def _exchange(new):
    """Trade variables for new ones, {old: (name, definition in terms of the old variables)}.
    Returns the new ring and the old variables (deviations) as series in it."""
    names, f = zip(*new.values())
    ring = f[0].ring.derived(rename=dict(zip(new, names)), point={n: fa.const for n, fa in zip(names, f)})
    return ring, _invert(f, list(new), [ring[n] for n in names], ring)


def legendre(W, conjugate):
    """Γ = W - Σ_a J_a X_a  with  X_a = ∂W/∂J_a  (left derivative), as a series in the X_a around their values at
    the expansion point of W.  [conjugate] = {source: name of its conjugate field}; other variables of W are
    spectators."""
    ring, J = _exchange({s: (field, W.diff(s)) for s, field in conjugate.items()})
    return W.subs(J, ring) - sum((J[s] + W.ring.point.get(s, 0)) * ring.absolute(field)
                                 for s, field in conjugate.items())


def change_variables(F, new):
    """F as a function of new variables, {old name: (new name, definition)}, where the definition is a series in
    the *absolute* old variables, e.g. {"(2)": ("G2", phi**2 - phi2)} with phi, phi2 the variables "phi", "(2)" from F.ring.absolute."""
    ring, old = _exchange(new)
    return F.subs(old, ring)


def solve(equations, unknowns):
    """Solve f_k = 0 (satisfied at the expansion point) for [unknowns] as series in the remaining variables."""
    R = equations[0].ring
    return _invert(equations, unknowns, [R.const(0) for _ in unknowns], R)
