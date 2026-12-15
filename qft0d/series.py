"""Truncated power series in named bosonic variables and Grassmann generators.

They are the elements of the supercommutative ring
    R[x1, ..., xn] ⊗ Λ(θ1, ..., θm) / (terms of degree > order),
i.e. polynomials in commuting x and anticommuting θ with real coefficients.  The terms above the order form an ideal, so
that dropping them is consistent with addition and multiplication.

A monomial  x1^e1 x2^e2 ... θa θb ...  has degree  Σ e_i + #θ,  counting only the *counted* variables of the
ring; terms above the order of the ring are dropped.  Fields that are still to be integrated out are uncounted,
so that a ring of sources and fields holds exact polynomials in the fields.  Grassmann generators are uncounted
by default (they are nilpotent anyway).

The bosonic variables are deviations from the expansion point of the ring, and every derivative is taken there.
"""
import math
from functools import lru_cache
import mpmath as mp


def _names(s):
    return tuple(s.split()) if isinstance(s, str) else tuple(s)


def _bits(g):
    return bin(g).count("1")


@lru_cache(maxsize=None)
def _merge_sign(a, b):
    """Sign in θ_A θ_B = ± θ_{A∪B} for generator sets given as bit masks (0 if they overlap)."""
    if a & b:
        return 0
    inversions, a = 0, a >> 1
    while a:
        inversions += _bits(a & b)
        a >>= 1
    return -1 if inversions & 1 else 1


class Ring:
    """Variables, truncation order, expansion point, and number type (mpf or float) of the coefficients."""

    def __init__(self, bosons=(), fermions=(), order=None, uncounted=None, point=None, numbers=mp.mpf):
        self.bosons, self.fermions = _names(bosons), _names(fermions)
        names = self.bosons + self.fermions
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate variable names in {names}")
        self.order, self.numbers = order, numbers
        self.uncounted = frozenset(self.fermions if uncounted is None else _names(uncounted))
        self.point = {b: numbers((point or {}).get(b, 0)) for b in self.bosons}
        self.one = ((0,) * len(self.bosons), 0)                  # key of the constant term
        self._b = {b: i for i, b in enumerate(self.bosons)}
        self._f = {f: 1 << i for i, f in enumerate(self.fermions)}
        self._counted_b = [i for i, b in enumerate(self.bosons) if b not in self.uncounted]
        self._counted_f = sum(bit for f, bit in self._f.items() if f not in self.uncounted)

    def __eq__(self, other):
        return isinstance(other, Ring) and vars(self) == vars(other)

    def __repr__(self):
        return f"Ring({' '.join(self.bosons)!r}, {' '.join(self.fermions)!r}, order={self.order}, point={self.point})"

    def degree(self, key):
        e, g = key
        return sum(e[i] for i in self._counted_b) + _bits(g & self._counted_f)

    def const(self, a):
        return Series(self, {self.one: self.numbers(a)})

    def __getitem__(self, name):
        """The variable [name] (for a boson: its deviation from the expansion point)."""
        e, g = self.one
        if name in self._b:
            key = (tuple(int(b == name) for b in self.bosons), g)
        else:
            key = (e, self._f[name])
        return Series(self, {key: self.numbers(1)})

    def absolute(self, name):
        """The variable itself: expansion point + deviation."""
        return self[name] + self.point.get(name, 0)

    def derived(self, drop=(), rename=None, point=None):
        """The ring with some variables dropped or renamed; [point] overrides the expansion point."""
        new = {n: (rename or {}).get(n, n) for n in self.bosons + self.fermions if n not in drop}
        pick = lambda names: [new[n] for n in names if n in new]
        pt = {new[b]: x for b, x in self.point.items() if b in new}
        return Ring(pick(self.bosons), pick(self.fermions), self.order, pick(self.uncounted),
                    {**pt, **(point or {})}, self.numbers)


class Series:
    __slots__ = ("ring", "c")
    __array_ufunc__ = None                                       # let numpy scalars defer to __rmul__ etc.

    def __init__(self, ring, c):
        self.ring, self.c = ring, {k: v for k, v in c.items() if v != 0}

    # ---------------------------------------------------------------- arithmetic
    def _lift(self, x):
        if not isinstance(x, Series):
            return self.ring.const(x)
        if x.ring is not self.ring and x.ring != self.ring:
            raise ValueError(f"series from different rings:\n  {self.ring}\n  {x.ring}")
        return x

    def __add__(self, other):
        c = dict(self.c)
        for k, v in self._lift(other).c.items():
            c[k] = c.get(k, 0) + v
        return Series(self.ring, c)

    __radd__ = __add__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        if not isinstance(other, Series):
            return Series(self.ring, {k: v * other for k, v in self.c.items()})
        R = self.ring
        order = math.inf if R.order is None else R.order
        right = [(*k, R.degree(k), v) for k, v in self._lift(other).c.items()]
        c = {}
        for (e1, g1), v1 in self.c.items():
            room = order - R.degree((e1, g1))
            for e2, g2, d2, v2 in right:
                if d2 <= room and not g1 & g2:
                    k = (tuple([a + b for a, b in zip(e1, e2)]), g1 | g2)
                    c[k] = c.get(k, 0) + (v1 * v2 if _merge_sign(g1, g2) > 0 else -v1 * v2)
        return Series(R, c)

    __rmul__ = __mul__                                           # only reached for numbers

    def __truediv__(self, a):
        return Series(self.ring, {k: v / a for k, v in self.c.items()})

    def __pow__(self, n):
        r = self.ring.const(1)
        for _ in range(n):
            r = r * self
        return r

    def __repr__(self):
        R = self.ring
        mono = lambda e, g: "*".join([f"{b}^{n}" for b, n in zip(R.bosons, e) if n]
                                     + [f for f, bit in R._f.items() if g & bit]) or "1"
        terms = sorted(self.c.items(), key=lambda kv: R.degree(kv[0]))
        return "Series(" + " + ".join(f"{mp.nstr(v, 8)}*{mono(*k)}" for k, v in terms) + ")"

    # ---------------------------------------------------------------- derivatives
    @property
    def const(self):
        return self.c.get(self.ring.one, self.ring.numbers(0))

    def _diff1(self, name):
        R = self.ring
        if name in R._b:
            i = R._b[name]
            return Series(R, {(e[:i] + (e[i] - 1,) + e[i + 1:], g): v * e[i] for (e, g), v in self.c.items() if e[i]})
        bit = R._f[name]                                         # left derivative: move θ to the front
        return Series(R, {(e, g ^ bit): v * _merge_sign(bit, g ^ bit) for (e, g), v in self.c.items() if g & bit})

    def diff(self, *names, **powers):
        """∂_{n1} ∂_{n2} ... ∂_{nk} of the series.  The rightmost derivative acts first; Grassmann derivatives
        are left derivatives.  Repeated derivatives may be given as keywords, e.g. phi=4."""
        x = self
        for n in reversed(names + tuple(n for n, k in powers.items() for _ in range(k))):
            x = x._diff1(n)
        return x

    def d(self, *names, **powers):
        """The derivative [diff] at the expansion point (a number)."""
        return self.diff(*names, **powers).const

    # ---------------------------------------------------------------- substitution
    def subs(self, mapping, ring=None):
        """Replace variables by series of the target ring (default: the own ring) or by numbers.  Variables not
        in [mapping] go to the variable of the same name."""
        R, T = self.ring, ring or self.ring
        powers = {}

        def power(name, n):
            if name not in powers:
                x = mapping[name] if name in mapping else T[name]
                powers[name] = [T.const(1), x if isinstance(x, Series) else T.const(x)]
            p = powers[name]
            while len(p) <= n:
                p.append(p[-1] * p[1])
            return p[n]

        c = {}
        for (e, g), v in self.c.items():
            term = T.const(v)
            for name, n in zip(R.bosons, e):
                if n:
                    term = term * power(name, n)
            for name, bit in R._f.items():
                if g & bit:
                    term = term * power(name, 1)
            for k, x in term.c.items():
                c[k] = c.get(k, 0) + x
        return Series(T, c)

    def to(self, ring):
        """The same series in another ring (variables matched by name)."""
        return self.subs({}, ring)


def _powers(u):
    """u, u², u³, ... for a series without constant term, until the truncation annihilates it."""
    p, n_max = u, (u.ring.order or 0) + len(u.ring.fermions)
    for n in range(1, n_max + 2):
        if not p.c:
            return
        yield n, p
        p = p * u
    raise ValueError("exp/log: the argument is not nilpotent (does it contain an uncounted bosonic field?)")


def exp(x):
    c = x.const
    res = x.ring.const(1)
    for n, p in _powers(x - c):
        res = res + p / math.factorial(n)
    return res * x.ring.numbers(mp.exp(c))


def log(x):
    c = x.const
    res = x.ring.const(mp.log(c))
    for n, p in _powers(x / c - 1):
        res = res + p * (-1) ** (n + 1) / n
    return res


def berezin(x, fields):
    """∫ dθ: the coefficient c in  x = θ_1 θ_2 ... θ_n c + ...  (fields in the given order), as a series in the
    ring without these generators."""
    return x.diff(*reversed(fields)).to(x.ring.derived(drop=fields))
