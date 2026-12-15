"""Exact effective actions of zero-dimensional field theories (bosons and Grassmann fields)."""
from .series import Ring, Series, exp, log, berezin
from .measure import Measure, GrassmannIntegral
from .legendre import legendre, change_variables, solve, inverse
from .action import generating_functional, effective_action
