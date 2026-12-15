# Exact zero-dimensional checks of "Composite Fields and Tree Expansions: A Unified Framework for Renormalized Vertex Decompositions"  

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25253073.svg)](https://doi.org/10.5281/zenodo.25253073)

Code by Oleksandr Sulyma, accompanying the article by O. Sulyma and B. Schneider. Equation numbers refer to version 1 of the
manuscript, [arXiv:2608.06449v1](https://arxiv.org/abs/2608.06449v1).

This package verifies the main equations of the manuscript against exact numerics in zero-dimensional field
theories, where every correlation function is a finite-dimensional integral (bosons) or a finite Berezin
integral (fermions). Composite effective actions are constructed independently, by multivariate Legendre
transforms of truncated power series in the sources; no formula of the manuscript enters the reference values.
Every check in the package passes.

## Requirements and usage

Python 3.9 or later with `mpmath` and `numpy` (`pip install -r requirements.txt`). Run `bash run_all.sh` (below one minute in total; the outputs are
written to `logs/`) or any script individually, e.g. `python3 single_field.py`. Each script prints one line per check
(`OK`/`FAIL`, both sides and the deviation) and a final summary, and exits with status 1 if a check fails.

## Models

| Script | Theory | Arithmetic |
|---|---|---|
| `single_field.py` | one real field, S = m/2 φ² + g/6 φ³ + λ/24 φ⁴, with (g ≠ 0) and without cubic term | 40 digits |
| `two_fields.py` | two real fields with generic tensors S_ab, S_abc, S_abcd | 30 digits |
| `fermions.py` | two or three Grassmann flavours, S = f†_i h_ij f_j + ¼ u_ijkl f†_i f†_j f_k f_l, generic h and antisymmetrised u | double |
| `sbe_residual.py` | two-flavour Hubbard model with the composite fields of Sec. III A satisfying the cancellation conditions after Eq. (86) (four particle–hole components, one pairing pair) | double |
| `appendixC.py` | two Grassmann flavours with bilinear and trilinear composite fields | double |

Conventions follow the manuscript: W = −ln Z, Gⁿ = δⁿW/δJⁿ = (−1)^(n−1)⟨φ…φ⟩_c, Γ = W − J·φ̄, ζ = ±1,
G^m_(2)kl = (−1)^(m+k+l−1)⟨φ^m R^k Q^l⟩_c with R = ½S₄φφ and Q = δS_int/δφ − Σφ. Two-field checks use ordered index
sums and the symmetric derivative δG^ab/δG^cd = ½(δ^a_c δ^b_d + δ^a_d δ^b_c).

## Scripts

| Script | Equations | Checks |
|---|---|---|
| `single_field.py` | (2a), (21); estimators (114), (115), (118), (119) and the rule of Sec. IV B for n = 5 and the full n = 6 tree (theory with cubic term); Ω derivatives, (98) for n = 3–6, classes (104), (106), (109), (112), (113), core class n = 5; composite tree expansions (1), (70), (72), (76), (77), (81), (82) for ψ• = G², ψ• = (G², G³) and two Hubbard–Stratonovich choices; even theory (32), (33), (37), (38), note [76]; Appendix B: (B4)–(B6), (B7) (even theory), (B8) (0D form), I^2PI_2(2) = I^3PI_2(2)\|even, (B9), (B11), (B12), (B13), (28) | 119 |
| `two_fields.py` | tensor forms of (114), (115), (119) with the P₃ and P₆ index sums; (70), (72), (77), (81) for ψ• = G^ab, including the P₁₀ and P₁₅ terms; (32), (33), parquet (37) with ordered index sums; (B4), (B5); (B9) in tensor form | 117 |
| `fermions.py` | fermionic relation (11) with ζ = −1; SBE decomposition (63) for all index combinations; its ζ-signed general form (77); Schwinger–Dyson equations (67) and (68). For two flavours (at two truncation orders) and for three flavours with a generic interaction (36 nonzero vertex components; all channel terms of (63) individually nonzero) | 53 + 53 + 208 |
| `sbe_residual.py` | cancellation conditions after Eq. (86); leading orders of the residual vertex (−2u, no u² term); Eq. (87) to all orders for u = 0.01 … 3 (G^{i′j′k′}_ψ from the theory with sources fixed by (φ̄, ψ)) | 18 |
| `appendixC.py` | bilinear plus trilinear composites: the identity, Eq. (1), and the structure (C4)–(C5), i.e. that apart from S₀[φ̄] the composite action depends on φ̄ only through terms linear in ψ•; in particular the residual four-fermion vertex at fixed ψ• vanishes. The optional argument is the total degree of the truncation (default 5, which includes all vertices with up to five legs) | 9 |

## Remarks specific to zero dimensions

- **(B8):** in 0D all index assignments coincide, so the test fixes the normalisation of the symmetrised tensor
  equation, not its index structure.
- **(B9):** the tensor form (two fields) tests the index structure, in particular the contraction of the second
  index pair and the factor of the identity term.
- **Appendix C, choice of composites:** with two flavours the trilinears built from a complete particle–hole basis are linearly dependent
  in 0D. The construction is therefore realised with the two density bilinears, whose four nonzero trilinears
  n₀f₁, n₁f₀, n₀f†₁, n₁f†₀ are independent. The coupling χ₀⁻¹ = [[0, −u], [−u, 0]] reproduces δS_int/δf† term by
  term, including the vanishing coefficients of the identically zero composites n_i f_i, which is what the
  cancellation condition of Appendix C guarantees in general.
- **Appendix C, (C1):** the substitution is applied to the whole generating functional, including the
  Hubbard–Stratonovich term.
- **Grassmann weight:** the 0D Grassmann weight is not positive; the checks test algebraic identities, which hold
  irrespective of positivity.

## Infrastructure

The package `qft0d` computes the effective actions; it contains no formula of the manuscript.

| Module | Content |
|---|---|
| `series.py` | `Ring`, `Series`: truncated power series in named bosonic variables and Grassmann generators, with left derivatives, substitution, `exp`, `log` and the Berezin integral |
| `measure.py` | `Measure`, `GrassmannIntegral`: W = −ln ∫ exp(−S − source term) as a series in the sources, by numerical integration of all moments (real fields) or exact Berezin integration |
| `legendre.py` | `legendre`, `change_variables`, `solve`: Legendre transform, change of composite variables and stationary lines, all by the same inversion of power series, for any mix of bosonic and Grassmann variables |
| `action.py` | `generating_functional`, `effective_action`: W[J_a, J_•] and Γ[φ̄, φ̄^•] for given composite fields φ^•[φ] and Hubbard–Stratonovich term ½ J_• χ₀^•• J_• |

```python
import mpmath as mp
from qft0d import Ring, Measure, generating_functional, effective_action

phi = Ring("phi")["phi"]
theory = Measure(phi**2 / 2 + mp.mpf("0.7") * phi**3 / 6 + mp.mpf("1.2") * phi**4 / 24)
W = generating_functional(theory, order=5, composites={"(2)": phi**2}, at={"J_phi": mp.mpf("0.15")})
Gamma = effective_action(W)          # Γ[φ̄, φ̄^(2)] with φ̄^(2) = <φ²>, expanded around Gamma.ring.point
Gamma.d("phi", "phi", "(2)")         # δ³Γ/δφ̄²δφ̄^(2)
```

Composite fields φ^•, their sources J_•, averages φ̄^• and the variables ψ^• of the effective action are labelled by the
bullet index as in the manuscript: • = ((2), …, (n)) for the nPI effective action, where ψ^• = G^•, and • = ph, pp, ppb
(for pp with a bar) for the SBE decomposition, where ψ^• = φ̄^•. In the code the source J_• is named `"J_(2)"`, `"J_ph"`, …,
the average φ̄^• by its index alone, and G², G³ are named `"G2"`, `"G3"`.

`common.py` is shared by the check scripts: the comparison of both sides of an equation, tensors of derivatives, and the
ingredients χ^••, I_{ab…•} and ψ^•(φ̄) of the composite tree expansion. The response δψ^•/δφ̄ that enters I_{ab…•}
is calculated from W alone (δ/δφ̄ = G⁻¹ δ/δJ), so that the tree expansion is tested independently of Eq. (70), and (70) itself
is checked against this response.

## Citation and license

Please cite the archived version of the code together with the article (metadata in `CITATION.cff`). Version 1.0.0 has the
DOI [10.5281/zenodo.25253074](https://doi.org/10.5281/zenodo.25253074); the badge above always leads to the latest version. The code is released
under the MIT license (see `LICENSE`).

## Provenance

The code was written with the assistance of Claude (Anthropic, Opus 5.5), November–December 2026. The author reviewed, ran and validated the code and takes full responsibility for it.
