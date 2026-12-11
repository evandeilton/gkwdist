# Expected Fisher Information Matrix of the Exponentiated Kumaraswamy (EKw) Distribution

Computes the \\n\\-scaled expected Fisher information matrix for the
three-parameter Exponentiated Kumaraswamy (EKw) distribution evaluated
at `par = c(alpha, beta, lambda)`.

## Usage

``` r
fiekw(par, n = 1)
```

## Arguments

- par:

  Numeric vector of length 3 containing the distribution parameters in
  the order `c(alpha, beta, lambda)`, with `alpha > 0`, `beta > 0`, and
  `lambda > 0`.

- n:

  Single positive finite number giving the sample size multiplier
  (default `1`).

## Value

A symmetric unnamed \\3 \times 3\\ numeric matrix representing the
expected Fisher information \\I_n(\theta) = n\\I_1(\theta)\\ for
\\\theta = (\alpha, \beta, \lambda)\\. Returns a \\3 \times 3\\ matrix
of `NaN` with a warning if `par` contains invalid parameter values.

## Details

Evaluates \\I_1(\theta) = \int_0^1 s(\theta; Q(u))\\s(\theta;
Q(u))^\top\\du\\ directly in log space via progressive nested tanh-sinh
quadrature (with an adaptive 15-point Gauss-Kronrod fallback), matching
the sign convention of
[`hsekw`](https://evandeilton.github.io/gkwdist/reference/hsekw.md).

Note that when \\\beta = 1\\, the EKw density depends on \\(\alpha,
\lambda)\\ only through \\\alpha\lambda\\, so \\I_1(\theta)\\ is finite
and positive semidefinite but rank-deficient.

## See also

[`llekw`](https://evandeilton.github.io/gkwdist/reference/llekw.md),
[`grekw`](https://evandeilton.github.io/gkwdist/reference/grekw.md),
[`hsekw`](https://evandeilton.github.io/gkwdist/reference/hsekw.md),
[`figkw`](https://evandeilton.github.io/gkwdist/reference/figkw.md),
[`fibkw`](https://evandeilton.github.io/gkwdist/reference/fibkw.md),
[`fikkw`](https://evandeilton.github.io/gkwdist/reference/fikkw.md),
[`fimc`](https://evandeilton.github.io/gkwdist/reference/fimc.md),
[`fikw`](https://evandeilton.github.io/gkwdist/reference/fikw.md),
[`fibeta`](https://evandeilton.github.io/gkwdist/reference/fibeta.md)

Other Fisher information functions:
[`fibeta()`](https://evandeilton.github.io/gkwdist/reference/fibeta.md),
[`fibkw()`](https://evandeilton.github.io/gkwdist/reference/fibkw.md),
[`figkw()`](https://evandeilton.github.io/gkwdist/reference/figkw.md),
[`fikkw()`](https://evandeilton.github.io/gkwdist/reference/fikkw.md),
[`fikw()`](https://evandeilton.github.io/gkwdist/reference/fikw.md),
[`fimc()`](https://evandeilton.github.io/gkwdist/reference/fimc.md)

## Examples

``` r
par <- c(alpha = 2, beta = 3, lambda = 1.5)
I1 <- fiekw(par)
isSymmetric(I1)
#> [1] TRUE
sqrt(diag(solve(fiekw(par, n = 500))))
#> [1] 0.7120913 0.4532096 0.7121662
```
