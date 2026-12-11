# Expected Fisher Information Matrix of the Kumaraswamy-Kumaraswamy (KKw) Distribution

Computes the \\n\\-scaled expected Fisher information matrix for the
four-parameter Kumaraswamy-Kumaraswamy (KKw) distribution evaluated at
`par = c(alpha, beta, delta, lambda)`.

## Usage

``` r
fikkw(par, n = 1)
```

## Arguments

- par:

  Numeric vector of length 4 containing the distribution parameters in
  the order `c(alpha, beta, delta, lambda)`, with `alpha > 0`,
  `beta > 0`, `delta >= 0`, and `lambda > 0`.

- n:

  Single positive finite number giving the sample size multiplier
  (default `1`).

## Value

A symmetric unnamed \\4 \times 4\\ numeric matrix representing the
expected Fisher information \\I_n(\theta) = n\\I_1(\theta)\\ for
\\\theta = (\alpha, \beta, \delta, \lambda)\\. Returns a \\4 \times 4\\
matrix of `NaN` with a warning if `par` contains invalid parameter
values.

## Details

Evaluates \\I_1(\theta) = \int_0^1 s(\theta; Q(u))\\s(\theta;
Q(u))^\top\\du\\ directly in log space via progressive nested tanh-sinh
quadrature (with an adaptive 15-point Gauss-Kronrod fallback), matching
the sign convention of
[`hskkw`](https://evandeilton.github.io/gkwdist/reference/hskkw.md).

Note that \\I_1(\theta)\\ is finite and positive semidefinite everywhere
on the parameter space, but becomes rank-deficient on the
non-identifiable manifolds \\\beta = 1\\ and \\\lambda = 1\\.

## See also

[`llkkw`](https://evandeilton.github.io/gkwdist/reference/llkkw.md),
[`grkkw`](https://evandeilton.github.io/gkwdist/reference/grkkw.md),
[`hskkw`](https://evandeilton.github.io/gkwdist/reference/hskkw.md),
[`figkw`](https://evandeilton.github.io/gkwdist/reference/figkw.md),
[`fibkw`](https://evandeilton.github.io/gkwdist/reference/fibkw.md),
[`fiekw`](https://evandeilton.github.io/gkwdist/reference/fiekw.md),
[`fimc`](https://evandeilton.github.io/gkwdist/reference/fimc.md),
[`fikw`](https://evandeilton.github.io/gkwdist/reference/fikw.md),
[`fibeta`](https://evandeilton.github.io/gkwdist/reference/fibeta.md)

Other Fisher information functions:
[`fibeta()`](https://evandeilton.github.io/gkwdist/reference/fibeta.md),
[`fibkw()`](https://evandeilton.github.io/gkwdist/reference/fibkw.md),
[`fiekw()`](https://evandeilton.github.io/gkwdist/reference/fiekw.md),
[`figkw()`](https://evandeilton.github.io/gkwdist/reference/figkw.md),
[`fikw()`](https://evandeilton.github.io/gkwdist/reference/fikw.md),
[`fimc()`](https://evandeilton.github.io/gkwdist/reference/fimc.md)

## Examples

``` r
par <- c(alpha = 2, beta = 3, delta = 0.5, lambda = 1.2)
I1 <- fikkw(par)
isSymmetric(I1)
#> [1] TRUE
sqrt(diag(solve(fikkw(par, n = 500))))
#> [1]  13.610702 122.091482  59.493678   8.085374
```
