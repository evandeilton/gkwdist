# Expected Fisher Information Matrix of the Generalized Kumaraswamy (GKw) Distribution

Computes the \\n\\-scaled expected Fisher information matrix for the
five-parameter Generalized Kumaraswamy (GKw) distribution evaluated at
`par = c(alpha, beta, gamma, delta, lambda)`.

## Usage

``` r
figkw(par, n = 1)
```

## Arguments

- par:

  Numeric vector of length 5 containing the distribution parameters in
  the order `c(alpha, beta, gamma, delta, lambda)`, with `alpha > 0`,
  `beta > 0`, `gamma > 0`, `delta >= 0`, and `lambda > 0`.

- n:

  Single positive finite number giving the sample size multiplier
  (default `1`).

## Value

A symmetric unnamed \\5 \times 5\\ numeric matrix representing the
expected Fisher information \\I_n(\theta) = n\\I_1(\theta)\\ for
\\\theta = (\alpha, \beta, \gamma, \delta, \lambda)\\. Returns a \\5
\times 5\\ matrix of `NaN` with a warning if `par` contains invalid
parameter values.

## Details

The per-observation expected Fisher information matrix is
\$\$I_1(\theta) = \mathbb{E}\bigl\[-\nabla^2 \log f(X; \theta)\bigr\] =
\mathbb{E}\bigl\[\nabla \log f(X; \theta)\\\nabla \log f(X;
\theta)^\top\bigr\].\$\$ It matches the sign convention of
[`hsgkw`](https://evandeilton.github.io/gkwdist/reference/hsgkw.md)
(observed information), so that `solve(figkw(par, n))` gives the
asymptotic covariance matrix of the maximum likelihood estimator for a
sample of size `n`.

Because the GKw score has no general closed-form expectation with
respect to \\\alpha\\ and \\\beta\\, `figkw()` evaluates the
quantile-space outer-product integral \$\$I_1(\theta) = \int_0^1
s\bigl(\theta; Q(u)\bigr)\\s\bigl(\theta; Q(u)\bigr)^\top\\du\$\$
directly in log space using progressive nested tanh-sinh quadrature
(with an adaptive 15-point Gauss-Kronrod fallback), guaranteeing exact
symmetry and positive semidefiniteness.

Although \\I_1(\theta)\\ is finite and positive semidefinite across the
entire parameter space, the five-parameter GKw model becomes locally
non-identifiable (rank-deficient \\I_1(\theta)\\) on the boundary
\\\delta = 0\\, on \\\beta = 1\\, and on \\\gamma = \lambda = 1\\.

## See also

[`llgkw`](https://evandeilton.github.io/gkwdist/reference/llgkw.md),
[`grgkw`](https://evandeilton.github.io/gkwdist/reference/grgkw.md),
[`hsgkw`](https://evandeilton.github.io/gkwdist/reference/hsgkw.md),
[`fibkw`](https://evandeilton.github.io/gkwdist/reference/fibkw.md),
[`fikkw`](https://evandeilton.github.io/gkwdist/reference/fikkw.md),
[`fiekw`](https://evandeilton.github.io/gkwdist/reference/fiekw.md),
[`fimc`](https://evandeilton.github.io/gkwdist/reference/fimc.md),
[`fikw`](https://evandeilton.github.io/gkwdist/reference/fikw.md),
[`fibeta`](https://evandeilton.github.io/gkwdist/reference/fibeta.md)

Other Fisher information functions:
[`fibeta()`](https://evandeilton.github.io/gkwdist/reference/fibeta.md),
[`fibkw()`](https://evandeilton.github.io/gkwdist/reference/fibkw.md),
[`fiekw()`](https://evandeilton.github.io/gkwdist/reference/fiekw.md),
[`fikkw()`](https://evandeilton.github.io/gkwdist/reference/fikkw.md),
[`fikw()`](https://evandeilton.github.io/gkwdist/reference/fikw.md),
[`fimc()`](https://evandeilton.github.io/gkwdist/reference/fimc.md)

## Examples

``` r
par <- c(alpha = 2, beta = 3, gamma = 1.5, delta = 0.5, lambda = 1.2)

## Per-observation expected Fisher information
I1 <- figkw(par)
isSymmetric(I1)
#> [1] TRUE
eigen(I1, symmetric = TRUE, only.values = TRUE)$values
#> [1] 3.083655e+00 2.462514e-01 2.936925e-03 8.668789e-06 6.388397e-08

## Asymptotic standard errors for n = 500
sqrt(diag(solve(figkw(par, n = 500))))
#> [1]  35.89568 144.63493  40.39779  69.41182  53.66951
```
