# Expected Fisher Information Matrix of the Beta-Kumaraswamy (BKw) Distribution

Computes the \\n\\-scaled expected Fisher information matrix for the
four-parameter Beta-Kumaraswamy (BKw) distribution evaluated at
`par = c(alpha, beta, gamma, delta)`.

## Usage

``` r
fibkw(par, n = 1)
```

## Arguments

- par:

  Numeric vector of length 4 containing the distribution parameters in
  the order `c(alpha, beta, gamma, delta)`, with `alpha > 0`,
  `beta > 0`, `gamma > 0`, and `delta >= 0`.

- n:

  Single positive finite number giving the sample size multiplier
  (default `1`).

## Value

A symmetric unnamed \\4 \times 4\\ numeric matrix representing the
expected Fisher information \\I_n(\theta) = n\\I_1(\theta)\\ for
\\\theta = (\alpha, \beta, \gamma, \delta)\\. Returns a \\4 \times 4\\
matrix of `NaN` with a warning if `par` contains invalid parameter
values.

## Details

Evaluates \\I_1(\theta) = \int_0^1 s(\theta; Q(u))\\s(\theta;
Q(u))^\top\\du\\ directly in log space via progressive nested tanh-sinh
quadrature (with an adaptive 15-point Gauss-Kronrod fallback), matching
the sign convention of
[`hsbkw`](https://evandeilton.github.io/gkwdist/reference/hsbkw.md).

Note that when \\\gamma = 1\\, the BKw density depends on \\(\beta,
\delta)\\ only through \\\beta(\delta + 1)\\, so \\I_1(\theta)\\ is
finite and positive semidefinite but rank-deficient.

## See also

[`llbkw`](https://evandeilton.github.io/gkwdist/reference/llbkw.md),
[`grbkw`](https://evandeilton.github.io/gkwdist/reference/grbkw.md),
[`hsbkw`](https://evandeilton.github.io/gkwdist/reference/hsbkw.md),
[`figkw`](https://evandeilton.github.io/gkwdist/reference/figkw.md),
[`fikkw`](https://evandeilton.github.io/gkwdist/reference/fikkw.md),
[`fiekw`](https://evandeilton.github.io/gkwdist/reference/fiekw.md),
[`fimc`](https://evandeilton.github.io/gkwdist/reference/fimc.md),
[`fikw`](https://evandeilton.github.io/gkwdist/reference/fikw.md),
[`fibeta`](https://evandeilton.github.io/gkwdist/reference/fibeta.md)

Other Fisher information functions:
[`fibeta()`](https://evandeilton.github.io/gkwdist/reference/fibeta.md),
[`fiekw()`](https://evandeilton.github.io/gkwdist/reference/fiekw.md),
[`figkw()`](https://evandeilton.github.io/gkwdist/reference/figkw.md),
[`fikkw()`](https://evandeilton.github.io/gkwdist/reference/fikkw.md),
[`fikw()`](https://evandeilton.github.io/gkwdist/reference/fikw.md),
[`fimc()`](https://evandeilton.github.io/gkwdist/reference/fimc.md)

## Examples

``` r
par <- c(alpha = 2, beta = 3, gamma = 1.5, delta = 0.5)
I1 <- fibkw(par)
isSymmetric(I1)
#> [1] TRUE
sqrt(diag(solve(fibkw(par, n = 500))))
#> [1]  2.645863 30.224143  2.316434 15.211802
```
