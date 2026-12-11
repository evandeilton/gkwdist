# Expected Fisher Information Matrix of the Kumaraswamy (Kw) Distribution

Computes the exact closed-form \\n\\-scaled expected Fisher information
matrix for the two-parameter Kumaraswamy (Kw) distribution evaluated at
`par = c(alpha, beta)`.

## Usage

``` r
fikw(par, n = 1)
```

## Arguments

- par:

  Numeric vector of length 2 containing the distribution parameters in
  the order `c(alpha, beta)`, with `alpha > 0` and `beta > 0`.

- n:

  Single positive finite number giving the sample size multiplier
  (default `1`).

## Value

A symmetric unnamed \\2 \times 2\\ numeric matrix representing the
expected Fisher information \\I_n(\theta) = n\\I_1(\theta)\\ for
\\\theta = (\alpha, \beta)\\. Returns a \\2 \times 2\\ matrix of `NaN`
with a warning if `par` contains invalid parameter values.

## Details

The per-observation expected Fisher information matrix is strictly
finite and positive definite for all \\\alpha \> 0\\ and \\\beta \> 0\\
(including \\\beta \le 2\\):

- \\I\_{\alpha\alpha} = \alpha^{-2}\bigl\\1 + \frac{\beta}{\beta -
  2}\[(\psi(\beta) - \psi(2))^2 + \psi_1(2) - \psi_1(\beta)\]\bigr\\\\,
  with removable limit \\\alpha^{-2}\[1 - 2\psi_2(2)\]\\ at \\\beta =
  2\\,

- \\I\_{\alpha\beta} = -\alpha^{-1}\\\[\psi(\beta + 1) - \psi(2)\] /
  (\beta - 1)\\, with removable limit \\-\psi_1(2) / \alpha\\ at \\\beta
  = 1\\,

- \\I\_{\beta\beta} = 1 / \beta^2\\.

Series expansions remove the \\0/0\\ removable singularities at \\\beta
= 1\\ and \\\beta = 2\\ and eliminate cancellation as \\\beta \to 0^+\\.
Matches the sign convention of
[`hskw`](https://evandeilton.github.io/gkwdist/reference/hskw.md).

## References

Jones, M. C. (2009). Kumaraswamy's distribution: A beta-type
distribution with some tractability advantages. *Statistical
Methodology*, 6(1), 70–81.
[doi:10.1016/j.stamet.2008.04.001](https://doi.org/10.1016/j.stamet.2008.04.001)

Lemonte, A. J. (2011). Improved point estimation for the Kumaraswamy
distribution. *Journal of Statistical Computation and Simulation*,
81(12), 1971–1982.
[doi:10.1080/00949655.2010.511621](https://doi.org/10.1080/00949655.2010.511621)

## See also

[`llkw`](https://evandeilton.github.io/gkwdist/reference/llkw.md),
[`grkw`](https://evandeilton.github.io/gkwdist/reference/grkw.md),
[`hskw`](https://evandeilton.github.io/gkwdist/reference/hskw.md),
[`figkw`](https://evandeilton.github.io/gkwdist/reference/figkw.md),
[`fibkw`](https://evandeilton.github.io/gkwdist/reference/fibkw.md),
[`fikkw`](https://evandeilton.github.io/gkwdist/reference/fikkw.md),
[`fiekw`](https://evandeilton.github.io/gkwdist/reference/fiekw.md),
[`fimc`](https://evandeilton.github.io/gkwdist/reference/fimc.md),
[`fibeta`](https://evandeilton.github.io/gkwdist/reference/fibeta.md)

Other Fisher information functions:
[`fibeta()`](https://evandeilton.github.io/gkwdist/reference/fibeta.md),
[`fibkw()`](https://evandeilton.github.io/gkwdist/reference/fibkw.md),
[`fiekw()`](https://evandeilton.github.io/gkwdist/reference/fiekw.md),
[`figkw()`](https://evandeilton.github.io/gkwdist/reference/figkw.md),
[`fikkw()`](https://evandeilton.github.io/gkwdist/reference/fikkw.md),
[`fimc()`](https://evandeilton.github.io/gkwdist/reference/fimc.md)

## Examples

``` r
par <- c(alpha = 2, beta = 3)
I1 <- fikw(par)
isSymmetric(I1)
#> [1] TRUE

## Valid and finite across all beta > 0, including beta <= 2
fikw(c(2, 0.5))
#>            [,1]       [,2]
#> [1,]  0.1329556 -0.3862944
#> [2,] -0.3862944  4.0000000
fikw(c(2, 1))
#>           [,1]      [,2]
#> [1,]  0.250000 -0.322467
#> [2,] -0.322467  1.000000
fikw(c(2, 2))
#>            [,1]  [,2]
#> [1,]  0.4520569 -0.25
#> [2,] -0.2500000  0.25
```
