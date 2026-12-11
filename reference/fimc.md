# Expected Fisher Information Matrix of the McDonald (MC) Distribution

Computes the exact closed-form \\n\\-scaled expected Fisher information
matrix for the three-parameter McDonald (Generalized Beta of the First
Kind) distribution evaluated at `par = c(gamma, delta, lambda)`.

## Usage

``` r
fimc(par, n = 1)
```

## Arguments

- par:

  Numeric vector of length 3 containing the distribution parameters in
  the order `c(gamma, delta, lambda)`, with `gamma > 0`, `delta >= 0`,
  and `lambda > 0`.

- n:

  Single positive finite number giving the sample size multiplier
  (default `1`).

## Value

A symmetric unnamed \\3 \times 3\\ numeric matrix representing the
expected Fisher information \\I_n(\theta) = n\\I_1(\theta)\\ for
\\\theta = (\gamma, \delta, \lambda)\\. Returns a \\3 \times 3\\ matrix
of `NaN` with a warning if `par` contains invalid parameter values.

## Details

Because \\Y = X^\lambda \sim \mathrm{Beta}(\gamma, \delta + 1)\\, all
six unique entries of \\I_1(\gamma, \delta, \lambda)\\ admit exact
closed forms in terms of the digamma (\\\psi\\) and trigamma
(\\\psi_1\\) functions across the entire valid parameter space (\\\gamma
\> 0\\, \\\delta \ge 0\\, \\\lambda \> 0\\):

- \\I\_{\gamma\gamma} = \psi_1(\gamma) - \psi_1(\gamma + \delta + 1)\\,

- \\I\_{\gamma\delta} = -\psi_1(\gamma + \delta + 1)\\,

- \\I\_{\delta\delta} = \psi_1(\delta + 1) - \psi_1(\gamma + \delta +
  1)\\,

- \\I\_{\gamma\lambda} = \[\psi(\gamma + \delta + 1) - \psi(\gamma)\] /
  \lambda\\,

- \\I\_{\delta\lambda} = -(\gamma / \lambda)\\\[\psi(\gamma +
  \delta + 1) - \psi(\gamma + 1)\] / \delta\\ (with removable limit
  \\-(\gamma / \lambda)\psi_1(\gamma + 1)\\ at \\\delta = 0\\),

- \\I\_{\lambda\lambda} = \lambda^{-2}\bigl\\1 + \frac{\gamma(\gamma +
  \delta)}{\delta - 1}\[(\psi(\gamma + \delta) - \psi(\gamma + 1))^2 +
  \psi_1(\gamma + 1) - \psi_1(\gamma + \delta)\]\bigr\\\\ (with
  removable limit \\\lambda^{-2}\[1 - \gamma(\gamma + 1)\psi_2(\gamma +
  1)\]\\ at \\\delta = 1\\).

Matches the sign convention of
[`hsmc`](https://evandeilton.github.io/gkwdist/reference/hsmc.md). Note
that on the boundary \\\delta = 0\\, the McDonald density depends on
\\(\gamma, \lambda)\\ only through \\\gamma\lambda\\, so \\I_1(\theta)\\
is finite and positive semidefinite but rank-deficient.

## See also

[`llmc`](https://evandeilton.github.io/gkwdist/reference/llmc.md),
[`grmc`](https://evandeilton.github.io/gkwdist/reference/grmc.md),
[`hsmc`](https://evandeilton.github.io/gkwdist/reference/hsmc.md),
[`figkw`](https://evandeilton.github.io/gkwdist/reference/figkw.md),
[`fibkw`](https://evandeilton.github.io/gkwdist/reference/fibkw.md),
[`fikkw`](https://evandeilton.github.io/gkwdist/reference/fikkw.md),
[`fiekw`](https://evandeilton.github.io/gkwdist/reference/fiekw.md),
[`fikw`](https://evandeilton.github.io/gkwdist/reference/fikw.md),
[`fibeta`](https://evandeilton.github.io/gkwdist/reference/fibeta.md)

Other Fisher information functions:
[`fibeta()`](https://evandeilton.github.io/gkwdist/reference/fibeta.md),
[`fibkw()`](https://evandeilton.github.io/gkwdist/reference/fibkw.md),
[`fiekw()`](https://evandeilton.github.io/gkwdist/reference/fiekw.md),
[`figkw()`](https://evandeilton.github.io/gkwdist/reference/figkw.md),
[`fikkw()`](https://evandeilton.github.io/gkwdist/reference/fikkw.md),
[`fikw()`](https://evandeilton.github.io/gkwdist/reference/fikw.md)

## Examples

``` r
par <- c(gamma = 2, delta = 1.5, lambda = 1.2)
I1 <- fimc(par)
isSymmetric(I1)
#> [1] TRUE
sqrt(diag(solve(fimc(par, n = 500))))
#> [1] 2.9023337 0.2664435 1.4945502
```
