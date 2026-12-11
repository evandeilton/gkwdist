# Expected Fisher Information Matrix of the Beta Distribution

Computes the exact closed-form \\n\\-scaled expected Fisher information
matrix for the Beta distribution under the GKw parameterization
\\\mathrm{Beta}(\gamma, \delta + 1)\\, evaluated at
`par = c(gamma, delta)`.

## Usage

``` r
fibeta(par, n = 1)
```

## Arguments

- par:

  Numeric vector of length 2 containing the distribution parameters in
  the order `c(gamma, delta)`, with `gamma > 0` and `delta >= 0`.

- n:

  Single positive finite number giving the sample size multiplier
  (default `1`).

## Value

A symmetric unnamed \\2 \times 2\\ numeric matrix representing the
expected Fisher information \\I_n(\theta) = n\\I_1(\theta)\\ for
\\\theta = (\gamma, \delta)\\. Returns a \\2 \times 2\\ matrix of `NaN`
with a warning if `par` contains invalid parameter values.

## Details

For \\\mathrm{Beta}(\gamma, \delta + 1)\\, the negative log-likelihood
Hessian is data-independent, so the expected and observed Fisher
information matrices coincide identically: \$\$I_1(\gamma, \delta) =
\begin{pmatrix} \psi_1(\gamma) - \psi_1(\gamma + \delta + 1) &
-\psi_1(\gamma + \delta + 1) \\ -\psi_1(\gamma + \delta + 1) &
\psi_1(\delta + 1) - \psi_1(\gamma + \delta + 1) \end{pmatrix},\$\$
where \\\psi_1\\ is the trigamma function. Strictly positive definite
for all \\\gamma \> 0\\ and \\\delta \ge 0\\. Matches the sign
convention of
[`hsbeta`](https://evandeilton.github.io/gkwdist/reference/hsbeta.md).

## See also

[`llbeta`](https://evandeilton.github.io/gkwdist/reference/llbeta.md),
[`grbeta`](https://evandeilton.github.io/gkwdist/reference/grbeta.md),
[`hsbeta`](https://evandeilton.github.io/gkwdist/reference/hsbeta.md),
[`figkw`](https://evandeilton.github.io/gkwdist/reference/figkw.md),
[`fibkw`](https://evandeilton.github.io/gkwdist/reference/fibkw.md),
[`fikkw`](https://evandeilton.github.io/gkwdist/reference/fikkw.md),
[`fiekw`](https://evandeilton.github.io/gkwdist/reference/fiekw.md),
[`fimc`](https://evandeilton.github.io/gkwdist/reference/fimc.md),
[`fikw`](https://evandeilton.github.io/gkwdist/reference/fikw.md)

Other Fisher information functions:
[`fibkw()`](https://evandeilton.github.io/gkwdist/reference/fibkw.md),
[`fiekw()`](https://evandeilton.github.io/gkwdist/reference/fiekw.md),
[`figkw()`](https://evandeilton.github.io/gkwdist/reference/figkw.md),
[`fikkw()`](https://evandeilton.github.io/gkwdist/reference/fikkw.md),
[`fikw()`](https://evandeilton.github.io/gkwdist/reference/fikw.md),
[`fimc()`](https://evandeilton.github.io/gkwdist/reference/fimc.md)

## Examples

``` r
par <- c(gamma = 2, delta = 3)
I1 <- fibeta(par)
isSymmetric(I1)
#> [1] TRUE

## Matches hsbeta(par, x) for any valid sample x of length n
x <- rbeta_(50, 2, 3)
all.equal(fibeta(par, n = 50), hsbeta(par, x))
#> [1] TRUE
```
