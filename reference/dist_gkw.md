# Generalized Kumaraswamy Family Distributions for `distributional`

Construct vectorized distributional objects for the Generalized
Kumaraswamy (GKw) distribution and all six nested sub-families so they
can be used directly with distributional, ggdist, fable, and related
packages.

## Usage

``` r
dist_gkw(alpha = 1, beta = 1, gamma = 1, delta = 0, lambda = 1)

dist_bkw(alpha = 1, beta = 1, gamma = 1, delta = 0)

dist_kkw(alpha = 1, beta = 1, delta = 0, lambda = 1)

dist_ekw(alpha = 1, beta = 1, lambda = 1)

dist_mc(gamma = 1, delta = 0, lambda = 1)

dist_kw(alpha = 1, beta = 1)

dist_beta_(gamma = 1, delta = 0)
```

## Arguments

- alpha:

  Numeric vector of positive shape parameters (\\\alpha \> 0\\). Default
  `1`.

- beta:

  Numeric vector of positive shape parameters (\\\beta \> 0\\). Default
  `1`.

- gamma:

  Numeric vector of positive shape parameters (\\\gamma \> 0\\). Default
  `1`.

- delta:

  Numeric vector of non-negative shape parameters (\\\delta \ge 0\\).
  Default `0`.

- lambda:

  Numeric vector of positive shape parameters (\\\lambda \> 0\\).
  Default `1`.

## Value

A vectorized `distribution` object from distributional whose elements
have class `"dist_gkw"`, `"dist_bkw"`, `"dist_kkw"`, `"dist_ekw"`,
`"dist_mc"`, `"dist_kw"`, or `"dist_beta_"`.

## Details

These constructors require the suggested distributional package and wrap
the C++ `d*`/`p*`/`q*`/`r*` functions in gkwdist. Supported
distributional verbs include
[`density`](https://rdrr.io/r/stats/density.html) (with `log = TRUE`
evaluated natively in log space),
[`cdf`](https://pkg.mitchelloharawild.com/distributional/reference/cdf.html)
(with `log = TRUE` evaluated natively in log space),
[`quantile`](https://rdrr.io/r/stats/quantile.html),
[`generate`](https://generics.r-lib.org/reference/generate.html),
[`mean`](https://rdrr.io/r/base/mean.html),
[`variance`](https://pkg.mitchelloharawild.com/distributional/reference/variance.html),
[`covariance`](https://pkg.mitchelloharawild.com/distributional/reference/covariance.html),
[`log_likelihood`](https://pkg.mitchelloharawild.com/distributional/reference/likelihood.html),
[`support`](https://pkg.mitchelloharawild.com/distributional/reference/support.html),
[`parameters`](https://pkg.mitchelloharawild.com/distributional/reference/parameters.html),
[`hilo`](https://pkg.mitchelloharawild.com/distributional/reference/hilo.html),
and
[`hdr`](https://pkg.mitchelloharawild.com/distributional/reference/hdr.html).

Parameter vectors are recycled according to vctrs rules. Missing (`NA`)
parameter values are preserved and propagate `NA_real_` through all
distribution methods.

Note that `dist_beta_(gamma, delta)` uses the gkwdist parameterization
\\\mathrm{Beta}(\gamma, \delta + 1)\\ (with \\\delta \ge 0\\) and keeps
the trailing underscore so it does not mask
[`dist_beta`](https://pkg.mitchelloharawild.com/distributional/reference/dist_beta.html).

## See also

[`dgkw`](https://evandeilton.github.io/gkwdist/reference/dgkw.md),
[`dbkw`](https://evandeilton.github.io/gkwdist/reference/dbkw.md),
[`dkkw`](https://evandeilton.github.io/gkwdist/reference/dkkw.md),
[`dekw`](https://evandeilton.github.io/gkwdist/reference/dekw.md),
[`dmc`](https://evandeilton.github.io/gkwdist/reference/dmc.md),
[`dkw`](https://evandeilton.github.io/gkwdist/reference/dkw.md),
[`dbeta_`](https://evandeilton.github.io/gkwdist/reference/dbeta_.md)

## Examples

``` r
if (requireNamespace("distributional", quietly = TRUE)) {
  d <- dist_gkw(alpha = c(1, 2), beta = 3, gamma = 1.5, delta = 0.5, lambda = 1.2)
  d
  stats::density(d, at = 0.5)
  distributional::cdf(d, q = 0.5)
  stats::quantile(d, p = c(0.25, 0.5, 0.75))
  mean(d)
  distributional::variance(d)
  distributional::support(d)

  ## Nested sub-families
  dist_kw(alpha = 2, beta = 5)
  dist_beta_(gamma = 2, delta = 3)
}
#> <distribution[1]>
#> [1] Beta_(2, 3)
```
