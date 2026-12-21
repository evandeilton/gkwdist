## Submission

Update from 1.1.7. Existing functions keep their signatures. Fourteen functions
are added: `fi*()` (expected Fisher information) and `dist_*()` (constructors for
the suggested package `distributional`), one of each per family. All changes
since the CRAN version are listed in NEWS.md.

This release fixes numerical, contract, and documentation issues across all
seven distribution families:

* Analytical Hessians (`hsgkw()`, `hsbkw()`, `hskkw()`, `hsekw()`, `hsmc()`,
  `hskw()`, `hsbeta()`) avoid catastrophic cancellation, premature
  overflow/underflow, and unguarded `0 * Inf` products.
* `dbeta_()`, `llbeta()`, and `grbeta()` use `log1p(-x)` near 0; `gkw_pbeta()`,
  `pmc()`, and `qmc()` preserve deep-tail accuracy; `llkkw()` rejects `NA`/`NaN`
  data at Uniform parameters.
* `gkwgetstartvalues()` uses exact closed-form moments (Beta/Mc/Kw) and
  32-point Gauss-Legendre quantile-space quadrature (EKw/BKw/KKw/GKw), validates
  inputs in R, and no longer touches `.Random.seed`.
* Densities, log-likelihoods, gradients, Hessians, and Fisher information of
  the GKw, KKw, BKw, and EKw families keep full accuracy when
  `alpha * -log(x)` is very large, and `rgkw()`, `rbkw()`, and `rmc()` stay
  exact for very small `gamma`.
* CDFs, quantiles, samplers, gradients, and densities of the Beta-kernel
  families (GKw, BKw, Mc, Beta) stay accurate when `gamma` or `delta` is very
  large, and `mean()`/`variance()` of the `dist_*()` objects stay accurate for
  concentrated distributions.
* The deterministic functions no longer create or advance `.Random.seed`.
* Unused `graphics`/`sourceCpp` imports and unused OpenMP flags in `Makevars`
  are removed, `.onUnload()` is added, and EKw citations/DOIs are corrected.

## Test environments

* Local: Ubuntu 26.04.1 LTS, R 4.6.1, GCC 15.2.0 (`R CMD check --as-cran`)
* GitHub Actions: ubuntu-latest (devel, release, oldrel-1), windows-latest
  (release), macos-latest (release), UBSan, clang-asan

## R CMD check results

0 errors | 0 warnings | 1 note

* The single NOTE is local to the checking machine: HTML validation was skipped
  because `tidy` is not installed.

## Reverse dependencies

One reverse dependency, gkwreg (same maintainer). gkwreg 2.1.18, the CRAN
version, passes `R CMD check` with gkwdist 1.1.10 (Status OK).
