## Submission

Update from 1.1.10, addressing the CRAN check results for that version. No
exported function changes its signature or its results.

* noLD additional issue: two reference tests at `gamma = 7.3e54` compared a CDF
  and a log density to `1e-13` at a point whose condition number is about 310,
  where one ulp of an argument moves the value by `5e-14`. Their tolerance is
  now `1e-12`.
* NOTE "Please ensure forceSymbols = TRUE" (r-devel): the package calls
  `R_forceSymbols(dll, TRUE)` at load, and all `.Call()` sites use the
  registered symbol objects.

## Test environments

* Local: Ubuntu 26.04.1 LTS, R 4.6.1, GCC 15.2.0 (`R CMD check --as-cran`)
* GitHub Actions: ubuntu-latest (devel, release, oldrel-1), windows-latest
  (release), macos-latest (release), UBSan, clang-asan, R-hub nold

## R CMD check results

0 errors | 0 warnings | 2 notes

* Days since last update: 1. This update answers the CRAN team's request to
  correct the check results of 1.1.10.
* HTML validation was skipped on the local machine because `tidy` is not
  installed.

## Reverse dependencies

One reverse dependency, gkwreg (same maintainer). It uses only exported R
functions of gkwdist and no native routine by name.
