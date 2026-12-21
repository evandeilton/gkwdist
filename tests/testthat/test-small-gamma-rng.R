# tests/testthat/test-small-gamma-rng.R
# rbkw(), rgkw() and rmc() draw V ~ Beta(gamma, delta + 1) with log V of order
# log(U) / gamma. For small gamma, V is far below the double range while the
# variate x is ordinary once alpha (or lambda for rmc) is large, so the draw is
# made in log space and the sample must keep its full spread.

# Probability integral transform of a sample, tested against Uniform(0, 1).
ks_pit <- function(u) suppressWarnings(stats::ks.test(u, "punif")$p.value)

test_that("tiny gamma with large alpha gives an ordinary, non-degenerate sample", {
  set.seed(1)
  x <- rbkw(2000, 1e12, 3, 1e-12, 0.5)
  expect_true(all(x > 0 & x < 1))
  expect_gt(length(unique(x)), 1990)

  set.seed(1)
  x <- rgkw(2000, 1e12, 3, 1e-12, 0.5, 1)
  expect_true(all(x > 0 & x < 1))
  expect_gt(length(unique(x)), 1990)

  set.seed(1)
  x <- rmc(2000, 1e-12, 1.5, 1e12)
  expect_true(all(x > 0 & x < 1))
  expect_gt(length(unique(x)), 1990)
})

test_that("small-gamma draws stay in (0, 1) where the variate is representable", {
  cases <- list(
    list(r = rbkw, par = list(2, 3, 0.02, 0.5)),
    list(r = rbkw, par = list(1e3, 3, 1e-3, 0.5)),
    list(r = rgkw, par = list(40, 2, 0.05, 0.5, 0.1)),
    list(r = rgkw, par = list(1e3, 1, 1e-3, 3, 2)),
    list(r = rmc,  par = list(0.01, 1.5, 2)),
    list(r = rmc,  par = list(2e-3, 5, 50))
  )
  for (cs in cases) {
    set.seed(3)
    x <- do.call(cs$r, c(list(5000L), cs$par))
    expect_false(anyNA(x))
    expect_true(all(x > 0 & x < 1))
    expect_gt(length(unique(x)), 4990)
  }
})

test_that("variates that underflow in double come out as 0, not a repeated value", {
  # log x = log(V) / alpha is about -5e11 here: the exact x rounds to 0.
  set.seed(1)
  expect_identical(unique(rbkw(100, 2, 3, 1e-12, 0.5)), 0)
  set.seed(1)
  expect_identical(unique(rmc(100, 1e-12, 1.5, 2)), 0)
})

test_that("small-gamma draws are reproducible with set.seed()", {
  set.seed(42); a <- rbkw(500, 1e6, 2, 1e-6, 1)
  set.seed(42); b <- rbkw(500, 1e6, 2, 1e-6, 1)
  expect_identical(a, b)
  set.seed(42); a <- rgkw(500, 3, 2, 0.02, 0.5, 0.3)
  set.seed(42); b <- rgkw(500, 3, 2, 0.02, 0.5, 0.3)
  expect_identical(a, b)
  set.seed(42); a <- rmc(500, 0.01, 1.5, 2)
  set.seed(42); b <- rmc(500, 0.01, 1.5, 2)
  expect_identical(a, b)
})

test_that("small-gamma samples follow the distribution (KS on the PIT)", {
  n <- 4000
  set.seed(7)
  expect_gt(ks_pit(pbkw(rbkw(n, 1e12, 3, 1e-12, 0.5), 1e12, 3, 1e-12, 0.5)), 1e-3)
  set.seed(7)
  expect_gt(ks_pit(pbkw(rbkw(n, 2, 3, 0.02, 0.5), 2, 3, 0.02, 0.5)), 1e-3)
  set.seed(7)
  expect_gt(ks_pit(pgkw(rgkw(n, 40, 2, 0.05, 0.5, 0.1), 40, 2, 0.05, 0.5, 0.1)), 1e-3)
  set.seed(7)
  expect_gt(ks_pit(pmc(rmc(n, 1e-12, 1.5, 1e12), 1e-12, 1.5, 1e12)), 1e-3)
})

test_that("small-gamma samples follow the distribution at larger n", {
  skip_on_cran()
  n <- 1e5
  cases <- list(
    list(r = rbkw, p = pbkw, par = list(1e12, 3, 1e-12, 0.5)),
    list(r = rbkw, p = pbkw, par = list(5, 0.5, 0.05, 2)),
    list(r = rbkw, p = pbkw, par = list(1, 1, 0.0975, 0)),
    list(r = rbkw, p = pbkw, par = list(1, 1, 0.0976, 0)),
    list(r = rgkw, p = pgkw, par = list(3, 2, 0.02, 0.5, 0.3)),
    list(r = rgkw, p = pgkw, par = list(1e3, 1, 1e-3, 3, 2)),
    list(r = rmc,  p = pmc,  par = list(0.05, 0, 1)),
    list(r = rmc,  p = pmc,  par = list(1e-6, 2, 1e6))
  )
  for (cs in cases) {
    set.seed(11)
    x <- do.call(cs$r, c(list(n), cs$par))
    u <- do.call(cs$p, c(list(x), cs$par))
    expect_gt(ks_pit(u), 1e-4)
  }
})
