# Comprehensive tests for distributional package integration (Issue #45):
# dist_gkw, dist_bkw, dist_kkw, dist_ekw, dist_mc, dist_kw, dist_beta_

test_that("all 7 dist_* constructors work with defaults, recycling, formatting, and metadata", {
  skip_if_not_installed("distributional")

  # Default neutral arguments represent Uniform(0, 1)
  defaults <- list(
    dist_gkw(), dist_bkw(), dist_kkw(), dist_ekw(),
    dist_mc(), dist_kw(), dist_beta_()
  )
  for (d in defaults) {
    expect_true(distributional::is_distribution(d))
    expect_length(d, 1L)
    expect_equal(stats::density(d, at = 0.37), 1, tolerance = 1e-14)
    expect_equal(distributional::cdf(d, q = 0.37), 0.37, tolerance = 1e-14)
    expect_equal(stats::quantile(d, p = 0.37), 0.37, tolerance = 1e-14)
    expect_equal(mean(d), 0.5, tolerance = 1e-12)
    expect_equal(distributional::variance(d), 1 / 12, tolerance = 1e-12)
  }

  # Formatting and family names
  expect_identical(format(dist_gkw(2, 3, 1.5, 0.5, 1.2)), "GKw(2, 3, 1.5, 0.5, 1.2)")
  expect_identical(format(dist_bkw(2, 3, 1.5, 0.5)),      "BKw(2, 3, 1.5, 0.5)")
  expect_identical(format(dist_kkw(2, 3, 0.5, 1.2)),      "KKw(2, 3, 0.5, 1.2)")
  expect_identical(format(dist_ekw(2, 3, 1.2)),           "EKw(2, 3, 1.2)")
  expect_identical(format(dist_mc(1.5, 0.5, 1.2)),        "Mc(1.5, 0.5, 1.2)")
  expect_identical(format(dist_kw(2, 3)),                 "Kw(2, 3)")
  expect_identical(format(dist_beta_(2, 3)),              "Beta_(2, 3)")

  expect_identical(stats::family(dist_gkw()),   "gkw")
  expect_identical(stats::family(dist_bkw()),   "bkw")
  expect_identical(stats::family(dist_kkw()),   "kkw")
  expect_identical(stats::family(dist_ekw()),   "ekw")
  expect_identical(stats::family(dist_mc()),    "mc")
  expect_identical(stats::family(dist_kw()),    "kw")
  expect_identical(stats::family(dist_beta_()), "beta_")

  # Vector recycling and parameters()
  d_vec <- dist_gkw(alpha = c(1, 2, 3), beta = 2, gamma = 1.5, delta = 0.5, lambda = 1.2)
  expect_length(d_vec, 3L)
  pars <- distributional::parameters(d_vec)
  expect_equal(pars$alpha, c(1, 2, 3))
  expect_equal(pars$beta, c(2, 2, 2))

  # Zero-length vector
  d0 <- dist_kw(numeric(0), 2)
  expect_length(d0, 0L)
})

test_that("density, cdf, quantile, generate, and log_likelihood match native d/p/q/r exactly", {
  skip_if_not_installed("distributional")

  pts <- c(0.1, 0.4, 0.85)
  ps  <- c(0.05, 0.5, 0.95)

  specs <- list(
    list(d = dist_gkw(2, 3, 1.5, 0.5, 1.2),
         df = dgkw, pf = pgkw, qf = qgkw,
         args = list(alpha = 2, beta = 3, gamma = 1.5, delta = 0.5, lambda = 1.2)),
    list(d = dist_bkw(2, 3, 1.5, 0.5),
         df = dbkw, pf = pbkw, qf = qbkw,
         args = list(alpha = 2, beta = 3, gamma = 1.5, delta = 0.5)),
    list(d = dist_kkw(2, 3, 0.5, 1.2),
         df = dkkw, pf = pkkw, qf = qkkw,
         args = list(alpha = 2, beta = 3, delta = 0.5, lambda = 1.2)),
    list(d = dist_ekw(2, 3, 1.2),
         df = dekw, pf = pekw, qf = qekw,
         args = list(alpha = 2, beta = 3, lambda = 1.2)),
    list(d = dist_mc(1.5, 0.5, 1.2),
         df = dmc, pf = pmc, qf = qmc,
         args = list(gamma = 1.5, delta = 0.5, lambda = 1.2)),
    list(d = dist_kw(2, 3),
         df = dkw, pf = pkw, qf = qkw,
         args = list(alpha = 2, beta = 3)),
    list(d = dist_beta_(1.5, 0.5),
         df = dbeta_, pf = pbeta_, qf = qbeta_,
         args = list(gamma = 1.5, delta = 0.5))
  )

  for (s in specs) {
    expect_equal(
      stats::density(s$d, at = pts)[[1]],
      do.call(s$df, c(list(x = pts), s$args)),
      tolerance = 1e-15
    )
    expect_equal(
      stats::density(s$d, at = pts, log = TRUE)[[1]],
      do.call(s$df, c(list(x = pts, log = TRUE), s$args)),
      tolerance = 1e-15
    )
    expect_equal(
      distributional::cdf(s$d, q = pts)[[1]],
      do.call(s$pf, c(list(q = pts), s$args)),
      tolerance = 1e-15
    )
    expect_equal(
      distributional::cdf(s$d, q = pts, log = TRUE)[[1]],
      do.call(s$pf, c(list(q = pts, log.p = TRUE), s$args)),
      tolerance = 1e-15
    )
    expect_equal(
      stats::quantile(s$d, p = ps)[[1]],
      do.call(s$qf, c(list(p = ps), s$args)),
      tolerance = 1e-15
    )
    expect_equal(
      distributional::log_likelihood(s$d, list(pts)),
      sum(do.call(s$df, c(list(x = pts, log = TRUE), s$args))),
      tolerance = 1e-14
    )
    draws <- distributional::generate(s$d, times = 50)[[1]]
    expect_length(draws, 50L)
    expect_true(all(draws > 0 & draws < 1))
  }
})

test_that("native log_density and log_cdf work in deep underflow tails", {
  skip_if_not_installed("distributional")

  # At x = 1e-10 with alpha = 100, linear density underflows to 0 (< 1e-324),
  # so log(density()) would be -Inf while native log_density stays finite.
  d <- dist_kw(alpha = 100, beta = 2)
  ld <- stats::density(d, at = 1e-10, log = TRUE)
  expect_true(is.finite(ld))
  expect_equal(ld, dkw(1e-10, 100, 2, log = TRUE), tolerance = 1e-14)

  # Deep tail CDF: linear CDF underflows to 0, native log_cdf stays finite
  lc <- distributional::cdf(d, q = 1e-10, log = TRUE)
  expect_true(is.finite(lc))
  expect_equal(lc, pkw(1e-10, 100, 2, log.p = TRUE), tolerance = 1e-14)
})

test_that("dist_beta_(g, d) matches distributional::dist_beta(g, d + 1) identically", {
  skip_if_not_installed("distributional")

  d1 <- dist_beta_(gamma = c(0.8, 2.5), delta = c(0, 3.2))
  d2 <- distributional::dist_beta(shape1 = c(0.8, 2.5), shape2 = c(1, 4.2))
  pts <- c(0.15, 0.5, 0.9)

  expect_equal(stats::density(d1, at = pts), stats::density(d2, at = pts), tolerance = 1e-14)
  expect_equal(stats::density(d1, at = pts, log = TRUE), stats::density(d2, at = pts, log = TRUE), tolerance = 1e-14)
  expect_equal(distributional::cdf(d1, q = pts), distributional::cdf(d2, q = pts), tolerance = 1e-14)
  expect_equal(stats::quantile(d1, p = pts), stats::quantile(d2, p = pts), tolerance = 1e-14)
  expect_equal(mean(d1), mean(d2), tolerance = 1e-14)
  expect_equal(distributional::variance(d1), distributional::variance(d2), tolerance = 1e-14)
  expect_equal(distributional::log_likelihood(d1, list(pts)), distributional::log_likelihood(d2, list(pts)), tolerance = 1e-14)
})

test_that("mean, variance, support, and hilo work across singular and concentrated regimes", {
  skip_if_not_installed("distributional")

  # U-shaped singular density (alpha = 0.5, beta = 0.5): default density integral fails,
  # quantile-space and closed-form methods succeed accurately.
  d_kw_u  <- dist_kw(0.5, 0.5)
  d_ekw_u <- dist_ekw(0.5, 0.5, 1.0)
  d_gkw_u <- dist_gkw(0.5, 0.5, 1.0, 0.0, 1.0)

  expect_equal(mean(d_ekw_u), mean(d_kw_u), tolerance = 1e-8)
  expect_equal(mean(d_gkw_u), mean(d_kw_u), tolerance = 1e-8)
  expect_equal(distributional::variance(d_ekw_u), distributional::variance(d_kw_u), tolerance = 1e-8)
  expect_equal(distributional::variance(d_gkw_u), distributional::variance(d_kw_u), tolerance = 1e-8)

  # Concentrated near 1 (variance cancellation guard)
  d_conc <- dist_kw(alpha = 500, beta = 1)
  expect_true(is.finite(distributional::variance(d_conc)) && distributional::variance(d_conc) > 0)
  # Kw(alpha, 1) = Beta(alpha, 1) has exact variance alpha / ((alpha + 1)^2 * (alpha + 2))
  expect_equal(distributional::variance(d_conc), 500 / (501^2 * 502), tolerance = 1e-8)

  # McDonald nesting with GKw
  d_mc  <- dist_mc(2.2, 1.3, 1.7)
  d_gmc <- dist_gkw(1, 1, 2.2, 1.3, 1.7)
  expect_equal(mean(d_mc), mean(d_gmc), tolerance = 1e-9)
  expect_equal(distributional::variance(d_mc), distributional::variance(d_gmc), tolerance = 1e-9)

  # support() and hilo() work seamlessly
  sup <- distributional::support(dist_gkw(2, 3, 1.5, 0.5, 1.2))
  expect_length(sup, 1L)
  hl <- distributional::hilo(dist_gkw(2, 3, 1.5, 0.5, 1.2), 95)
  expect_length(hl, 1L)
})

test_that("NA parameters propagate cleanly and invalid parameters throw informative errors", {
  skip_if_not_installed("distributional")

  d_na <- dist_gkw(alpha = c(2, NA), beta = 3, gamma = 1.5, delta = 0.5, lambda = 1.2)
  expect_length(d_na, 2L)
  expect_true(is.na(stats::density(d_na, at = 0.5)[2]))
  expect_true(is.na(stats::density(d_na, at = 0.5, log = TRUE)[2]))
  expect_true(is.na(distributional::cdf(d_na, q = 0.5)[2]))
  expect_true(is.na(distributional::cdf(d_na, q = 0.5, log = TRUE)[2]))
  expect_true(is.na(stats::quantile(d_na, p = 0.5)[2]))
  expect_true(all(is.na(distributional::generate(d_na, times = 5)[[2]])))
  expect_true(is.na(mean(d_na)[2]))
  expect_true(is.na(distributional::variance(d_na)[2]))
  expect_true(is.na(distributional::log_likelihood(d_na, list(c(0.3, 0.6)))[2]))

  # First element remains completely valid
  expect_equal(stats::density(d_na, at = 0.5)[1], dgkw(0.5, 2, 3, 1.5, 0.5, 1.2))

  # Validation errors
  expect_error(dist_gkw(alpha = 0), "strictly positive")
  expect_error(dist_gkw(alpha = -1), "strictly positive")
  expect_error(dist_gkw(delta = -0.1), "non-negative")
  expect_error(dist_gkw(beta = Inf), "finite")
  expect_error(dist_gkw(gamma = NaN), "NaN")
  expect_error(dist_kw(alpha = "2"), "numeric")
  expect_error(dist_beta_(delta = -1), "non-negative")
})
