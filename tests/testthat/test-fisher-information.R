# Comprehensive tests for Expected Fisher Information functions (Issue #44):
# figkw, fibkw, fikkw, fiekw, fimc, fikw, fibeta

# Helper: independent R quantile-space integral of observed Hessian hs*(par, x)
# (checks Bartlett's second identity E[-nabla^2 ell] = E[s s^T] independently!)
expected_hessian_r <- function(hs_fn, q_fn, par, p_args) {
  p <- length(par)
  out <- matrix(0, p, p)
  for (i in seq_len(p)) {
    for (j in i:p) {
      val <- stats::integrate(
        function(u) {
          x <- do.call(q_fn, c(list(p = u), p_args))
          vapply(x, function(xi) hs_fn(par, xi)[i, j], numeric(1))
        },
        lower = 0, upper = 1,
        rel.tol = 1e-8, subdivisions = 400L
      )$value
      out[i, j] <- val
      out[j, i] <- val
    }
  }
  out
}

test_that("fibeta matches hsbeta identically across regular, boundary, and extreme regimes", {
  cases <- list(
    c(1, 0),
    c(2, 3),
    c(0.5, 0),
    c(0.2, 0.3),
    c(1e-5, 0),
    c(1e6, 1e6),
    c(1e10, 1e2)
  )
  for (par in cases) {
    I1 <- fibeta(par)
    expect_true(is.matrix(I1))
    expect_equal(dim(I1), c(2L, 2L))
    expect_null(dimnames(I1))
    expect_true(identical(I1, t(I1)))
    expect_true(all(is.finite(I1)))
    expect_true(all(eigen(I1, symmetric = TRUE, only.values = TRUE)$values > 0))
    expect_equal(I1, hsbeta(par, 0.5), tolerance = 1e-14)
    expect_equal(fibeta(par, n = 37), 37 * I1, tolerance = 1e-14)
  }

  # Extreme large shapes without cancellation (gkw_trigamma_diff)
  I_huge <- fibeta(c(1e100, 1e100))
  expect_true(all(is.finite(I_huge)))
  expect_true(all(diag(I_huge) > 0))
  expect_true(all(eigen(I_huge, symmetric = TRUE, only.values = TRUE)$values > 0))
})

test_that("fikw is exact, positive definite, and continuous across all beta > 0 (including beta <= 2)", {
  # Exact closed-form limits at beta = 1 and beta = 2
  a <- 2.5
  I_b1 <- fikw(c(a, 1))
  expect_equal(I_b1[1, 1], 1 / a^2, tolerance = 1e-15)
  expect_equal(I_b1[1, 2], -trigamma(2) / a, tolerance = 1e-15)
  expect_equal(I_b1[2, 2], 1, tolerance = 1e-15)

  I_b2 <- fikw(c(a, 2))
  expect_equal(I_b2[1, 1], (1 - 2 * psigamma(2, 2)) / a^2, tolerance = 1e-15)
  expect_equal(I_b2[1, 2], -(digamma(3) - digamma(2)) / a, tolerance = 1e-15)
  expect_equal(I_b2[2, 2], 0.25, tolerance = 1e-15)

  # Positive definiteness across the full range, including tiny and huge beta
  betas <- c(1e-12, 1e-6, 0.04999, 0.05, 0.5, 0.94999, 0.95, 1, 1.05, 1.05001,
             1.5, 1.94999, 1.95, 2, 2.05, 2.05001, 5, 50, 1e6)
  for (b in betas) {
    I <- fikw(c(1.7, b))
    expect_true(identical(I, t(I)))
    expect_true(all(is.finite(I)))
    expect_true(I[1, 2] < 0)
    ev <- eigen(I, symmetric = TRUE, only.values = TRUE)$values
    expect_true(all(ev > 0), info = paste("beta =", b))
  }

  # Asymptotics as beta -> 0+: alpha^2 * I_aa ~ (pi^2/6 - 1/2) * beta
  b_tiny <- 1e-12
  I_tiny <- fikw(c(1, b_tiny))
  expect_equal(I_tiny[1, 1] / b_tiny, pi^2 / 6 - 0.5, tolerance = 1e-10)
  expect_equal(I_tiny[1, 2], -1, tolerance = 1e-10)

  # Continuity across every piecewise transition (0.05, 0.95, 1.05, 1.95, 2.05)
  for (b0 in c(0.05, 0.95, 1.05, 1.95, 2.05)) {
    I_lo <- fikw(c(2, b0 - 1e-9))
    I_hi <- fikw(c(2, b0 + 1e-9))
    expect_equal(I_lo, I_hi, tolerance = 1e-7, info = paste("transition beta =", b0))
  }

  # Bartlett's second identity E[-nabla^2 ell] == fikw() for beta <= 2 and beta > 2
  for (par in list(c(1.5, 0.4), c(2.0, 1.0), c(1.2, 1.7), c(0.7, 2.0), c(2.3, 3.5))) {
    I_cf <- fikw(par)
    I_eh <- expected_hessian_r(hskw, qkw, par, list(alpha = par[1], beta = par[2]))
    expect_equal(I_cf, I_eh, tolerance = 1e-7, info = paste(par, collapse = ","))
  }
})

test_that("fimc is exact across delta >= 0 (including delta = 0, 0.5, 1) and satisfies Kw/Beta identities", {
  # Exact limits at delta = 0 (rank 2 with null vector (gamma, 0, -lambda))
  g <- 2.3; l <- 1.4
  I_d0 <- fimc(c(g, 0, l))
  expect_true(identical(I_d0, t(I_d0)))
  expect_equal(I_d0[1:2, 1:2], fibeta(c(g, 0)), tolerance = 1e-15)
  expect_equal(I_d0[2, 3], -(g / l) * trigamma(g + 1), tolerance = 1e-15)
  expect_equal(I_d0[3, 3], 1 / l^2, tolerance = 1e-15)
  expect_equal(as.numeric(I_d0 %*% c(g, 0, -l)), c(0, 0, 0), tolerance = 1e-13)

  # Exact limit at delta = 1
  I_d1 <- fimc(c(g, 1, l))
  expect_equal(I_d1[3, 3], (1 - g * (g + 1) * psigamma(g + 1, 2)) / l^2, tolerance = 1e-14)

  # Continuity across delta transitions (0.5, 1 - 1e-4, 1 + 1e-4)
  for (d0 in c(0.5, 1 - 1e-4, 1 + 1e-4)) {
    I_lo <- fimc(c(2.5, d0 - 1e-9, 1.3))
    I_hi <- fimc(c(2.5, d0 + 1e-9, 1.3))
    expect_equal(I_lo, I_hi, tolerance = 1e-7, info = paste("transition delta =", d0))
  }

  # Exact equivalence with fikw when gamma = 1 and beta = delta + 1 >= 1
  for (a in c(0.4, 2.5)) {
    for (b in c(1, 1.5, 2, 4.2)) {
      I_mc <- fimc(c(1, b - 1, a))
      I_kw <- fikw(c(a, b))
      expect_equal(I_mc[c(3, 2), c(3, 2)], I_kw, tolerance = 1e-13)
    }
  }

  # Bartlett's second identity for Mc (including delta = 0, delta < 1, delta = 1, delta > 1)
  for (par in list(c(1.5, 0, 1.2), c(0.8, 0.4, 2.1), c(2.2, 1.0, 0.9), c(1.7, 2.5, 1.4))) {
    I_cf <- fimc(par)
    I_eh <- expected_hessian_r(
      hsmc, qmc, par,
      list(gamma = par[1], delta = par[2], lambda = par[3])
    )
    expect_equal(I_cf, I_eh, tolerance = 1e-7, info = paste(par, collapse = ","))
  }

  # Extreme large gamma / delta overflow & underflow guards (no NaN, no silent drift)
  expect_equal(fimc(c(1e155, 0.7, 1))[3, 3], 1.7, tolerance = 1e-14)
  expect_equal(fimc(c(1e155, 1.0, 1))[3, 3], 2.0, tolerance = 1e-14)
  expect_equal(fimc(c(1e155, 2.0, 1))[3, 3], 3.0, tolerance = 1e-14)
  expect_equal(fimc(c(1e200, 0.2, 1))[3, 3], 1.2, tolerance = 1e-14)
  expect_true(all(is.finite(fimc(c(1e155, 1e155, 1)))))
  expect_equal(fimc(c(1e155, 1e155, 1))[3, 3], 2 * 1e155 * log(2)^2, tolerance = 1e-12)
  expect_true(all(is.finite(fimc(c(1e10, 1e300, 1)))))
  expect_equal(
    fimc(c(1e10, 1e300, 1))[3, 3],
    1 + 1e10 * (log(1e300) - log(1e10))^2,
    tolerance = 1e-10
  )
})

test_that("fiekw, fibkw, fikkw, figkw satisfy all exact closed-form sub-block and nesting identities", {
  a <- 1.8; b <- 2.7; g <- 1.6; d <- 0.9; l <- 1.4

  I_gkw <- figkw(c(a, b, g, d, l))
  I_bkw <- fibkw(c(a, b, g, d))
  I_kkw <- fikkw(c(a, b, d, l))
  I_ekw <- fiekw(c(a, b, l))
  I_mc  <- fimc(c(g, d, l))
  I_kw  <- fikw(c(a, b))
  I_bet <- fibeta(c(g, d))

  # Exact symmetry and PSD/PD
  for (M in list(I_gkw, I_bkw, I_kkw, I_ekw)) {
    expect_true(identical(M, t(M)))
    expect_null(dimnames(M))
    expect_true(all(is.finite(M)))
    expect_true(all(eigen(M, symmetric = TRUE, only.values = TRUE)$values > 0))
  }

  # Exact closed-form sub-block identities (hold for ANY a, b!)
  expect_equal(I_gkw[3:5, 3:5], I_mc, tolerance = 1e-10)
  expect_equal(I_ekw[2:3, 2:3], fikw(c(b, l)), tolerance = 1e-10)
  expect_equal(I_kkw[3:4, 3:4], fimc(c(1, d, l))[2:3, 2:3], tolerance = 1e-10)
  expect_equal(I_bkw[3:4, 3:4], I_bet, tolerance = 1e-10)
  # BKw (beta, gamma, delta) block equals Mc(delta + 1, gamma - 1, beta) reordered
  I_bkw_mc <- fimc(c(d + 1, g - 1, b))
  expect_equal(I_bkw[c(4, 3, 2), c(4, 3, 2)], I_bkw_mc, tolerance = 1e-10)

  # All six nesting projections
  expect_equal(I_bkw, figkw(c(a, b, g, d, 1))[1:4, 1:4], tolerance = 1e-10)
  expect_equal(I_kkw, figkw(c(a, b, 1, d, l))[c(1, 2, 4, 5), c(1, 2, 4, 5)], tolerance = 1e-10)
  expect_equal(I_ekw, figkw(c(a, b, 1, 0, l))[c(1, 2, 5), c(1, 2, 5)], tolerance = 1e-10)
  expect_equal(I_ekw, fikkw(c(a, b, 0, l))[c(1, 2, 4), c(1, 2, 4)], tolerance = 1e-10)
  expect_equal(I_mc,  figkw(c(1, 1, g, d, l))[3:5, 3:5], tolerance = 1e-10)
  expect_equal(I_kw,  figkw(c(a, b, 1, 0, 1))[1:2, 1:2], tolerance = 1e-10)
  expect_equal(I_kw,  fiekw(c(a, b, 1))[1:2, 1:2], tolerance = 1e-10)
  expect_equal(I_kw,  fibkw(c(a, b, 1, 0))[1:2, 1:2], tolerance = 1e-10)
  expect_equal(I_kw,  fikkw(c(a, b, 0, 1))[1:2, 1:2], tolerance = 1e-10)
  expect_equal(I_bet, figkw(c(1, 1, g, d, 1))[3:4, 3:4], tolerance = 1e-10)
  expect_equal(I_bet, fibkw(c(1, 1, g, d))[3:4, 3:4], tolerance = 1e-10)
})

test_that("Bartlett's second identity holds for EKw, BKw, KKw, and GKw (including singular densities)", {
  # Regular interior point + U-shaped/diverging density (alpha < 1, beta < 1)
  par_ekw <- c(0.6, 0.7, 1.8)
  expect_equal(
    fiekw(par_ekw),
    expected_hessian_r(hsekw, qekw, par_ekw, list(alpha = 0.6, beta = 0.7, lambda = 1.8)),
    tolerance = 1e-6
  )

  par_bkw <- c(1.4, 0.8, 1.7, 0.6)
  expect_equal(
    fibkw(par_bkw),
    expected_hessian_r(hsbkw, qbkw, par_bkw, list(alpha = 1.4, beta = 0.8, gamma = 1.7, delta = 0.6)),
    tolerance = 1e-6
  )

  par_kkw <- c(1.5, 2.2, 0.7, 1.3)
  expect_equal(
    fikkw(par_kkw),
    expected_hessian_r(hskkw, qkkw, par_kkw, list(alpha = 1.5, beta = 2.2, delta = 0.7, lambda = 1.3)),
    tolerance = 1e-6
  )

  par_gkw <- c(1.6, 2.1, 1.3, 0.8, 1.2)
  expect_equal(
    figkw(par_gkw),
    expected_hessian_r(
      hsgkw, qgkw, par_gkw,
      list(alpha = 1.6, beta = 2.1, gamma = 1.3, delta = 0.8, lambda = 1.2)
    ),
    tolerance = 1e-6
  )
})

test_that("Non-identifiable manifolds yield finite symmetric PSD matrices with exact null vectors", {
  # GKw at delta = 0: null vector (0, 0, gamma, 0, -lambda)
  I_gkw_d0 <- figkw(c(2, 3, 1.5, 0, 1.2))
  expect_true(all(is.finite(I_gkw_d0)))
  expect_true(min(eigen(I_gkw_d0, symmetric = TRUE, only.values = TRUE)$values) > -1e-12)
  expect_equal(as.numeric(I_gkw_d0 %*% c(0, 0, 1.5, 0, -1.2)), rep(0, 5), tolerance = 1e-10)

  # GKw at beta = 1: null vector (alpha, 0, 0, 0, -lambda)
  I_gkw_b1 <- figkw(c(2, 1, 1.5, 0.7, 1.2))
  expect_equal(as.numeric(I_gkw_b1 %*% c(2, 0, 0, 0, -1.2)), rep(0, 5), tolerance = 1e-10)

  # BKw at gamma = 1: null vector (0, beta, 0, -(delta + 1))
  I_bkw_g1 <- fibkw(c(2, 3, 1, 0.5))
  expect_equal(as.numeric(I_bkw_g1 %*% c(0, 3, 0, -1.5)), rep(0, 4), tolerance = 1e-10)

  # KKw at beta = 1 and at lambda = 1
  I_kkw_b1 <- fikkw(c(2, 1, 0.5, 1.4))
  expect_equal(as.numeric(I_kkw_b1 %*% c(2, 0, 0, -1.4)), rep(0, 4), tolerance = 1e-10)
  I_kkw_l1 <- fikkw(c(2, 3, 0.5, 1))
  expect_equal(as.numeric(I_kkw_l1 %*% c(0, 3, -1.5, 0)), rep(0, 4), tolerance = 1e-10)

  # EKw at beta = 1: null vector (alpha, 0, -lambda)
  I_ekw_b1 <- fiekw(c(2, 1, 1.4))
  expect_equal(as.numeric(I_ekw_b1 %*% c(2, 0, -1.4)), rep(0, 3), tolerance = 1e-10)
})

test_that("Quadrature stays accurate in extreme parameter regimes and sharp-spike GK15 fallback", {
  # Small beta where linear x = Q(u) would round to 0/1
  I_small_b <- fiekw(c(2.3, 0.05, 1.0))
  expect_equal(I_small_b[1:2, 1:2], fikw(c(2.3, 0.05)), tolerance = 1e-10)
  expect_equal(I_small_b[2:3, 2:3], fikw(c(0.05, 1.0)), tolerance = 1e-10)

  # Large beta
  I_large_b <- fiekw(c(2.3, 100, 1.0))
  expect_equal(I_large_b[1:2, 1:2], fikw(c(2.3, 100)), tolerance = 1e-10)
  expect_equal(I_large_b[2:3, 2:3], fikw(c(100, 1.0)), tolerance = 1e-10)

  # Sharp interior spike (small lambda) exercising adaptive GK15 fallback
  I_spike <- fiekw(c(2, 3, 1e-4))
  expect_true(all(is.finite(I_spike)))
  expect_equal(I_spike[2:3, 2:3], fikw(c(3, 1e-4)), tolerance = 1e-8)

  # Extreme GKw sub-block check against closed-form Mc
  I_gkw_ext <- figkw(c(0.2, 0.1, 2.5, 0.3, 4.0))
  expect_true(all(is.finite(I_gkw_ext)))
  expect_equal(I_gkw_ext[3:5, 3:5], fimc(c(2.5, 0.3, 4.0)), tolerance = 1e-9)
})

test_that("fi* scaling, RNG purity, and input validation contracts match hs*", {
  # RNG state untouched (rng = false)
  set.seed(12345)
  seed_before <- .Random.seed
  invisible(figkw(c(2, 3, 1.5, 0.5, 1.2), n = 10))
  invisible(fibkw(c(2, 3, 1.5, 0.5), n = 10))
  invisible(fikkw(c(2, 3, 0.5, 1.2), n = 10))
  invisible(fiekw(c(2, 3, 1.2), n = 10))
  invisible(fimc(c(1.5, 0.5, 1.2), n = 10))
  invisible(fikw(c(2, 3), n = 10))
  invisible(fibeta(c(1.5, 0.5), n = 10))
  expect_identical(.Random.seed, seed_before)

  # Linear scaling in n
  expect_equal(figkw(c(2, 3, 1.5, 0.5, 1.2), n = 250), 250 * figkw(c(2, 3, 1.5, 0.5, 1.2)))
  expect_equal(fikw(c(2, 3), n = 2.5), 2.5 * fikw(c(2, 3)))

  # Wrong par length / non-numeric -> error
  expect_error(figkw(c(1, 2, 3)), "length 5")
  expect_error(fibkw(c(1, 2, 3)), "length 4")
  expect_error(fikkw(c(1, 2, 3)), "length 4")
  expect_error(fiekw(c(1, 2)), "length 3")
  expect_error(fimc(c(1, 2)), "length 3")
  expect_error(fikw(1), "length 2")
  expect_error(fibeta("a"), "length 2")

  # Invalid n -> error
  for (bad_n in list(0, -5, NA_real_, NaN, Inf, -Inf, c(1, 2), "10")) {
    expect_error(fikw(c(2, 3), n = bad_n), "'n' must be a single positive finite number")
    expect_error(figkw(c(2, 3, 1, 0, 1), n = bad_n), "'n' must be a single positive finite number")
  }

  # Out-of-bounds / NA / Inf parameter values -> NaN matrix + warning (parity with hs*)
  expect_warning(M <- figkw(c(-1, 2, 1, 0, 1)), "Invalid parameters")
  expect_true(all(is.nan(M)) && identical(dim(M), c(5L, 5L)))

  expect_warning(M <- fibkw(c(1, 2, 1, -0.1)), "Invalid parameters")
  expect_true(all(is.nan(M)) && identical(dim(M), c(4L, 4L)))

  expect_warning(M <- fikkw(c(1, 2, 0, NA)), "Invalid parameters")
  expect_true(all(is.nan(M)) && identical(dim(M), c(4L, 4L)))

  expect_warning(M <- fiekw(c(0, 2, 1)), "Invalid parameters")
  expect_true(all(is.nan(M)) && identical(dim(M), c(3L, 3L)))

  expect_warning(M <- fimc(c(1, -1, 1)), "Invalid parameters")
  expect_true(all(is.nan(M)) && identical(dim(M), c(3L, 3L)))

  expect_warning(M <- fikw(c(1, Inf)), "Invalid parameters")
  expect_true(all(is.nan(M)) && identical(dim(M), c(2L, 2L)))

  expect_warning(M <- fibeta(c(1, -0.5)), "Invalid parameters")
  expect_true(all(is.nan(M)) && identical(dim(M), c(2L, 2L)))
})
