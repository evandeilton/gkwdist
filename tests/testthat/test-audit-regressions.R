# tests/testthat/test-audit-regressions.R
# Regression tests for mathematical, numerical, and contract issues identified
# during the full-package audit of gkwdist (v1.1.7).

test_that("B1: ll* returns +Inf for NA/NaN data even at Uniform(0,1) parameters", {
  expect_identical(llkkw(c(1, 1, 0, 1), c(0.5, NA)), Inf)
  expect_identical(llkkw(c(1, 1, 0, 1), c(0.5, NaN)), Inf)
  expect_identical(llbkw(c(1, 1, 1, 0), c(0.5, NA)), Inf)
  expect_identical(llekw(c(1, 1, 1), c(0.5, NA)), Inf)
  expect_identical(llmc(c(1, 0, 1), c(0.5, NA)), Inf)
  expect_identical(llgkw(c(1, 1, 1, 0, 1), c(0.5, NA)), Inf)
  expect_identical(llkw(c(1, 1), c(0.5, NA)), Inf)
  expect_identical(llbeta(c(1, 0), c(0.5, NA)), Inf)
})

test_that("B2: analytical Hessians avoid catastrophic cancellation in tails", {
  # Ground truth computed with 80-digit arbitrary precision (mpmath):
  # EKw H[alpha, beta] at x = 0.1, beta = 2.5, lambda = 1.8
  expect_equal(hsekw(c(15, 2.5, 1.8), 0.1)[1, 2], -3.2236191302e-15, tolerance = 1e-10)
  expect_equal(hsekw(c(16, 2.5, 1.8), 0.1)[1, 2], -3.2236191302e-16, tolerance = 1e-10)
  expect_equal(hsekw(c(25, 2.5, 1.8), 0.1)[1, 2], -3.2236191302e-25, tolerance = 1e-10)

  # GKw H[alpha, lambda] at x = 0.9, alpha = 2, gamma = 1.5, delta = 2, lambda = 1.8
  expect_equal(hsgkw(c(2, 20, 1.5, 2, 1.8), 0.9)[1, 5], 8.44211626e-14, tolerance = 1e-8)
  expect_equal(hsgkw(c(2, 30, 1.5, 2, 1.8), 0.9)[1, 5], 7.76387612e-21, tolerance = 1e-8)
  expect_equal(hsgkw(c(2, 50, 1.5, 2, 1.8), 0.9)[1, 5], 4.86406496e-35, tolerance = 1e-8)

  # Nesting parity of GKw vs EKw, BKw, KKw in the cancellation regime
  Hg_ekw <- hsgkw(c(25, 2.5, 1, 0, 1.8), 0.1)
  expect_equal(Hg_ekw[c(1, 2, 5), c(1, 2, 5)], hsekw(c(25, 2.5, 1.8), 0.1), tolerance = 1e-12)

  Hg_bkw <- hsgkw(c(25, 2.5, 1.8, 0.5, 1), 0.1)
  expect_equal(Hg_bkw[1:4, 1:4], hsbkw(c(25, 2.5, 1.8, 0.5), 0.1), tolerance = 1e-12)

  Hg_kkw <- hsgkw(c(2, 50, 1, 2, 1.8), 0.9)
  expect_equal(Hg_kkw[-3, -3], hskkw(c(2, 50, 2, 1.8), 0.9), tolerance = 1e-12)

  # Degenerate exactness: beta = 1 => dQ/dalpha = 0, lambda = 1 => dV/dbeta = 0
  expect_equal(hsekw(c(2, 1, 3), 0.3)[1, 1], 1 / 4, tolerance = 1e-14)
  expect_equal(hsgkw(c(2, 1.0001, 1.5, 2, 1.0001), 0.5),
               t(hsgkw(c(2, 1.0001, 1.5, 2, 1.0001), 0.5)), tolerance = 0)

  # Pre-commit review blockers:
  # 1) log_v_beta == 0 with |lambda - 1| < 0.05 (gkw_phi_1m_cu_over_1m1muc)
  x_ext <- c(0.01, 0.5, 0.9)
  Hg_l102 <- hsgkw(c(200, 2, 1.5, 2, 1.02), x_ext)
  expect_true(all(is.finite(Hg_l102)))
  expect_identical(Hg_l102, t(Hg_l102))
  Hk_l102 <- hskkw(c(200, 2, 2, 1.02), x_ext)
  expect_true(all(is.finite(Hk_l102)))

  # 2) -708.4 <= log_x_alpha < -355 with small lambda (dV_dbeta 0 * Inf guard)
  Hg_v2 <- hsgkw(c(100, 2, 1.5, 1, 0.1), 0.018)
  expect_true(all(is.finite(Hg_v2)))
  expect_true(all(is.finite(hskkw(c(100, 2, 1, 0.1), 0.018))))
  expect_true(all(is.finite(hsgkw(c(87, 2, 1.5, 2, 0.1), x_ext))))
  expect_true(all(is.finite(hskkw(c(87, 2, 2, 0.1), x_ext))))

  # 3) Small u < 0.1 with c = 1 + 2^-50 (cu - u cancellation in gkw_phi_1m_cu_over_1m1muc)
  u <- 0.05
  exact_slope <- -(log(u)^2 / (1 - u)) * ((1 - u) * log(1 - u) + u) / u
  eps <- 2^-50
  lam <- 1e16 + 1
  dQ_da <- -(hsekw(c(1, 1 + eps, lam), u)[1, 1] -
             hsekw(c(1, 1 + eps, 1), u)[1, 1]) / (lam - 1)
  expect_equal(dQ_da / eps, exact_slope, tolerance = 1e-12)

  # 4) Premature exp() overflow in dQ_dalpha when 2*log(-log_xi) is negative
  He_big <- hsekw(c(1e-150, 0.01, 2), 1 - 1e-15)
  expect_true(all(is.finite(He_big)))
  expect_equal(He_big[1, 1], 9.77333e297, tolerance = 1e-4)
})

test_that("B3: dbeta_, llbeta, and grbeta use log1p(-x) without cancellation near 0", {
  x <- 1e-18
  d <- 1e18
  expect_equal(dbeta_(x, 1, d, log = TRUE),
               stats::dbeta(x, 1, d + 1, log = TRUE), tolerance = 1e-12)
  expect_equal(llbeta(c(1, d), x), llmc(c(1, d, 1), x), tolerance = 1e-12)
  expect_equal(grbeta(c(1, d), x)[2], grmc(c(1, d, 1), x)[2], tolerance = 1e-12)
})

test_that("B4: gkw_pbeta preserves full accuracy for large symmetric parameters", {
  # Ground truth: -1604.967503966623 (1e8) and -1604.954703846633 (1e14)
  expect_equal(
    pbeta_(0.498, 1e8, 1e8 - 1, log.p = TRUE),
    stats::pbeta(0.498, 1e8, 1e8, log.p = TRUE),
    tolerance = 1e-13
  )
  expect_equal(
    pbeta_(0.499998, 1e14, 1e14 - 1, log.p = TRUE),
    stats::pbeta(0.499998, 1e14, 1e14, log.p = TRUE),
    tolerance = 1e-13
  )
})

test_that("B5: pmc and qmc stay accurate in the deep upper tail on the log scale", {
  expect_equal(
    pmc(1 - 1e-16, 1.5, 2, 0.8, lower.tail = TRUE, log.p = TRUE),
    pgkw(1 - 1e-16, 1, 1, 1.5, 2, 0.8, lower.tail = TRUE, log.p = TRUE),
    tolerance = 1e-12
  )
  expect_equal(
    pmc(1 - 1e-15, 1.5, 2, 0.01, lower.tail = TRUE, log.p = TRUE),
    pgkw(1 - 1e-15, 1, 1, 1.5, 2, 0.01, lower.tail = TRUE, log.p = TRUE),
    tolerance = 1e-12
  )
  expect_equal(
    pmc(0.99, 2, 1, 1e-322, lower.tail = FALSE, log.p = TRUE),
    pgkw(0.99, 1, 1, 2, 1, 1e-322, lower.tail = FALSE, log.p = TRUE),
    tolerance = 1e-12
  )
  expect_equal(
    qmc(-750, 1, 0, 1e-308, lower.tail = FALSE, log.p = TRUE),
    1.0,
    tolerance = 1e-12
  )
})

test_that("B6: zero coefficients are guarded against 0*Inf and hsmc avoids v*v underflow", {
  expect_equal(
    hsmc(c(2, 2, 1e-148), 1 - 1e-15)[3, 3],
    hsgkw(c(1, 1, 2, 2, 1e-148), 1 - 1e-15)[5, 5],
    tolerance = 1e-12
  )
  expect_equal(hskw(c(1e-150, 1), 1 - 1e-10)[1, 1], 1e300, tolerance = 1e-12)
  expect_equal(hsmc(c(2, 0, 1e-150), 1 - 1e-15)[3, 3], 1e300, tolerance = 1e-12)

  expect_equal(
    dkw(1 - 1e-15, 1e-310, 1, log = TRUE),
    dgkw(1 - 1e-15, 1e-310, 1, 1, 0, 1, log = TRUE),
    tolerance = 1e-12
  )
  expect_equal(
    llkw(c(1e-310, 1), 1 - 1e-15),
    llgkw(c(1e-310, 1, 1, 0, 1), 1 - 1e-15),
    tolerance = 1e-12
  )
  expect_equal(
    llekw(c(1e-310, 1, 1), 1 - 1e-15),
    llgkw(c(1e-310, 1, 1, 0, 1), 1 - 1e-15),
    tolerance = 1e-12
  )
})

test_that("B7 & B9: gkwgetstartvalues validates inputs, handles U-shaped Kw, and leaves .Random.seed untouched", {
  expect_error(gkwgetstartvalues(factor(c(0.2, 0.5)), "kw"), "'x' must be numeric")
  expect_error(gkwgetstartvalues(c(TRUE, FALSE), "kw"), "'x' must be numeric")
  expect_error(gkwgetstartvalues("0.5", "kw"), "'x' must be numeric")
  expect_error(gkwgetstartvalues(c(0.2, 0.5), family = NA_character_), "'family'")
  expect_error(gkwgetstartvalues(c(0.2, 0.5), "kw", n_starts = NA_integer_), "'n_starts'")
  expect_error(gkwgetstartvalues(c(0.2, 0.5), "kw", n_starts = 0), "'n_starts'")
  expect_error(gkwgetstartvalues(c(0.2, 0.5), "kw", n_starts = -5), "'n_starts'")
  expect_error(gkwgetstartvalues(c(0.2, 0.5), "kw", n_starts = Inf), "'n_starts'")

  # U-shaped Kw(0.3, 0.3) previously returned alpha ~ 2.2 (Simpson-51 error)
  set.seed(123)
  x_u <- rkw(2000, 0.3, 0.3)
  sv <- gkwgetstartvalues(x_u, "kw")
  expect_lt(abs(sv["alpha"] - 0.3), 0.15)
  expect_lt(abs(sv["beta"] - 0.3), 0.15)

  # Must NOT create .Random.seed in a fresh state
  had_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  if (had_seed) saved_seed <- get(".Random.seed", envir = .GlobalEnv)
  on.exit({
    if (had_seed) assign(".Random.seed", saved_seed, envir = .GlobalEnv)
    else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      rm(".Random.seed", envir = .GlobalEnv)
    }
  }, add = TRUE)
  if (had_seed) rm(".Random.seed", envir = .GlobalEnv)
  invisible(gkwgetstartvalues(seq(0.1, 0.9, length.out = 20), "kw"))
  expect_false(exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE))
})

test_that("M1, M2, M3: rgkw(0, numeric(0)), r*(numeric(0)), and Inf-param warnings are consistent", {
  expect_silent(v <- rgkw(0, numeric(0)))
  expect_identical(v, numeric(0))

  for (fn in list(rgkw, rbkw, rkkw, rekw, rmc, rkw, rbeta_)) {
    expect_identical(fn(numeric(0)), numeric(0))
    expect_identical(fn(integer(0)), numeric(0))
  }

  # Inf parameters warn once per call consistently across all 7 d*/p*/q* families
  fams <- list(
    list(d = dgkw,   p = pgkw,   q = qgkw,   bad = list(Inf, 3, 1, 0, 1)),
    list(d = dbkw,   p = pbkw,   q = qbkw,   bad = list(Inf, 3, 1, 0)),
    list(d = dkkw,   p = pkkw,   q = qkkw,   bad = list(Inf, 3, 0, 1)),
    list(d = dekw,   p = pekw,   q = qekw,   bad = list(Inf, 3, 1)),
    list(d = dmc,    p = pmc,    q = qmc,    bad = list(Inf, 0, 1)),
    list(d = dkw,    p = pkw,    q = qkw,    bad = list(Inf, 3)),
    list(d = dbeta_, p = pbeta_, q = qbeta_, bad = list(Inf, 3))
  )
  for (f in fams) {
    expect_warning(vd <- do.call(f$d, c(list(0.5), f$bad)), "invalid parameters")
    expect_identical(vd, 0)
    expect_warning(vp <- do.call(f$p, c(list(0.5), f$bad)), "NAs produced")
    expect_true(is.na(vp))
    expect_warning(vq <- do.call(f$q, c(list(0.5), f$bad)), "NAs produced")
    expect_true(is.na(vq))
  }
})

test_that("M4: .shape_like preserves ts, named matrices, and recycled parameter attributes", {
  ts_x <- stats::ts(c(0.2, 0.5, 0.8), start = 2020, frequency = 4)
  out_ts <- dkw(ts_x, 2, 3)
  expect_identical(attributes(out_ts), attributes(stats::dbeta(ts_x, 2, 3)))

  m <- matrix(c(0.1, 0.3, 0.5, 0.7), 2, 2)
  names(m) <- letters[1:4]
  out_m <- dkw(m, 2, 3)
  expect_identical(dim(out_m), c(2L, 2L))
  expect_identical(names(out_m), letters[1:4])

  a_mat <- matrix(1:4, 2, 2)
  expect_identical(dim(dkw(0.5, a_mat, 2)), c(2L, 2L))
  expect_identical(names(dkw(0.5, c(a = 1, b = 2), 2)), c("a", "b"))
})

test_that("M5: trigamma difference in Hessians and log(a)+lbeta(a,b) avoid cancellation", {
  for (g in c(1e8, 1e12, 1e15)) {
    exact <- 1 / g^2 + 1 / (g + 1)^2
    expect_equal(hsbeta(c(g, 1), 0.99)[1, 1], exact, tolerance = 1e-13)
    expect_equal(hsmc(c(g, 1, 1), 0.99)[1, 1], exact, tolerance = 1e-13)
    expect_equal(hsbkw(c(1, 1, g, 1), 0.99)[3, 3], exact, tolerance = 1e-13)
    expect_equal(hsgkw(c(1, 1, g, 1, 1), 0.99)[3, 3], exact, tolerance = 1e-13)
  }

  # Non-integer delta = 1.5 at g = 1e12 (asymptotic Bernoulli difference)
  g <- 1e12; d <- 1.5; s <- d + 1
  exact_asym <- s / (g * (g + s)) + s * (2 * g + s) / (2 * g^2 * (g + s)^2)
  expect_equal(hsbeta(c(g, d), 0.5)[1, 1], exact_asym, tolerance = 1e-12)

  # Extreme a, s >= 1e160 where u * v would underflow if multiplied left-to-right
  expect_equal(hsbeta(c(1e160, 1e160), 0.5)[1, 1], 5e-161, tolerance = 1e-12)
  expect_equal(hsbeta(c(1e200, 1e200), 0.5)[1, 1], 5e-201, tolerance = 1e-12)
  expect_equal(hsbeta(c(1e200, 1e200), 0.5)[2, 2], 5e-201, tolerance = 1e-12)

  # M3: -log(a) - lbeta(a, b) cancellation at tiny gamma = 1e-16
  # Exact (80-digit mpmath): -2.30108509e-13
  expect_equal(
    pmc(1e-10, 1e-16, 2, 100, lower.tail = TRUE, log.p = TRUE),
    -2.30108509e-13,
    tolerance = 1e-7
  )
})
