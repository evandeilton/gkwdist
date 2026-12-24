# tests/testthat/test-large-gamma.R
# CDFs and quantiles of the families with a Beta(gamma, delta + 1) kernel when
# gamma is very large.
#
# F(x) = I_z(gamma, delta + 1), and with a large gamma the mass sits within
# about (delta + 1) / gamma of z = 1. Every value then depends on 1 - z, which
# is taken from -expm1() and passed to the reflected I_{1-z}(delta + 1, gamma).
# References: mpmath betainc at 400 digits for ordinary gamma; for
# gamma >= 1e19 the exact limit 1 - X = T / gamma, T ~ Gamma(delta + 1),
# whose relative error is O((delta + 1) / gamma).

expect_rel <- function(got, ref, tol = 1e-13, info = NULL) {
  expect_true(all(abs(got / ref - 1) <= tol), info = paste(info, format(got, digits = 17)))
}

# MockJurors gkw fit, one row
a <- 1.0788249308740432; b <- 4.7604773584791937e-26; g <- 7.2580212250024047e+54
d <- 11477.055220534205; l <- 2.7249213901723821e-53

test_that("pgkw matches the reference in both tails at gamma = 7.3e54", {
  expect_rel(pgkw(0.6207089, a, b, g, d, l), 0.24999994479427409)
  expect_rel(pgkw(0.6207089, a, b, g, d, l, lower.tail = FALSE), 0.75000005520572591)
  # 2.6 sd into the lower tail the CDF has condition number about 310 in gamma,
  # delta and lambda: one ulp of an argument moves it by 5e-14
  expect_rel(pgkw(0.3, a, b, g, d, l), 0.0047430116198292890, tol = 1e-12)
})

test_that("qgkw matches the reference at gamma = 7.3e54", {
  expect_rel(qgkw(c(0.05, 0.25, 0.5), a, b, g, d, l),
             c(0.44270214582332588, 0.62070893331813571, 0.74805804436203283))
})

test_that("dgkw(log = TRUE) keeps its digits at gamma = 7.3e54", {
  # The kernel's terms reach 1.4e6 here; the log density has slope about 280
  # in log(1 - z), so one ulp of gamma, delta or lambda moves it by 4e-14.
  expect_lt(abs(dgkw(0.3, a, b, g, d, l, log = TRUE) - (-2.2430490322608776)), 1e-12)
})

test_that("the lower tail is 0 where the upper tail is 1", {
  expect_identical(pgkw(0.3, 87.650525423645291, 2.0013938603065194e-19, 5.887412240648501e+52,
                        3.8161277868150809, 1.03816962725042e-38), 0)
  expect_identical(pgkw(0.3, 44.80888309052137, 1.3693280737018315e+25, 1.2771856162552476e+49,
                        0, 0.00046941932844969236), 0)
  expect_identical(pmc(0.5, 4.7205276396948331e+32, 0.0011992252310181236,
                       7.0982787416796573e-17), 0)
})

test_that("quantiles at large gamma invert the CDF", {
  expect_rel(qgkw(0.25, 0.81198105170144552, 2.8759205973276502e+26, 6.6612966585477816e+19,
                  1.5556991339788684, 3493.1354347076021), 3.4188854401769256e-31)
  # 1 - X is about T / gamma: 8.7e-43, 6.4e-33, 1.5e-52, so the double is 1
  expect_identical(qgkw(0.05, 0.025806812852095136, 4.0360366006069377e-20,
                        1.2789221511398562e+44, 54230.011848033282, 9.477970382842184e-09), 1)
  expect_identical(qbeta_(0.05, 3.4497521891141319e+42, 0), 1)
  expect_identical(qbeta_(0.05, 4.7205276396948331e+32, 0.0011992252310181236), 1)
  expect_identical(qbeta_(0.05, 5.887412240648501e+52, 3.8161277868150809), 1)
})

test_that("Beta quantiles where R's qbeta fails in one orientation", {
  # Beta(g, 1): the quantile is p^(1/g) in closed form
  gg <- 537864.42615202465
  expect_rel(qbeta_(1e-300, gg, 0), exp(log(1e-300) / gg), tol = 1e-14)
  # below the smallest subnormal the quantile is 0
  expect_identical(qbeta_(c(0.05, 0.5, 0.95), 3.6031605695378681e-11, 0), c(0, 0, 0))
  # deep log tails, against mpmath at 80 digits; R's qbeta warns about its own
  # failed attempt before the root is solved here
  expect_rel(suppressWarnings(qbeta_(pbeta(0.3, 1e5, 5, log.p = TRUE), 1e5, 4, log.p = TRUE)),
             0.3, tol = 1e-12)
  expect_rel(suppressWarnings(qmc(c(-700, -2000), 7594.451, 37.93333, 134.6345, log.p = TRUE)),
             c(0.99916782407957703, 0.99786655419905940), tol = 1e-14)
})

test_that("small second shape with gamma >= 1e10 follows the Gamma limit", {
  # log-scale CDF near x = 1, against mpmath; one ulp of x moves it by 4e-13
  expect_rel(pbkw(0.99793016584147718, 0.94112687544635443, 7.9639912004687705,
                  2.5628216539466183e24, 0.3392867112300699, log.p = TRUE),
             -663.25633719075529, tol = 2e-12)
  expect_rel(qbkw(exp(-663.25633719075529), 0.94112687544635443, 7.9639912004687705,
                  2.5628216539466183e24, 0.3392867112300699),
             0.99793016584147718, tol = 1e-13)
  expect_rel(qbkw(-578.50634584487852, 0.63499115081511626, 7.9466172806387583,
                  1.2516892130980927e33, 0.1060890010335498, log.p = TRUE),
             0.99976016600259, tol = 1e-12)
  # exact x = 1 - t; reference from the series at 420 digits
  t <- 1 - (1 - 700 / 1e16)
  expect_rel(pbkw(1 - t, 1, 1, 1e16, 0.3392867, log.p = TRUE),
             -698.21332522687737, tol = 1e-13)
})

test_that("CDFs at shapes near the double limits are values, not NaN", {
  # Beta(1, 1e300 + 1) at 0.25: lower 1, upper exp(-2.876821e299)
  v <- suppressWarnings(c(pmc(0.5, 1, 1e300, 2), pmc(0.5, 1, 1e300, 2, lower.tail = FALSE),
                          pmc(0.5, 1, 1e300, 2, log.p = TRUE)))
  expect_equal(v, c(1, 0, 0))
  expect_rel(pmc(0.5, 1, 1e300, 2, lower.tail = FALSE, log.p = TRUE), 1e300 * log(0.75),
             tol = 1e-13)
  # both shapes near DBL_MAX: a point mass at 1/2
  v <- suppressWarnings(c(pmc(1e-200, 1.79e308, 1.79e308, 2), pmc(0.9, 1.79e308, 1.79e308, 2),
                          pbkw(1e-300, 2, 0.5, 1.79e308, 1.79e308, lower.tail = FALSE)))
  expect_equal(v, c(0, 1, 1))
})

test_that("Beta quantiles at extreme shapes return the root, not NaN", {
  expect_equal(qbeta_(c(0.5, 0.5), c(1e308, 1.5e308), 1), c(1, 1))
  expect_equal(qbeta_(1 - 2^-53, c(1e-300, 1e-300), c(1e300, 1e10)), c(0, 0))
  # Beta(g, 1) with tiny g: closed form y = (1 - e^-50)^(1/g)
  g1 <- 2.8496242809262388e-25
  expect_rel(suppressWarnings(qbeta_(-50, g1, 0, lower.tail = FALSE, log.p = TRUE)),
             exp(log1p(-exp(-50)) / g1), tol = 1e-14)
  # second shape near DBL_MAX: Beta(1, b) has the root -expm1(log(1 - p) / b)
  expect_rel(qbeta_(-700, 1, 1e308 - 1, lower.tail = FALSE, log.p = TRUE), 7e-306, tol = 1e-14)
  expect_rel(qbeta_(0.5, 1, 8e307 - 1), log(2) / 8e307, tol = 1e-12)
  # tiny first shape with b near DBL_MAX, against mpmath
  expect_rel(suppressWarnings(qbeta_(-1e4, 1e-300, 1e308 - 1, lower.tail = FALSE, log.p = TRUE)),
             9.3000865856038649e-305, tol = 1e-13)
  # subnormal root, against mpmath; the log-scale floor is |log y| eps = 1.6e-13
  expect_rel(qbeta_(1e-300, 0.97686499218109135, 3.9853688323838092),
             1.5636271880680061e-308, tol = 2e-13)
})

# Seeded log-uniform scan over all seven families
scan_pars <- function(n, seed) {
  set.seed(seed)
  lu <- function(n, lo, hi) 10^runif(n, lo, hi)
  data.frame(alpha = lu(n, -2, 2), beta = lu(n, -30, 30), gamma = lu(n, -30, 60),
             delta = ifelse(runif(n) < 0.2, 0, lu(n, -3, 6)), lambda = lu(n, -60, 30))
}
families <- list(
  gkw  = list(p = pgkw,   q = qgkw,   par = c("alpha", "beta", "gamma", "delta", "lambda")),
  bkw  = list(p = pbkw,   q = qbkw,   par = c("alpha", "beta", "gamma", "delta")),
  kkw  = list(p = pkkw,   q = qkkw,   par = c("alpha", "beta", "delta", "lambda")),
  ekw  = list(p = pekw,   q = qekw,   par = c("alpha", "beta", "lambda")),
  mc   = list(p = pmc,    q = qmc,    par = c("gamma", "delta", "lambda")),
  kw   = list(p = pkw,    q = qkw,    par = c("alpha", "beta")),
  beta = list(p = pbeta_, q = qbeta_, par = c("gamma", "delta")))
# Spacing of the double grid next to x, below or above it
grid_step <- function(x, down) {
  if (x == 0) return(if (down) 0 else 4.9406564584124654e-324)
  e <- floor(log2(x)); if (down && x == 2^e) e <- e - 1
  max(2^(e - 52), 4.9406564584124654e-324)
}

test_that("both tails, quantiles and NaN-freedom hold over the parameter scan", {
  n <- if (identical(Sys.getenv("NOT_CRAN"), "true")) 1500L else 300L
  P <- scan_pars(n, 20261221L)
  ys <- c(0.05, 0.3, 0.5, 0.7, 0.95); ps <- c(0.05, 0.25, 0.5, 0.75, 0.95)
  for (f in names(families)) {
    fm <- families[[f]]
    bad_comp <- bad_inv <- bad_nan <- 0L
    for (i in seq_len(n)) {
      th <- as.list(P[i, fm$par])
      pf <- function(x, lt) suppressWarnings(do.call(fm$p, c(list(x), th, list(lower.tail = lt))))
      lo <- pf(ys, TRUE); up <- pf(ys, FALSE)
      q <- suppressWarnings(do.call(fm$q, c(list(ps), th)))
      bad_nan <- bad_nan + sum(is.na(lo) | is.na(up)) + sum(is.na(q))
      both <- !is.na(lo) & !is.na(up) & lo >= 1e-300 & up >= 1e-300
      bad_comp <- bad_comp + sum(both & abs(lo + up - 1) > 1e-12)
      for (k in seq_along(ps)) {
        if (is.na(q[k]) || q[k] < 0 || q[k] > 1) { bad_inv <- bad_inv + 1L; next }
        x <- c(max(0, q[k] - 4 * grid_step(q[k], TRUE)), min(1, q[k] + 4 * grid_step(q[k], FALSE)))
        fl <- pf(x, TRUE); fu <- pf(x, FALSE); p <- ps[k]
        # F is evaluated through log(x): for a distribution concentrated near
        # x = 1e-240 it moves in steps of up to 5e-10 between adjacent doubles,
        # which no quantile can resolve
        tol <- 1e-9
        ok <- (fl[1] - tol <= p && p <= fl[2] + tol) ||
              (fu[2] - tol <= 1 - p && 1 - p <= fu[1] + tol)
        if (!isTRUE(ok)) bad_inv <- bad_inv + 1L
      }
    }
    expect_identical(bad_comp, 0L, info = paste(f, "tail complement"))
    expect_identical(bad_inv, 0L, info = paste(f, "inversion"))
    expect_identical(bad_nan, 0L, info = paste(f, "NaN"))
  }
})
