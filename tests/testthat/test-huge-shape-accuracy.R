# tests/testthat/test-huge-shape-accuracy.R
# Samplers, score functions, densities, Beta quantiles, Fisher information and
# distributional moments when a shape parameter is very large or very small.
# References: mpmath at 60-700 digits at the exact double arguments; for Beta
# shapes of 1e18 and above the Cornish-Fisher expansion of the quantile, whose
# next term is below 1e-30. Tolerances leave a margin of 10 or more over the
# errors attained.

rel_err <- function(got, ref) abs(got / ref - 1)

# ---- Samplers ----------------------------------------------------------------

ks_p <- function(x, cdf, ...) stats::ks.test(x, cdf, ...)$p.value

test_that("rgkw follows pgkw at gamma = 7.3e54", {
  a <- 1.0788249308740432; b <- 4.7604773584791937e-26; g <- 7.2580212250024047e+54
  d <- 11477.055220534205; l <- 2.7249213901723821e-53
  set.seed(101)
  x <- rgkw(2000, a, b, g, d, l)
  expect_identical(mean(x == 1), 0)
  expect_gt(ks_p(x, function(q) pgkw(q, a, b, g, d, l)), 1e-3)
})

test_that("rmc(gamma = 1e20, lambda = 1e-20) is Uniform(0, 1)", {
  set.seed(102)
  x <- rmc(2000, 1e20, 0, 1e-20)
  expect_identical(mean(x == 1), 0)
  expect_gt(ks_p(x, "punif"), 1e-3)
})

test_that("rbkw follows pbkw at gamma = 1e20", {
  set.seed(103)
  x <- rbkw(2000, 1, 50, 1e20, 0)
  expect_identical(mean(x == 1), 0)
  expect_gt(ks_p(x, function(q) pbkw(q, 1, 50, 1e20, 0)), 1e-3)
})

test_that("rmc and rgkw keep their law for gamma from 1e15 to 1e18", {
  set.seed(104)
  for (g in c(1e15, 1e16, 1e18)) {
    x <- rmc(2000, g, 0, 1 / g)          # Uniform(0, 1) for every g
    expect_identical(mean(x == 1), 0, info = g)
    expect_gt(ks_p(x, "punif"), 1e-3)
    y <- rgkw(2000, 1, 2, g, 0, 1 / g)
    expect_identical(mean(y == 1), 0, info = g)
    expect_gt(ks_p(y, function(q) pgkw(q, 1, 2, g, 0, 1 / g)), 1e-3)
  }
})

# ---- Score functions -----------------------------------------------------------

test_that("the gamma score keeps its digits when gamma dominates delta", {
  # x sits at the root of the gamma score, so the score is small next to its terms
  d <- 0.5
  expect_lt(abs(grbeta(c(1e14, d), 0.999999999999985)[1] - (-1.1989167560236884e-17)),
            1e-13 * (d + 1) / 1e14)
  expect_lt(abs(grmc(c(1e14, d, 0.7), 0.9999999999999786)[1] - (-8.8693731393789516e-19)),
            1e-13 * (d + 1) / 1e14)
  expect_lt(abs(grbkw(c(1.5, 2, 1e12, d), 0.9999991835032525)[3] - (-1.7450803669564491e-22)),
            1e-13 * (d + 1) / 1e12)
  expect_lt(abs(grgkw(c(1.5, 2, 1e12, d, 0.7), 0.999999024099689)[3] - (-1.1281288994710354e-22)),
            1e-13 * (d + 1) / 1e12)
  expect_lt(rel_err(grbeta(c(1e14, d), 0.999999999999985)[2], -0.36817553669940111), 1e-12)
})

test_that("grmc and grgkw stay finite at lambda = 1e-300 next to x = 1", {
  x <- 1 - 1e-15
  g <- grmc(c(2, 1, 1e-300), x)
  expect_lt(rel_err(g[1], -0.83333333333333333), 1e-13)
  # the delta and lambda terms carry the rounding of the subnormal lambda * log(x)
  expect_lt(rel_err(g[2], 724.48177055722125), 1e-8)
  expect_lt(rel_err(g[3], -1.9999999999999999e+300), 1e-8)
  expect_lt(max(rel_err(grgkw(c(1, 1, 2, 1, 1e-300), x),
                        c(-2.0, 68.079151984681816, -0.83333333333333333,
                          724.48177055722125, -1.9999999999999999e+300))), 1e-12)
})

# ---- Densities and log-likelihoods ----------------------------------------------

test_that("every Beta-kernel density keeps its digits at Beta(1e16, 1e10 + 1)", {
  x <- 0.999999000001                       # the mode
  ref <- 24.409498989708308
  tol <- 1e-13
  expect_lt(rel_err(dbeta_(x, 1e16, 1e10, log = TRUE), ref), tol)
  expect_lt(rel_err(-llbeta(c(1e16, 1e10), x), ref), tol)
  expect_lt(rel_err(dmc(x, 1e16, 1e10, 1, log = TRUE), ref), tol)
  expect_lt(rel_err(-llmc(c(1e16, 1e10, 1), x), ref), tol)
  expect_lt(rel_err(dbkw(x, 1, 1, 1e16, 1e10, log = TRUE), ref), tol)
  expect_lt(rel_err(-llbkw(c(1, 1, 1e16, 1e10), x), ref), tol)
  expect_lt(rel_err(dgkw(x, 1, 1, 1e16, 1e10, 1, log = TRUE), ref), tol)
  expect_lt(rel_err(-llgkw(c(1, 1, 1e16, 1e10, 1), x), ref), tol)
})

test_that("-ll equals the summed log densities at huge shapes", {
  x <- qbeta_(c(0.1, 0.3, 0.5, 0.7, 0.9), 1e16, 1e10)
  expect_equal(-llbeta(c(1e16, 1e10), x), sum(dbeta_(x, 1e16, 1e10, log = TRUE)),
               tolerance = 1e-14)
  expect_equal(-llmc(c(1e16, 1e10, 2), sqrt(x)), sum(dmc(sqrt(x), 1e16, 1e10, 2, log = TRUE)),
               tolerance = 1e-14)
  expect_equal(-llbkw(c(2, 3, 1e16, 1e10), x), sum(dbkw(x, 2, 3, 1e16, 1e10, log = TRUE)),
               tolerance = 1e-14)
  expect_equal(-llgkw(c(2, 3, 1e16, 1e10, 0.5), x), sum(dgkw(x, 2, 3, 1e16, 1e10, 0.5, log = TRUE)),
               tolerance = 1e-14)
})

# ---- Beta quantiles at huge shapes ------------------------------------------------

test_that("qbeta_ is correctly rounded to a few ulps for shapes of 1e18 and above", {
  expect_lt(max(rel_err(qbeta_(c(0.01, 0.5, 0.99), 1e30, 3e30 - 1),
                        c(0.24999999999999951, 0.25000000000000002, 0.25000000000000052))), 1.5e-15)
  expect_lt(max(rel_err(qbeta_(c(1e-10, 0.5, 0.9999999), 1e18, 1e18 - 1),
                        c(0.49999999775092635, 0.5, 0.50000000183824345))), 1.5e-15)
  expect_equal(qbeta_(c(0.01, 0.5, 0.99), 1e100, 1e100 - 1), c(0.5, 0.5, 0.5), tolerance = 1e-15)
})

test_that("qbeta_ at huge shapes raises no warning", {
  expect_silent(qbeta_(c(0.01, 0.99), 1e90, 1e90 - 1))
})

test_that("upper-tail quantiles hold when delta is far above gamma", {
  # the root sits at gamma / delta, to within the Gaussian spread 1 / sqrt(gamma)
  expect_lt(rel_err(qbeta_(1e-5, 1e30, 1e200, lower.tail = FALSE), 1e-170), 1e-13)
  expect_lt(rel_err(qbeta_(1e-300, 1e18, 1e300, lower.tail = FALSE), 1.000000037e-282), 1e-9)
  expect_lt(rel_err(qmc(0.99999, 1e30, 1e200, 1), 1e-170), 1e-13)
  expect_lt(rel_err(qgkw(0.9999, 2, 3, 1e30, 1e200, 1.5), qgkw(0.5, 2, 3, 1e30, 1e200, 1.5)), 1e-12)
})

# ---- Fisher information ------------------------------------------------------------

test_that("fiekw reaches small beta and warns when the quadrature falls short", {
  expect_lt(rel_err(fiekw(c(1, 1e-6, 2))[1, 1], 2.6902786419029756e-11), 1.5e-12)
  expect_warning(v <- fiekw(c(1, 1e-15, 2)), "tolerance")
  expect_lt(rel_err(v[1, 1], 6.8349315345804022e-29), 1e-3)
})

# ---- distributional moments --------------------------------------------------------

test_that("mean() and variance() are right for concentrated distributions", {
  skip_if_not_installed("distributional")
  variance <- distributional::variance
  tol <- 1e-12
  expect_lt(rel_err(mean(dist_mc(1e14, 1e14, 1)), 0.4999999999999975), 1e-13)
  expect_lt(rel_err(mean(dist_mc(1e16, 1e16, 1)), 0.49999999999999997), 1e-13)
  expect_lt(rel_err(variance(dist_mc(1e15, 1e15, 1)), 1.2499999999999987e-16), tol)
  expect_lt(rel_err(variance(dist_mc(1e8, 1e8, 1e8)), 4.9999999931852802e-25), tol)
  expect_lt(rel_err(variance(dist_bkw(1, 1, 1e30, 1)), 1.9999999999999999e-60), tol)
  expect_lt(rel_err(variance(dist_kw(1e16, 1e16)), 1.6449340668482138e-32), tol)
  expect_lt(rel_err(mean(dist_beta_(1e308, 1e308)), 0.5), 1e-15)
  expect_lt(rel_err(variance(dist_beta_(1e110, 1e110)), 1.25e-111), 1e-14)
  expect_lt(rel_err(variance(dist_beta_(1e160, 1e160)), 1.25e-161), 1e-14)
  expect_silent(v <- variance(dist_gkw(1, 1, 1e20, 1e20, 1)))
  expect_lt(rel_err(v, 1.25e-21), tol)
  expect_lt(rel_err(variance(dist_ekw(1e12, 2, 0.05)), 4.0063456815667621e-22), tol)
  expect_lt(rel_err(variance(dist_kkw(1e12, 2, 1, 0.05)), 5.0007030806636261e-22), tol)
})

test_that("variance() resolves spreads that every quantile rounds away", {
  skip_if_not_installed("distributional")
  variance <- distributional::variance
  tol <- 1e-12
  expect_lt(rel_err(variance(dist_kw(1e20, 2)), 1.25e-40), tol)
  expect_lt(rel_err(variance(dist_kw(1e30, 2)), 1.25e-60), tol)
  expect_lt(rel_err(variance(dist_kw(1e20, 1e20)), 1.6449340668482264e-40), tol)
  expect_lt(rel_err(variance(dist_mc(2, 1, 1e19)), 3.6111111111111111e-39), tol)
  expect_lt(rel_err(variance(dist_mc(1e20, 1, 2)), 5.0e-41), tol)
  expect_lt(rel_err(variance(dist_bkw(1e20, 1e20, 1e20, 1e20)), 1.0406844905028038e-60), tol)
  expect_lt(rel_err(variance(dist_bkw(1e30, 1e30, 1e30, 1e30)), 1.0406844905028039e-90), tol)
  expect_lt(rel_err(variance(dist_gkw(1e20, 1e20, 1e20, 1e20, 1e20)), 4.8299453279267688e-64), tol)
  expect_lt(rel_err(variance(dist_gkw(1e30, 1e30, 1e30, 1e30, 1e30)), 2.1579868977716818e-94), tol)
})

test_that("variance() with a small lambda and a huge alpha", {
  skip_if_not_installed("distributional")
  variance <- distributional::variance
  # lambda = 0.05 puts B^(1/lambda) below the smallest double over part of the mass
  expect_lt(rel_err(variance(dist_ekw(1e12, 0.05, 0.05)), 3.9130870281585856e-22), 1e-5)
  expect_lt(rel_err(variance(dist_ekw(1e12, 0.5, 0.05)), 3.9894417953226816e-22), 1e-5)
  expect_lt(rel_err(variance(dist_ekw(1e12, 2, 0.05)), 4.0063456815667621e-22), 1e-5)
  expect_lt(rel_err(variance(dist_kkw(1e12, 2, 1, 0.05)), 5.0007030806636261e-22), 1e-5)
  # lambda = 1e-3 overflows the log-space step itself
  expect_lt(rel_err(variance(dist_gkw(1e15, 1.56825399289265, 0.780253849831249,
                                      0.676394454051019, 1e-3)), 1.8892e-24), 1e-3)
})

test_that("variance() is 0 where E[X^2] underflows", {
  skip_if_not_installed("distributional")
  variance <- distributional::variance
  expect_identical(variance(dist_kw(0.01, 3162)), 0)
  expect_identical(variance(dist_kw(1, 1e181)), 0)
  expect_identical(variance(dist_mc(2, 1, 1e-170)), 0)
  expect_identical(variance(dist_mc(1e-300, 0, 1e-300)), 0)
})

test_that("mean() of dist_mc at a tiny gamma is the closed form", {
  skip_if_not_installed("distributional")
  expect_silent(m <- mean(dist_mc(1e-300, 1, 1)))
  expect_lt(rel_err(m, 5e-301), 1e-12)
})

test_that("moments at gamma = 1e9 and delta = 0.5 raise no warning", {
  skip_if_not_installed("distributional")
  variance <- distributional::variance
  expect_silent(v <- variance(dist_mc(1e9, 0.5, 1)))
  expect_lt(rel_err(v, 1.4999999917500000e-18), 1e-12)
  expect_silent(variance(dist_gkw(2, 3, 1e9, 0.5, 1)))
  expect_silent(qmc(-60, 1e9, 0.5, 1, log.p = TRUE))
})

# ---- RNG state -------------------------------------------------------------------

test_that("deterministic functions leave the RNG state alone", {
  had <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  if (had) {
    old <- get(".Random.seed", envir = globalenv())
    on.exit(assign(".Random.seed", old, envir = globalenv()))
    rm(".Random.seed", envir = globalenv())
  }
  x <- c(0.2, 0.5)
  dgkw(x, 1, 1, 1, 1, 1); pgkw(x, 1, 1, 1, 1, 1); qgkw(x, 1, 1, 1, 1, 1)
  llgkw(c(1, 1, 1, 1, 1), x); grgkw(c(1, 1, 1, 1, 1), x); hsgkw(c(1, 1, 1, 1, 1), x)
  dbeta_(x, 2, 3); llbeta(c(2, 3), x); grbeta(c(2, 3), x); hsbeta(c(2, 3), x)
  dkw(x, 2, 3); qmc(x, 2, 3, 1); pbkw(x, 1, 1, 2, 3); qekw(x, 1, 1, 2); dkkw(x, 1, 1, 2, 3)
  expect_false(exists(".Random.seed", envir = globalenv(), inherits = FALSE))
})
