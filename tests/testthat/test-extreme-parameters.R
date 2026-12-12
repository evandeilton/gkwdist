# Accuracy at extreme parameters. Reference values were computed with mpmath at
# 40 or more digits, or follow from the stated identity.

test_that("dist_* mean and variance resolve small and tail-concentrated moments", {
  skip_if_not_installed("distributional")

  cases <- list(
    list(dist_bkw(0.2, 10, 0.5, 2),              1.0885559339e-6,  3.7996989479e-10),
    list(dist_kw(1000, 0.001),                   0.99999835747,    2.3943960508e-9),
    list(dist_kkw(0.05, 2, 1, 0.1),              9.8291829966e-7,  7.464530881e-8),
    list(dist_gkw(0.05, 2, 0.5, 1, 0.1),         3.6920145386e-7,  2.8006047728e-8),
    list(dist_gkw(0.02, 0.02, 0.02, 0, 0.02),    9.9537382013e-4,  9.3662051377e-4),
    list(dist_gkw(4000, 500, 50, 20, 10),        0.99875052717,    2.5612789074e-10),
    list(dist_bkw(8000, 2000, 100, 50),          0.99906060329,    1.7257084845e-10),
    # Quantiles at log probabilities below about -300 are NaN here
    list(dist_mc(7594.451, 37.93333, 134.6345),  0.99996201798336, 3.7052585237e-11),
    list(dist_ekw(0.3, 5, 0.3),                  4.3254910792e-3,  4.3946975759e-4)
  )
  for (case in cases) {
    info <- format(case[[1]])
    expect_no_warning(m <- mean(case[[1]]))
    expect_no_warning(v <- distributional::variance(case[[1]]))
    # Ratios, because expect_equal() is absolute for targets this small
    expect_equal(m / case[[2]], 1, tolerance = 1e-9, info = info)
    expect_equal(v / case[[3]], 1, tolerance = 1e-7, info = info)
  }
})

test_that("quantile-based moments match the Mc closed form", {
  skip_if_not_installed("distributional")

  # GKw(1, 1, g, d, l) = Mc(g, d, l), whose r-th moment is a Beta ratio
  for (p in list(c(1.5, 0.5, 1.2), c(0.3, 2, 0.2), c(5, 50, 0.5))) {
    mom <- function(r) exp(lbeta(p[1] + r / p[3], p[2] + 1) - lbeta(p[1], p[2] + 1))
    d <- dist_gkw(1, 1, p[1], p[2], p[3])
    expect_equal(mean(d) / mom(1), 1, tolerance = 1e-10)
    expect_equal(distributional::variance(d) / (mom(2) - mom(1)^2), 1,
                 tolerance = 1e-9)
  }
})

test_that("expected information is accurate as lambda or gamma tends to 0", {
  ref <- c(`1e-05` = 0.444451581, `1e-06` = 0.444445158,
           `1e-07` = 0.444444516, `1e-08` = 0.444444452)
  for (l in names(ref)) {
    l0 <- as.numeric(l)
    expect_equal(fiekw(c(1.5, 2, l0))[1, 1], ref[[l]], tolerance = 5e-8)
    expect_equal(figkw(c(1.5, 2, l0, 0, 1))[1, 1], ref[[l]], tolerance = 5e-8)
    expect_equal(fibkw(c(1.5, 2, l0, 0))[1, 1], ref[[l]], tolerance = 5e-8)
    expect_equal(fikkw(c(1.5, 2, 0, l0))[1, 1], ref[[l]], tolerance = 5e-8)
  }

  # delta > 0: as gamma -> 0 the limit of I[alpha, alpha] is again 1 / alpha^2
  expect_equal(fibkw(c(1.5, 2, 1e-8, 0.7))[1, 1], 4 / 9, tolerance = 1e-6)
  expect_equal(figkw(c(1.5, 2, 1e-8, 0.7, 1.3))[1, 1], 4 / 9, tolerance = 1e-6)
})

test_that("fimc() delta-lambda element is accurate for very large gamma", {
  # -gamma * (psi(gamma + 1 + delta) - psi(gamma + 1)) / delta, where the
  # difference is log1p(delta / gamma) to double precision
  for (g in c(1e120, 1e154, 1e200)) {
    d <- 9.99e-5 * g
    expect_equal(fimc(c(g, d, 1))[2, 3], -log1p(d / g) / (d / g),
                 tolerance = 1e-14)
  }
  # The asymptotic branch starts at gamma + 1 = 1e6 and meets the Taylor branch
  for (d in c(0, 0.3, 50)) {
    expect_equal(fimc(c(999998.9, d, 1))[2, 3], fimc(c(999999.1, d, 1))[2, 3],
                 tolerance = 1e-11)
  }
})

test_that("pbeta_() log tail is accurate for subnormal x and large shapes", {
  # I_x(a, b) = x^a / (a B(a, b)) as x -> 0
  lead <- function(x, g, d) g * log(x) - log(g) - lbeta(g, d + 1)
  for (p in list(c(1e4, 1e3), c(300, 99), c(100, 1e4))) {
    for (x in c(4.9406564584124654e-324, 1e-320, 1e-310, 1e-300)) {
      expect_equal(pbeta_(x, p[1], p[2], log.p = TRUE), lead(x, p[1], p[2]),
                   tolerance = 1e-13)
    }
  }
})

test_that("pbeta_() log upper tail keeps its digits for very large delta", {
  # For gamma = 2 and n = delta + 1: S(x) = (1 - x)^n * (1 + n x)
  for (n in c(1e8, 1e10, 1e12)) {
    x <- 1500 / n
    ref <- n * log1p(-x) + log1p(n * x)
    val <- pbeta_(x, 2, n - 1, lower.tail = FALSE, log.p = TRUE)
    expect_lt(abs(val / ref - 1), 1e-10)
  }
})

test_that("Hessians stay accurate when x^alpha underflows and lambda is small", {
  expect_equal(hskkw(c(1000, 0.01, 1000, 0.01), 0.37)[2, 2], 95.4535525279715,
               tolerance = 1e-10)
  expect_equal(hsgkw(c(1000, 0.01, 0.01, 1000, 0.01), 0.37)[2, 2],
               -3.54644747202847, tolerance = 1e-9)
})

test_that("d/p/q take attributes from the same argument as base R", {
  one <- c(a = 1)
  expect_null(names(dkw(0.5, one, 2)))
  expect_null(names(stats::dbeta(0.5, one, 2)))

  named <- c(a = 1, b = 2)
  x <- c(0.2, 0.4)
  expect_identical(attributes(pkw(x, named, 2)), attributes(stats::pbeta(x, named, 2)))
  expect_identical(attributes(qkw(x, named, 2)), attributes(stats::qbeta(x, named, 2)))
  expect_identical(attributes(pkw(0.2, named, 2)), attributes(stats::pbeta(0.2, named, 2)))

  mat <- matrix(1:4, 2, 2)
  expect_null(dim(dkw((1:4) / 5, mat, 2)))
  expect_identical(dim(dkw(0.5, mat, 2)), dim(stats::dbeta(0.5, mat, 2)))
  # A plain alpha of full length hides the matrix in beta
  expect_null(dim(dkw(0.5, 1:4, mat)))
  expect_null(dim(stats::dbeta(0.5, 1:4, mat)))
})
