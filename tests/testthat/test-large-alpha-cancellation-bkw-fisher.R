# Accuracy of BKw and of the expected Fisher information when
# u = -alpha*log(x) is large, against high-precision references.

# Computed with mpmath at 200 digits (exact chain of the GKw log-density at
# lambda = 1): log-density, scores d log f / d log(theta) and Hessian
# d2 log f / d log(theta_i) d log(theta_j), upper triangle by rows, in the
# order (alpha, beta, gamma, delta). NA where delta = 0.
BKW_REF <- list(
  list(y = 0.5, par = c(1442695040888963.5, 2, 1.0000000000000001e-15, 0.5),
       logf = 0.059660101141610943282,
       g = c(-1.4191860689088559876e-16, 1.0000000000000000777e-15, 1.1649342125491684832e-15, 4.6740110027233948383e-16),
       H = c(-1.0000000000000001419, 1.9934389902195135071e-205, -1.0000000000000001419, 0.0, 0.0, 1.0000000000000000777e-15, 0.0, -0.99999999999999883507, 4.6740110027233927663e-16, 2.6020193921375964497e-16)),
  list(y = 0.5, par = c(1442695.0408889635, 2, 9.9999999999999995e-07, 0.5),
       logf = 0.059661407994074010814,
       g = c(-1.8987512417905501289e-17, 9.9999999999999995475e-7, 1.3068521092899884732e-6, 4.6740089307329599916e-7),
       H = c(-1.000000000000000019, 0.0, -1.000000000000000019, 0.0, 0.0, 9.9999999999999995475e-7, 0.0, -0.9999986931486008403, 4.6740068587436978887e-7, 2.6020190815095049965e-7)),
  list(y = 0.5, par = c(1442695040888.9634, 2, 9.9999999999999998e-13, 0.5),
       logf = 0.059660101142916489249,
       g = c(3.9835936752450747019e-17, 9.9999999999999997989e-13, 1.3068926553760969832e-12, 4.6740110027213244615e-13),
       H = c(-0.99999999999999996016, 0.0, -0.99999999999999996016, 0.0, 0.0, 9.9999999999999997989e-13, 0.0, -0.99999999999869310734, 4.6740110027192524699e-13, 2.6020193921372858779e-13)),
  list(y = 0.5, par = c(144.26950408889635, 2, 0.01, 0.5),
       logf = 0.072693383194559101165,
       g = c(-1.1752238724954877794e-16, 0.010000000000000000208, 0.012998294279905225788, 0.0046534077916689884184),
       H = c(-1.0000000000000001175, 7.4773527118018086992e-42, -1.0000000000000001175, 3.7200759760208003475e-42, -7.4773527118018079761e-44, 0.010000000000000000208, -3.7200759760207999877e-44, -0.98707116866150538575, 0.0046329205710355239019, 0.002598886207275351339)),
  list(y = 0.10000000000000001, par = c(434.29448190325189, 0.5, 0.002, 0),
       logf = 0.16031353394491512633,
       g = c(-1.0000000000000002905, 0.0020000000000000000416, -1.0013862943611201812, NA),
       H = c(-2.0000000000000002905, 0.0, -2.0000000000000002905, NA, 0.0, 0.0020000000000000000416, NA, -2.0013862943611201812, NA, NA)),
  list(y = 0.20000000000000001, par = c(6.213349345596119e+17, 0.5, 1.0000000000000001e-18, 1),
       logf = 0.13355291710698973286,
       g = c(-1.8720037679883705349e-16, 1.0000000000000000715e-18, -1.8689352397939699878e-16, 6.4493406684822648241e-19),
       H = c(-1.0000000000000001872, 0.0, -1.0000000000000001872, 0.0, 2.1404388173910185935e-196, 1.0000000000000000715e-18, 0.0, -1.0000000000000001869, 6.4493406684822648221e-19, 2.4082026052903788295e-19)),
  list(y = 0.5, par = c(14426.950408889634, 9.9999999999999998e-201, 9.9999999999999995e-08, 0.5),
       logf = -5.8491411681718270259,
       g = c(0.99900000000000000007, 9.9999999999999995475e-8, 0.99895400966869690585, 4.6740107955242470194e-8),
       H = c(-0.00099999999999999993325, 0.0, -0.00099999999999999993325, 0.0, -3.0417465060722557176e-210, 9.9999999999999995475e-8, 0.0, -0.0010459903313101954689, 4.6740105883251094457e-8, 2.6020193610748118985e-8)),
  list(y = 1e-300, par = c(10000000000000, 2, 1.4476482730108394e-16, 0.5),
       logf = 683.23771297830954851,
       g = c(-5.0476083398311327341e-18, 1.4476482730108394329e-16, 1.8413871437434300671e-16, 6.7663239561261865023e-17),
       H = c(-1.000000000000000005, -1.5947511921756108057e-204, -1.000000000000000005, 0.0, 1.6722178260867332762e-198, 1.4476482730108394329e-16, 0.0, -0.99999999999999981586, 6.7663239561261860681e-17, 3.7668088793687057851e-17))
)

# Upper triangle by rows into a symmetric 4 x 4 matrix
bkw_sym <- function(h) {
  m <- matrix(0, 4, 4)
  m[lower.tri(m, diag = TRUE)] <- h
  m <- t(m)
  m[lower.tri(m)] <- t(m)[lower.tri(m)]
  m
}

test_that("dbkw and llbkw match the high-precision log-density", {
  for (r in BKW_REF) {
    p <- r$par
    scale <- max(1, abs(r$logf))
    ld <- dbkw(r$y, p[1], p[2], p[3], p[4], log = TRUE)
    expect_lte(abs(ld - r$logf), 1e-14 * scale)
    expect_lte(abs(-llbkw(p, r$y) - r$logf), 1e-14 * scale)
    expect_lte(abs(dbkw(r$y, p[1], p[2], p[3], p[4]) / exp(r$logf) - 1), 1e-13)
  }
})

test_that("grbkw and hsbkw match the high-precision scores and Hessian", {
  for (r in BKW_REF) {
    p <- r$par
    g <- -grbkw(p, r$y) * p
    ok <- !is.na(r$g)
    expect_lte(max(abs(g[ok] - r$g[ok])), 1e-12)
    if (p[2] < 1e-150) next  # beta^2 underflows in the natural-scale Hessian
    H <- -hsbkw(p, r$y) * outer(p, p) + diag(g)
    Href <- bkw_sym(r$H)
    ok <- !is.na(Href)
    expect_lte(max(abs(H[ok] - Href[ok]) / pmax(1, abs(Href[ok]))), 1e-10)
  }
})

test_that("grbkw and hsbkw agree with numDeriv for ordinary and moderate u", {
  skip_if_not_installed("numDeriv")
  cases <- list(
    list(par = c(2, 3, 1.5, 0.5), y = c(0.05, 0.2, 0.4, 0.6, 0.8, 0.95)),
    list(par = c(0.7, 1.2, 0.8, 2), y = c(0.01, 0.3, 0.5, 0.7, 0.99)),
    list(par = c(20, 2, 0.05, 0.5), y = c(0.01, 0.05, 0.2, 0.5, 0.8, 0.999)),
    list(par = c(300, 0.5, 2e-3, 3), y = c(0.01, 0.05, 0.2, 0.5, 0.8, 0.999)),
    list(par = c(2000, 2, 1e-4, 0.5), y = c(0.01, 0.05, 0.2, 0.5, 0.8, 0.999))
  )
  for (cs in cases) {
    p <- cs$par
    f <- function(lt) llbkw(exp(lt), cs$y)
    gn <- numDeriv::grad(f, log(p))
    Hn <- numDeriv::hessian(f, log(p))
    g <- grbkw(p, cs$y) * p
    H <- hsbkw(p, cs$y) * outer(p, p) + diag(g)
    expect_lte(max(abs(g - gn)) / max(1, abs(gn)), 1e-7)
    expect_lte(max(abs(H - Hn)) / max(1, abs(Hn)), 1e-6)
  }
})

test_that("GKw sub-families agree for large u", {
  y <- c(0.1, 0.5, 0.9)
  for (X in c(1e2, 1e6, 1e12, 1e15)) {
    a <- X / log(2)
    g <- 1 / X
    gk <- dgkw(y, a, 2, g, 0.5, 1, log = TRUE)
    expect_lte(max(abs(gk - dbkw(y, a, 2, g, 0.5, log = TRUE)) / pmax(1, abs(gk))),
               1e-14)
    gk <- dgkw(y, a, 2, 1, 0.5, g, log = TRUE)
    expect_lte(max(abs(gk - dkkw(y, a, 2, 0.5, g, log = TRUE)) / pmax(1, abs(gk))),
               1e-14)
    gk <- dgkw(y, a, 2, 1, 0, g, log = TRUE)
    expect_lte(max(abs(gk - dekw(y, a, 2, g, log = TRUE)) / pmax(1, abs(gk))),
               1e-14)
  }
})

test_that("dbkw on the log and natural scales agree for large u", {
  y <- c(0.05, 0.2, 0.5, 0.8, 0.95)
  for (X in c(1e2, 1e9, 1e15)) {
    p <- c(X, 2, 3 / X, 4)
    ld <- dbkw(y, p[1], p[2], p[3], p[4], log = TRUE)
    d <- dbkw(y, p[1], p[2], p[3], p[4])
    expect_lte(max(abs(log(d) - ld) / pmax(1, abs(ld))), 1e-14)
  }
})

test_that("dbkw integrates to differences of pbkw for large u", {
  integral <- function(p, br) {
    sum(vapply(seq_len(length(br) - 1), function(k) {
      integrate(function(y) dbkw(y, p[1], p[2], p[3], p[4]), br[k], br[k + 1],
                rel.tol = 1e-12, subdivisions = 2000L)$value
    }, numeric(1)))
  }
  for (X in c(1e9, 1e15)) {
    p <- c(X, 2, 3 / X, 4)
    expect_lte(abs(integral(p, c(0.2, 0.8)) /
                   diff(pbkw(c(0.2, 0.8), p[1], p[2], p[3], p[4])) - 1), 1e-8)
    # Split near 1, where the density changes scale
    expect_lte(abs(integral(p, c(0, 0.5, 1 - 1e-6, 1)) /
                   diff(pbkw(c(0, 1), p[1], p[2], p[3], p[4])) - 1), 1e-8)
  }
  p <- c(2, 3, 1.5, 0.5)
  expect_lte(abs(integral(p, c(0.2, 0.8)) /
                 diff(pbkw(c(0.2, 0.8), p[1], p[2], p[3], p[4])) - 1), 1e-12)
})

# Natural-scale scores where B = beta*phi(u) < exp(-800), so that
# V = u - log(beta) and log f = log(alpha*lambda) - log B(gamma, delta + 1)
#   - log(x) - gamma*W - delta*phi(W), with W = lambda*V
far_scores <- function(W, a, b, g, d, l) {
  V <- W / l
  x <- V + log(b)
  q <- W / expm1(W)
  Z <- -log(-expm1(-W))
  L <- g * W - d * q
  cbind(a = (1 - x / V * L) / a, b = L / V / b,
        g = -W + digamma(g + d + 1) - digamma(g),
        d = -Z + digamma(g + d + 1) - digamma(d + 1),
        l = (1 - L) / l)
}

# E[s s'] with W = -log(w^lambda), w^lambda ~ Beta(gamma, delta + 1)
far_info <- function(a, b, g, d, l, cols) {
  dens <- function(W) exp(-g * W + d * log(-expm1(-W)) - lbeta(g, d + 1))
  br <- sort(unique(pmax(c(1100 * l, 10^(-12:3) / g, Inf), 1100 * l)))
  k <- length(cols)
  I <- matrix(0, k, k)
  for (i in 1:k) for (j in i:k) {
    I[i, j] <- I[j, i] <- sum(vapply(seq_len(length(br) - 1), function(m) {
      integrate(function(W) {
        s <- far_scores(W, a, b, g, d, l)[, cols, drop = FALSE]
        s[, i] * s[, j] * dens(W)
      }, br[m], br[m + 1], rel.tol = 1e-13, subdivisions = 1000L)$value
    }, numeric(1)))
  }
  I
}

# Largest entrywise difference, scaled by sqrt(I_ii I_jj), on rows `keep`
fisher_gap <- function(A, B, keep = seq_len(nrow(B))) {
  s <- sqrt(diag(B))
  max((abs(A - B) / outer(s, s))[keep, keep])
}

# Families at u near 1e12 to 1e15. For BKw and EKw the beta (and BKw delta)
# entries come from the rare draws with small u, so only alpha and the
# outer-stage parameter are compared there.
FI_LARGE <- list(
  gkw = list(fn = figkw, par = c(1e15, 2, 0.5, 10, 2e-15),
             gd = c(0.5, 10, 2e-15), cols = 1:5, keep = 1:5),
  kkw = list(fn = fikkw, par = c(1e15, 2, 10, 1e-15),
             gd = c(1, 10, 1e-15), cols = c(1, 2, 4, 5), keep = 1:4),
  bkw = list(fn = fibkw, par = c(1e12, 2, 1e-12, 3),
             gd = c(1e-12, 3, 1), cols = 1:4, keep = c(1, 3)),
  ekw = list(fn = fiekw, par = c(1e15, 2, 1e-15),
             gd = c(1, 0, 1e-15), cols = c(1, 2, 5), keep = c(1, 3))
)

test_that("fi* agree with quadrature of the exact far-regime scores", {
  for (f in FI_LARGE) {
    I <- f$fn(f$par)
    ref <- far_info(f$par[1], f$par[2], f$gd[1], f$gd[2], f$gd[3], f$cols)
    expect_lte(fisher_gap(I, ref, f$keep), 1e-6)
  }
})

test_that("fi* are symmetric and positive definite for large u", {
  pd <- function(I) {
    s <- sqrt(diag(I))
    min(eigen(I / outer(s, s), symmetric = TRUE, only.values = TRUE)$values)
  }
  for (f in FI_LARGE) {
    I <- f$fn(f$par)
    expect_identical(I, t(I))
  }
  # alpha, beta and lambda are collinear in the far regime: drop lambda
  expect_gt(pd(figkw(FI_LARGE$gkw$par)[1:4, 1:4]), 1e-6)
  expect_gt(pd(fikkw(FI_LARGE$kkw$par)[1:3, 1:3]), 1e-6)
  expect_gt(pd(fibkw(c(1e6, 2, 1e-6, 3))), 1e-9)
  expect_gt(pd(fiekw(c(1e6, 2, 1e-6))), 1e-9)
})

test_that("fi* agree with a Monte Carlo average of the score outer product", {
  skip_on_cran()
  set.seed(1)
  n <- 1e5
  # -log of a Beta(g, d + 1) draw, on the log scale for a tiny g
  draw_W <- function(n, g, d) {
    lg1 <- log(rgamma(n, g + 1)) + log(runif(n)) / g
    lg2 <- log(rgamma(n, d + 1))
    -(lg1 - pmax(lg1, lg2) - log1p(exp(-abs(lg1 - lg2))))
  }
  for (f in FI_LARGE) {
    W <- draw_W(n, f$gd[1], f$gd[2])
    W <- W[W / f$gd[3] > 1100]
    S <- far_scores(W, f$par[1], f$par[2], f$gd[1], f$gd[2], f$gd[3])[, f$cols]
    expect_lte(fisher_gap(crossprod(S) / nrow(S), f$fn(f$par), f$keep), 0.05)
  }
})

test_that("hsbkw() keeps relative accuracy in small and W-sized entries", {
  # Natural-scale negative log-likelihood Hessian entries, mpmath at 200 digits
  # (mpmath.diff in the natural parameters; agrees to all digits at 260)
  expect_equal(hsbkw(c(25, 2.5, 1.8, 0.5), 0.1)[1, 2],
               -4.3749116766886928167e-25, tolerance = 1e-13)
  H <- hsbkw(c(1, 1 + 2^-50, 1e16, 0.5), 0.2)
  expect_equal(H[1, 1], 4.4940839178085156755, tolerance = 1e-13)
  expect_equal(H[1, 2], -1862405445672661.8181, tolerance = 1e-13)
  expect_equal(H[3, 3], 1.499999999999999925e-32, tolerance = 1e-13)
})
