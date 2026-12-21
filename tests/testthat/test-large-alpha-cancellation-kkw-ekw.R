# Accuracy of dkkw(), dekw() and their ll*/gr*/hs* functions when
# u = -alpha * log(x) is large and lambda is small, so that log f is O(1).
#
# Reference values: mpmath at 200 digits. log f is evaluated directly from its
# definition; g = d log f / d log(theta) and h = d2 log f / dlog(theta_i)
# dlog(theta_j) (upper triangle, row by row) come from mpmath.diff on the
# log-parameter scale.

REF <- list(
  list(id = "kkw_1e6", fam = "kkw", y = 0.5,
       par = c(1442695.0408889635, 2, 0.5, 9.9999999999999995e-07),
       logf = 0.23578812800554629419,
       g = c(0.29098867251605551172, 7.0901132748394444273e-7, 0.10399555894192504917, 0.29098916396525814228),
       h = c(-1.1693488150653124473, 4.6033748758136792944e-7, 0.29098867251605553071, -1.1693484959836808242, -4.6033748758136789987e-13, -2.9098867251605551202e-7, 1.1693484959836807491e-6, -0.0071155521691860619372, 0.29098847081807760133, -1.1693476854530677411)),
  list(id = "kkw_X1e+12", fam = "kkw", y = 0.5,
       par = c(1442695040888.9634, 2, 0.5, 9.9999999999999998e-13),
       logf = 0.23578763655672451073,
       g = c(0.29098835343498233993, 7.0901164656501767406e-13, 0.10399576063959067847, 0.29098835343547378935),
       h = c(-1.1693484436696042993, 4.6033679710458664831e-13, 0.29098835343498230009, -1.1693484436692852181, -4.6033679710458665739e-25, -2.9098835343498230583e-13, 1.1693484436692852412e-12, -0.0071153504715204326372, 0.29098835343478060233, -1.1693484436684746876)),
  list(id = "kkw_1e15", fam = "kkw", y = 0.5,
       par = c(1442695040888963.5, 2, 0.5, 1.0000000000000001e-15),
       logf = 0.23578763655623360564,
       g = c(0.29098835343466336532, 7.0901164656533658915e-16, 0.10399576063979222742, 0.29098835343466385677),
       h = c(-1.1693484436692334739, 4.6033679710389680968e-16, 0.29098835343466350724, -1.1693484436692331548, -4.6033679710389678012e-31, -2.9098835343466348855e-16, 1.1693484436692330797e-15, -0.0071153504713188836897, 0.29098835343466330554, -1.1693484436692323443)),
  list(id = "kkw_X1e+18", fam = "kkw", y = 0.5,
       par = c(1.4426950408889633e+18, 2, 0.5, 1.0000000000000001e-18),
       logf = 0.2357876365562330782,
       g = c(0.29098835343466319318, 7.0901164656533684582e-19, 0.10399576063979239243, 0.29098835343466319367),
       h = c(-1.1693484436692329657, 4.6033679710389618424e-19, 0.29098835343466320971, -1.1693484436692329654, -4.6033679710389620956e-37, -2.9098835343466322572e-19, 1.1693484436692330297e-18, -0.007115350471318718679, 0.29098835343466320951, -1.1693484436692329646)),
  list(id = "kkw_y0", fam = "kkw", y = 1e-300,
       par = c(1447648273.0108395, 0.69999999999999996, 0.5, 9.9999999999999998e-13),
       logf = 683.41384051372391887,
       g = c(0.29098835343449901545, 7.0901164656550096657e-13, 0.10399576063989617761, 0.29098835343424612876),
       h = c(-1.1693484436690418428, 4.6033679710354084659e-13, 0.2909883534344990207, -1.1693484436692060334, -4.6033679710354083491e-25, -2.9098835343449901332e-13, 1.1693484436692060038e-12, -0.0071153504712149335049, 0.29098835343460280896, -1.1693484436696231107)),
  list(id = "kkw_u2b50", fam = "kkw", y = 0.29999999999999999,
       par = c(1.6611670901650746, 50, 0.5, 0.29999999999999999),
       logf = -8.5369648583176674651,
       g = c(22.174144516892210179, -9.9104378607205792209, -3.9038677447142806722, 1.4997390446355258565),
       h = c(-32.279155718798037689, 23.417819481994980801, 7.8277885854807929696, -0.0040858048899470830476, -10.878218093509136942, -3.636222043995671896, 0.0018979681995816656072, -4.0149788558253917833, 0.49994781037987637072, -0.0002609535485101468523)),
  list(id = "kkw_u40", fam = "kkw", y = 0.40000000000000002,
       par = c(43.654266717491659, 5, 0.5, 0.050000000000000003),
       logf = 0.10348840937446909013,
       g = c(-0.82811196049322851064, 0.045702799012330712324, 0.25402525475307756853, -0.75455614305842804249),
       h = c(-2.2309790357577477108, 0.010071676881613069226, 0.17188803950677116565, -2.2147692971426804249, -0.00025179192204032673991, -0.0042972009876692792994, 0.055369232428567012662, 0.14291414364196645742, 0.16497196131986696789, -2.1256559552897690567)),
  list(id = "ekw_1e6", fam = "ekw", y = 0.5,
       par = c(1442695.0408889635, 2, 9.9999999999999995e-07),
       logf = 0.059660794288790196375,
       g = c(-1.8987512417905501289e-17, 9.9999999999999995475e-7, 6.9314718054095776563e-7),
       h = c(-1.000000000000000019, 0.0, -1.000000000000000019, 0.0, 9.9999999999999995475e-7, -0.99999930685281945904)),
  list(id = "ekw_X1e+12", fam = "ekw", y = 0.5,
       par = c(1442695040888.9634, 2, 9.9999999999999998e-13),
       logf = 0.05966010114230278361,
       g = c(3.9835936752450747019e-17, 9.9999999999999997989e-13, 6.9318701649669774622e-13),
       h = c(-0.99999999999999996016, 0.0, -0.99999999999999996016, 0.0, 9.9999999999999997989e-13, -0.99999999999930681298)),
  list(id = "ekw_1e15", fam = "ekw", y = 0.5,
       par = c(1442695040888963.5, 2, 1.0000000000000001e-15),
       logf = 0.059660101141610329577,
       g = c(-1.4191860689088559876e-16, 1.0000000000000000777e-15, 5.5122857366905976452e-16),
       h = c(-1.0000000000000001419, 1.9934389902195135071e-205, -1.0000000000000001419, 0.0, 1.0000000000000000777e-15, -0.99999999999999944877)),
  list(id = "ekw_X1e+09", fam = "ekw", y = 0.5,
       par = c(1442695040.8889635, 2, 1.0000000000000001e-09),
       logf = 0.05966010183475681699,
       g = c(-9.9408160144764078805e-17, 1.0000000000000000623e-9, 6.9314708115178520782e-10),
       h = c(-1.0000000000000000994, -1.9010915662951598235e-211, -1.0000000000000000994, 0.0, 1.0000000000000000623e-9, -0.99999999930685291885)),
  list(id = "ekw_y1", fam = "ekw", y = 0.99999999900000003,
       par = c(1.0000000277819321e+23, 3, 1e-14),
       logf = 19.723265865728353992,
       g = c(1.4752118369876811687e-16, 9.9999999999999999882e-15, 1.1133644070379865018e-14),
       h = c(-0.99999999999999985248, 0.0, -0.99999999999999985248, 0.0, 9.9999999999999999882e-15, -0.99999999999998886636)),
  list(id = "ekw_u5b1e3", fam = "ekw", y = 0.59999999999999998,
       par = c(9.7880759448560877, 1000, 0.80000000000000004),
       logf = -2.2771546376521316538,
       g = c(29.892223289202801003, -5.7623175432208863458, 0.99907277429281055002),
       h = c(-141.45131328148430108, 33.87289284881052436, -0.031468128852663732445, -6.7517037597935342194, 0.0062723749293133655032, -0.00092722570718944998433)),
  list(id = "ekw_u3e3", fam = "ekw", y = 0.90000000000000002,
       par = c(28473.664743089714, 0.20000000000000001, 0.00029999999999999997),
       logf = 1.34988449593871525,
       g = c(0.10000000000000014229, 0.00029999999999999997372, 0.099517168626269912235),
       h = c(-0.89999999999999985771, 0.0, -0.89999999999999985771, -7.6043662651806392941e-211, 0.00029999999999999997372, -0.90048283137373008777))
)

REF_ORD <- c(kkw = -3.4489330505411398378, ekw = -1.4541184294910085899)

# Log-scale score and Hessian of log f from gr*/hs* (negative log-likelihood)
log_scale_derivs <- function(fam, par, y) {
  g_nat <- if (fam == "kkw") grkkw(par, y) else grekw(par, y)
  h_nat <- if (fam == "kkw") hskkw(par, y) else hsekw(par, y)
  g <- -g_nat * par
  list(g = g, h = -h_nat * outer(par, par) + diag(g))
}

upper_to_matrix <- function(h, k) {
  m <- matrix(0, k, k)
  m[lower.tri(m, diag = TRUE)] <- h
  m <- t(m)
  m[lower.tri(m)] <- t(m)[lower.tri(m)]
  m
}

dens <- function(fam, y, par, log = FALSE) {
  if (fam == "kkw") dkkw(y, par[1], par[2], par[3], par[4], log = log)
  else dekw(y, par[1], par[2], par[3], log = log)
}

test_that("log-density, density and -ll match the reference for large u", {
  for (r in REF) {
    lf <- dens(r$fam, r$y, r$par, log = TRUE)
    expect_lte(abs(lf - r$logf), 1e-14 * max(1, abs(r$logf)))
    expect_lte(abs(dens(r$fam, r$y, r$par) / exp(r$logf) - 1), 1e-13)
    nll <- if (r$fam == "kkw") llkkw(r$par, r$y) else llekw(r$par, r$y)
    expect_lte(abs(-nll - r$logf), 1e-14 * max(1, abs(r$logf)))
  }
})

test_that("log(d*) equals d*(log = TRUE) for large u", {
  for (r in REF) {
    expect_equal(log(dens(r$fam, r$y, r$par)), dens(r$fam, r$y, r$par, log = TRUE),
                 tolerance = 1e-14)
  }
})

test_that("gr* and hs* match the reference scores and Hessians", {
  for (r in REF) {
    d <- log_scale_derivs(r$fam, r$par, r$y)
    expect_lte(max(abs(d$g - r$g)), 1e-12)
    h <- upper_to_matrix(r$h, length(r$par))
    expect_true(all(abs(d$h - h) <= 1e-10 * pmax(1, abs(h))))
  }
})

test_that("the density integrates to the CDF difference for large u", {
  for (X in c(1e9, 1e15)) {
    a <- X / log(2)
    l <- 1 / X
    for (iv in list(c(0.2, 0.8), c(0, 1))) {
      ik <- integrate(function(y) dkkw(y, a, 2, 0.5, l), iv[1], iv[2],
                      rel.tol = 1e-12)$value
      expect_equal(ik, diff(pkkw(iv, a, 2, 0.5, l)), tolerance = 1e-8)
      ie <- integrate(function(y) dekw(y, a, 2, l), iv[1], iv[2],
                      rel.tol = 1e-12)$value
      expect_equal(ie, diff(pekw(iv, a, 2, l)), tolerance = 1e-8)
    }
  }
  ik <- integrate(function(y) dkkw(y, 2, 3, 0.5, 1.2), 0.2, 0.8,
                  rel.tol = 1e-13)$value
  expect_equal(ik, diff(pkkw(c(0.2, 0.8), 2, 3, 0.5, 1.2)), tolerance = 1e-12)
  ie <- integrate(function(y) dekw(y, 2, 3, 1.2), 0.2, 0.8, rel.tol = 1e-13)$value
  expect_equal(ie, diff(pekw(c(0.2, 0.8), 2, 3, 1.2)), tolerance = 1e-12)
})

test_that("gr* and hs* match numDeriv in ordinary and moderate regimes", {
  skip_on_cran()
  skip_if_not_installed("numDeriv")
  set.seed(2024)
  for (rep in 1:12) {
    moderate <- rep > 6
    y <- runif(20, 0.2, 0.9)
    if (moderate) {
      X <- 10^runif(1, 1, 4)
      a <- X / mean(-log(y))
      l <- runif(1, 0.5, 3) / X
    } else {
      a <- runif(1, 0.5, 5)
      l <- runif(1, 0.3, 4)
    }
    b <- runif(1, 0.5, 5)
    d <- runif(1, 0.1, 3)
    for (fam in c("kkw", "ekw")) {
      par <- if (fam == "kkw") c(a, b, d, l) else c(a, b, l)
      ll <- if (fam == "kkw") llkkw else llekw
      f <- function(lt) -ll(exp(lt), y)
      d_an <- log_scale_derivs(fam, par, y)
      g_nd <- numDeriv::grad(f, log(par))
      h_nd <- numDeriv::hessian(f, log(par))
      expect_true(all(abs(d_an$g - g_nd) <= 1e-6 * pmax(1, abs(g_nd))),
                  info = paste(fam, signif(par, 4), collapse = " "))
      expect_true(all(abs(d_an$h - h_nd) <= 1e-4 * pmax(1, abs(h_nd))),
                  info = paste(fam, signif(par, 4), collapse = " "))
    }
  }
})

test_that("observations with -alpha * log(x) <= 1 keep the direct evaluation", {
  # Ordinary case against mpmath at 200 digits: x = 0.9, alpha = 2, beta = 3,
  # delta = 0.5, lambda = 1.2 (KKw) and delta = 0 (EKw)
  expect_equal(dkkw(0.9, 2, 3, 0.5, 1.2, log = TRUE), REF_ORD[["kkw"]],
               tolerance = 1e-15)
  expect_equal(dekw(0.9, 2, 3, 1.2, log = TRUE), REF_ORD[["ekw"]],
               tolerance = 1e-15)
})

test_that("hsekw() and hskkw() keep relative accuracy in small and W-sized entries", {
  # Natural-scale negative log-likelihood Hessian entries, mpmath at 200 digits
  # (mpmath.diff in the natural parameters; agrees to all digits at 260)
  expect_equal(hsekw(c(25, 2.5, 1.8), 0.1)[1, 2], -3.2236191301916684047e-25,
               tolerance = 1e-13)
  H <- hsekw(c(1, 1 + 2^-50, 1e16), 0.2)
  expect_equal(H[1, 1], 4.0893510437491036, tolerance = 1e-13)
  expect_equal(H[3, 3], 1e-32, tolerance = 1e-13)
  expect_equal(hskkw(c(1, 1 + 2^-50, 0, 1e16), 0.2)[1, 1], 4.0893510437491036,
               tolerance = 1e-13)
})
