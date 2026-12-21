#!/usr/bin/env Rscript
# Numerical studies behind the quantitative statements in the gkwdist documentation.
#
# Usage (from the package root, with gkwdist and numDeriv installed):
#   Rscript inst/paper/reproduce.R [output-file]
# The summary is printed and written to `output-file`
# (default: reproduce-results.txt next to this script).
#
# S1  derivative, log-likelihood and density checks, all seven families
# S2  speed of analytical derivatives and of ML fits at n = 20,000
# S3  parameter recovery, 1,400 ML fits
# S4  modality sweep of the GKw density
#
# Every study sets its own seed; only the S2 timings change between runs.

suppressPackageStartupMessages({
  library(gkwdist)
  library(numDeriv)
})

t_start <- proc.time()[["elapsed"]]

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

script_dir <- local({
  f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  if (length(f)) dirname(normalizePath(f[1])) else getwd()
})
cli_args <- commandArgs(trailingOnly = TRUE)
out_file <- if (length(cli_args)) cli_args[1] else
  file.path(script_dir, "reproduce-results.txt")

out <- character()
# Print a line and keep it for the results file.
say <- function(...) {
  s <- paste0(...)
  cat(s, "\n", sep = "")
  out <<- c(out, s)
}
# Progress messages go to stderr and stay out of the results file.
progress <- function(...) message(sprintf("[%6.1fs] ", proc.time()[["elapsed"]] - t_start), ...)
fmt <- function(x, d = 2) formatC(x, format = "e", digits = d)
rule <- function() say(strrep("-", 78))

# ---------------------------------------------------------------------------
# Families
# ---------------------------------------------------------------------------

par_all <- c("alpha", "beta", "gamma", "delta", "lambda")
# Value of each GKw parameter at which it drops out of the model.
par_deg <- c(alpha = 1, beta = 1, gamma = 1, delta = 0, lambda = 1)
# Position of each family's parameters inside the GKw vector.
fam_idx <- list(
  gkw = 1:5, bkw = 1:4, kkw = c(1, 2, 4, 5), ekw = c(1, 2, 5),
  mc = 3:5, kw = 1:2, beta = 3:4
)
fams <- names(fam_idx)

fam_fun <- function(f, prefix) {
  suffix <- if (f == "beta" && prefix %in% c("d", "p", "q", "r")) "beta_" else f
  get(paste0(prefix, suffix), envir = asNamespace("gkwdist"))
}
# Embed a family's parameter vector in the GKw vector.
to_gkw <- function(f, par) {
  p5 <- par_deg
  p5[fam_idx[[f]]] <- par
  unname(p5)
}

# Relative error used throughout: |a - b| / max(|b|, 1), b being the reference.
relerr <- function(a, b) abs(a - b) / pmax(abs(b), 1)

# ---------------------------------------------------------------------------
# Independent reference log-density, written in t = log(-log(x))
# ---------------------------------------------------------------------------
# With c = -k * log(P), the GKw building blocks are Q = 1 - P^k = 1 - exp(-c).
# Carrying log(-log(.)) between the layers keeps full relative accuracy for x
# far below the smallest double and for 1 - x far below machine epsilon.

# log(1 - exp(-c)) and log(-log(1 - exp(-c))) from log(c).
l1me <- function(logc) {
  cc <- exp(logc)
  lQ <- log(-expm1(-cc))
  big <- which(cc > 0.6931)       # log1p form is the accurate one for c > log(2)
  lQ[big] <- log1p(-exp(-cc[big]))
  tiny <- which(logc < -36)       # 1 - exp(-c) = c (1 - c/2 + ...), error < 1e-16
  lQ[tiny] <- logc[tiny]
  llQ <- log(-lQ)
  huge <- which(cc > 700)         # -log(1 - exp(-c)) = exp(-c) to double precision
  llQ[huge] <- -cc[huge]
  list(lQ = lQ, llQ = llQ)
}

# GKw log-density at x = exp(-exp(t)) from per-point log-parameters and constants.
# With scale = TRUE also returns the sum of absolute terms (rounding scale).
ref_core <- function(t, la, lb, ll, K, am1, bm1, glm1, d, scale = FALSE) {
  V <- l1me(la + t)               # v = 1 - x^a
  W <- l1me(lb + V$llQ)           # w = 1 - v^b
  Z <- l1me(ll + W$llQ)           # z = 1 - w^l
  T1 <- -am1 * exp(t)             # (a - 1) log(x)
  T2 <- bm1 * V$lQ
  T3 <- glm1 * W$lQ
  T4 <- d * Z$lQ
  y <- K + T1 + T2 + T3 + T4
  if (scale) attr(y, "scale") <- abs(K) + abs(T1) + abs(T2) + abs(T3) + abs(T4)
  y
}
ref_K <- function(a, b, g, d, l) log(l) + log(a) + log(b) - lbeta(g, d + 1)

# Vectorized over t and the parameters.
ref_logf_t <- function(t, a, b, g, d, l, scale = FALSE) {
  ref_core(t, log(a), log(b), log(l), ref_K(a, b, g, d, l), a - 1, b - 1,
           g * l - 1, d, scale)
}

# Matrices (one row per parameter vector, one column per grid point) of the
# log-density and its rounding scale; P has columns alpha, beta, gamma, delta, lambda.
ref_logf_grid <- function(t, P) {
  N <- nrow(P)
  G <- length(t)
  e <- function(v) rep(v, times = G)
  y <- ref_core(rep(t, each = N), e(log(P[, 1])), e(log(P[, 2])), e(log(P[, 5])),
                e(ref_K(P[, 1], P[, 2], P[, 3], P[, 4], P[, 5])), e(P[, 1] - 1),
                e(P[, 2] - 1), e(P[, 3] * P[, 5] - 1), e(P[, 4]), scale = TRUE)
  list(Y = matrix(as.numeric(y), N, G), S = matrix(attr(y, "scale"), N, G))
}
t_of_x <- function(x) ifelse(x > 0.5, log(-log1p(x - 1)), log(-log(x)))
ref_logf <- function(x, p5) ref_logf_t(t_of_x(x), p5[1], p5[2], p5[3], p5[4], p5[5])

# One-sided Richardson extrapolation of d/dh fun(h) at h = 0 (scalar or vector),
# for the boundary delta = 0, where the log-likelihood is undefined below 0.
fwd_rich <- function(fun, h0 = 4e-3, r = 5) {
  f0 <- fun(0)
  A <- lapply(0:(r - 1), function(k) {
    h <- h0 / 2^k
    (fun(h) - f0) / h
  })
  for (j in 1:(r - 1)) {
    for (k in r:(j + 1)) A[[k]] <- (2^j * A[[k]] - A[[k - 1]]) / (2^j - 1)
  }
  A[[r]]
}

# ---------------------------------------------------------------------------
# Shape classifier: interior extrema of a sequence with hysteresis
# ---------------------------------------------------------------------------
# A local maximum is counted only after the sequence rises by more than `tol`
# into it and then falls by more than `tol` out of it (minima likewise), so
# rounding noise cannot create extrema.

# Vectorized over the rows of Y (columns ordered by increasing x). Also returns
# the column of the first interior maximum and of the first interior minimum.
count_extrema <- function(Y, TOL) {
  N <- nrow(Y)
  dir <- integer(N)               # 0 undecided, 1 rising, -1 falling
  first <- nmax <- nmin <- pmax1 <- pmin1 <- integer(N)
  hi <- lo <- Y[, 1]
  thi <- tlo <- TOL[, 1]
  ihi <- ilo <- rep(1L, N)
  for (i in 2:ncol(Y)) {
    y <- Y[, i]
    ti <- TOL[, i]
    u <- dir == 0L
    up0 <- u & (y - lo > pmax(tlo, ti))
    dn0 <- u & !up0 & (hi - y > pmax(thi, ti))
    r <- dir == 1L
    newhi <- r & y > hi
    turn_dn <- r & !newhi & (hi - y > pmax(thi, ti))
    f <- dir == -1L
    newlo <- f & y < lo
    turn_up <- f & !newlo & (y - lo > pmax(tlo, ti))
    nmax <- nmax + turn_dn
    nmin <- nmin + turn_up
    k <- turn_dn & pmax1 == 0L
    pmax1[k] <- ihi[k]
    k <- turn_up & pmin1 == 0L
    pmin1[k] <- ilo[k]
    first[up0] <- 1L
    first[dn0] <- -1L
    dir[up0 | turn_up] <- 1L
    dir[dn0 | turn_dn] <- -1L
    sh <- up0 | turn_up | newhi | (u & y > hi)
    hi[sh] <- y[sh]
    thi[sh] <- ti[sh]
    ihi[sh] <- i
    sl <- dn0 | turn_dn | newlo | (u & y < lo)
    lo[sl] <- y[sl]
    tlo[sl] <- ti[sl]
    ilo[sl] <- i
  }
  data.frame(first = first, nmax = nmax, nmin = nmin, pmax1 = pmax1, pmin1 = pmin1)
}

# Scalar version that also returns the positions of the extrema.
extrema_seq <- function(y, tol) {
  n <- length(y)
  dir <- 0L
  hi <- lo <- y[1]
  ihi <- ilo <- 1L
  thi <- tlo <- tol[1]
  first <- 0L
  ext <- character()
  pos <- integer()
  for (i in 2:n) {
    if (dir == 0L) {
      if (y[i] - lo > max(tlo, tol[i])) {
        dir <- 1L; first <- 1L; hi <- y[i]; ihi <- i; thi <- tol[i]
      } else if (hi - y[i] > max(thi, tol[i])) {
        dir <- -1L; first <- -1L; lo <- y[i]; ilo <- i; tlo <- tol[i]
      } else {
        if (y[i] > hi) { hi <- y[i]; ihi <- i; thi <- tol[i] }
        if (y[i] < lo) { lo <- y[i]; ilo <- i; tlo <- tol[i] }
      }
    } else if (dir == 1L) {
      if (y[i] > hi) {
        hi <- y[i]; ihi <- i; thi <- tol[i]
      } else if (hi - y[i] > max(thi, tol[i])) {
        ext <- c(ext, "max"); pos <- c(pos, ihi)
        dir <- -1L; lo <- y[i]; ilo <- i; tlo <- tol[i]
      }
    } else {
      if (y[i] < lo) {
        lo <- y[i]; ilo <- i; tlo <- tol[i]
      } else if (y[i] - lo > max(tlo, tol[i])) {
        ext <- c(ext, "min"); pos <- c(pos, ilo)
        dir <- 1L; hi <- y[i]; ihi <- i; thi <- tol[i]
      }
    }
  }
  list(first = first, nmax = sum(ext == "max"), nmin = sum(ext == "min"),
       type = ext, pos = pos)
}

# Shape class from (first direction, number of interior maxima and minima).
shape_class <- function(first, nmax, nmin) {
  ifelse(first == 0L, "constant",
  ifelse(nmax >= 2L, "two or more interior modes",
  ifelse(nmax == 0L & nmin == 0L & first == 1L, "monotone increasing",
  ifelse(nmax == 0L & nmin == 0L & first == -1L, "monotone decreasing",
  ifelse(nmax == 1L & nmin == 0L, "unimodal (one interior mode)",
  ifelse(nmax == 0L & nmin == 1L, "U-shaped (one interior minimum)",
  ifelse(nmax == 1L & nmin == 1L & first == 1L,
         "other: rise, interior mode, interior minimum, rise to x = 1",
  ifelse(nmax == 1L & nmin == 1L & first == -1L,
         "other: fall, interior minimum, interior mode, fall to x = 1",
         "other: more than two interior extrema, at most one maximum"))))))))
}

# Relative tolerance on the log-density: 1e-10 times its rounding scale.
tol_of <- function(scale) 1e-10 * scale + 1e-13

# Grid in t = log(-log(x)), listed by increasing x: uniform on [-50, 25], then
# geometric in |t| down to -2e5. Beyond both ends every GKw log-density is
# linear in log(x) or log(1 - x), hence monotone.
make_tgrid <- function(n_lin, n_geo) {
  c(seq(25, -50, length.out = n_lin),
    -exp(seq(log(50), log(2e5), length.out = n_geo + 1))[-1])
}

# ---------------------------------------------------------------------------
# Self-checks of the reference log-density, the derivative scheme and the classifier
# ---------------------------------------------------------------------------

local({
  xs <- c(1e-12, 1e-6, 1e-3, seq(0.01, 0.99, by = 0.01), 1 - 1e-3, 1 - 1e-6, 1 - 1e-10)
  # Beta(g, d + 1) against stats::dbeta.
  for (gd in list(c(0.5, 0), c(2, 4), c(3.7, 0.2), c(0.3, 7))) {
    b <- dbeta(xs, gd[1], gd[2] + 1, log = TRUE)
    stopifnot(max(relerr(ref_logf(xs, c(1, 1, gd, 1)), b)) < 1e-12)
  }
  # Kumaraswamy closed form.
  for (ab in list(c(0.5, 0.5), c(2, 3), c(4.2, 0.4))) {
    a <- ab[1]; bb <- ab[2]
    b <- log(a * bb) + (a - 1) * log(xs) + (bb - 1) * log(-expm1(a * log(xs)))
    stopifnot(max(relerr(ref_logf(xs, c(a, bb, 1, 0, 1)), b)) < 1e-12)
  }
  # Plain GKw formula on a moderate region, where it is accurate.
  xm <- seq(0.05, 0.95, by = 0.01)
  for (p in list(c(2, 3, 1.5, 0.5, 2), c(0.8, 1.2, 2, 1, 0.9), c(3.5, 0.7, 0.8, 2, 1.5))) {
    v <- 1 - xm^p[1]; w <- 1 - v^p[2]; z <- 1 - w^p[5]
    b <- log(p[5] * p[1] * p[2]) - lbeta(p[3], p[4] + 1) + (p[1] - 1) * log(xm) +
      (p[2] - 1) * log(v) + (p[3] * p[5] - 1) * log(w) + p[4] * log(z)
    stopifnot(max(relerr(ref_logf(xm, p), b)) < 1e-11)
  }
  # Integrates to one.
  for (p in list(c(2, 3, 1.5, 0.5, 2), c(0.8, 1.2, 2, 1, 0.9))) {
    I <- integrate(function(x) exp(ref_logf(x, p)), 0, 1, rel.tol = 1e-12)$value
    stopifnot(abs(I - 1) < 1e-9)
  }
  # One-sided Richardson: d/dd lbeta(2, d + 1) at d = 0.
  stopifnot(abs(fwd_rich(function(h) lbeta(2, h + 1)) - (digamma(1) - digamma(3))) < 1e-10)

  tg <- make_tgrid(1500, 400)
  cls <- function(p) {
    y <- ref_logf_t(tg, p[1], p[2], p[3], p[4], p[5], scale = TRUE)
    e <- extrema_seq(as.numeric(y), tol_of(attr(y, "scale")))
    shape_class(e$first, e$nmax, e$nmin)
  }
  stopifnot(
    cls(c(1, 1, 2, 4, 1)) == "unimodal (one interior mode)",          # Beta(2, 5)
    cls(c(0.5, 0.5, 1, 0, 1)) == "U-shaped (one interior minimum)",   # Kw(0.5, 0.5)
    cls(c(2, 1, 1, 0, 1)) == "monotone increasing",                   # Kw(2, 1)
    cls(c(0.5, 2, 1, 0, 1)) == "monotone decreasing"                  # Kw(0.5, 2)
  )
  # Hand-built two-component shape and a shallow-dip version must be bimodal.
  xg <- exp(-exp(tg))
  for (m in list(c(5, 20, 20, 5), c(6, 10, 10, 6))) {   # dip of 54% and of 1.4%
    y <- log(0.5 * dbeta(xg, m[1], m[2]) + 0.5 * dbeta(xg, m[3], m[4]))
    ok <- is.finite(y)
    e <- extrema_seq(y[ok], tol_of(abs(y[ok])))
    stopifnot(e$nmax == 2L, e$nmin == 1L)
  }
  # Rounding-level noise must not create extrema.
  set.seed(1)
  y <- ref_logf_t(tg, 1, 1, 2, 4, 1, scale = TRUE)
  yn <- y * (1 + 1e-13 * rnorm(length(y)))
  e <- extrema_seq(as.numeric(yn), tol_of(attr(y, "scale")))
  stopifnot(e$nmax == 1L, e$nmin == 0L)
  # Matrix and scalar evaluations, and vectorized and scalar classifiers, agree.
  P <- rbind(cbind(c(2, 0.5, 2, 0.5, 30), c(3, 0.5, 1, 2, 0.01), c(1.5, 1, 1, 1, 7),
                   c(0.5, 0, 0, 0, 0.2), c(2, 1, 1, 1, 50)),
             matrix(exp(runif(1000, log(1e-3), log(300))), ncol = 5))
  RG <- ref_logf_grid(tg, P)
  cv <- count_extrema(RG$Y, tol_of(RG$S))
  for (j in seq_len(nrow(P))) {
    y <- ref_logf_t(tg, P[j, 1], P[j, 2], P[j, 3], P[j, 4], P[j, 5])
    stopifnot(identical(as.numeric(y), RG$Y[j, ]))
    e <- extrema_seq(RG$Y[j, ], tol_of(RG$S[j, ]))
    stopifnot(cv$first[j] == e$first, cv$nmax[j] == e$nmax, cv$nmin[j] == e$nmin,
              cv$pmax1[j] == c(e$pos[e$type == "max"], 0L)[1],
              cv$pmin1[j] == c(e$pos[e$type == "min"], 0L)[1])
  }
})
progress("self-checks passed")

say("gkwdist numerical studies")
say("gkwdist ", as.character(packageVersion("gkwdist")),
    ", numDeriv ", as.character(packageVersion("numDeriv")), ", ", R.version.string)
say("Relative error throughout: |a - b| / max(|b|, 1), b = reference value.")
say("Self-checks passed: reference log-density vs stats::dbeta, Kumaraswamy closed")
say("form and plain GKw formula; reference integrates to 1; one-sided Richardson on")
say("a known derivative; shape classifier on Beta(2,5) (unimodal), Kw(0.5,0.5)")
say("(U-shaped), Kw(2,1) (increasing), Kw(0.5,2) (decreasing), two Beta mixtures")
say("(two modes) and a unimodal curve with 1e-13 relative noise (one mode).")

# ===========================================================================
# S1. Derivatives, log-likelihoods and densities
# ===========================================================================

S1_R <- 2000                      # configurations per family
S1_pdeg <- 0.25                   # probability of forcing a parameter to its degenerate value
set.seed(20260101)

s1_config <- function(f) {
  nm <- par_all[fam_idx[[f]]]
  par <- exp(runif(length(nm), log(0.3), log(5)))
  force <- runif(length(nm)) < S1_pdeg
  par[force] <- par_deg[nm][force]
  n <- sample(50:100, 1)
  x <- do.call(fam_fun(f, "r"), c(list(n), as.list(par)))
  x[1:4] <- c(1e-4, 1e-3, 1 - 1e-3, 1 - 1e-4)   # observations near both ends
  # Draws that round to 0 or 1 in double precision are moved to the nearest
  # normal double inside (0, 1) and counted.
  clamped <- sum(x <= 0 | x >= 1)
  x <- pmin(pmax(x, .Machine$double.xmin), 1 - 2^-53)
  list(par = par, x = x, nm = nm, clamped = clamped)
}

s1_eval <- function(f, cfg) {
  par <- cfg$par; x <- cfg$x; p <- length(par)
  llf <- fam_fun(f, "ll"); grf <- fam_fun(f, "gr"); hsf <- fam_fun(f, "hs")
  g <- grf(par, x); H <- hsf(par, x); ll <- llf(par, x)

  # (a) Richardson extrapolation of the package's own log-likelihood.
  B <- which(cfg$nm == "delta" & par == 0)        # boundary component
  J <- setdiff(seq_len(p), B)
  fJ <- function(th) { q <- par; q[J] <- th; llf(q, x) }
  g_num <- numeric(p)
  H_num <- matrix(NA_real_, p, p)
  g_num[J] <- numDeriv::grad(fJ, par[J])
  H_num[J, J] <- numDeriv::hessian(fJ, par[J])
  if (length(B)) {
    g_num[B] <- fwd_rich(function(h) { q <- par; q[B] <- h; llf(q, x) })
    colB <- fwd_rich(function(h) { q <- par; q[B] <- h; grf(q, x) })
    H_num[, B] <- colB
    H_num[B, ] <- colB
  }
  eg <- relerr(g, g_num)
  eH <- relerr(H, H_num)
  oneB <- matrix(FALSE, p, p)
  if (length(B)) { oneB[, B] <- TRUE; oneB[B, ] <- TRUE }

  # (b) Same quantities from the GKw routines at the constrained point.
  if (f != "gkw") {
    idx <- fam_idx[[f]]
    p5 <- to_gkw(f, par)
    b_gr <- max(relerr(g, grgkw(p5, x)[idx]))
    b_hs <- max(relerr(H, hsgkw(p5, x)[idx, idx]))
    b_ll <- relerr(ll, llgkw(p5, x))
  } else {
    b_gr <- b_hs <- b_ll <- NA_real_
  }

  # (c) Independent reference log-likelihood.
  c_ll <- relerr(ll, -sum(ref_logf(x, to_gkw(f, par))))

  c(a_gr = max(eg[J]), a_gr_1s = if (length(B)) max(eg[B]) else NA,
    a_hs = max(eH[!oneB]), a_hs_1s = if (length(B)) max(eH[oneB]) else NA,
    b_gr = b_gr, b_hs = b_hs, b_ll = b_ll, c_ll = c_ll, boundary = length(B) > 0)
}

# Integral of the density over (0, 1): quadrature on [1e-8, 1 - 1e-8] plus the
# two tail masses from the closed-form CDF via stats::pbeta. The quadrature runs
# in u = log(x) below 0.5 and u = log(1 - x) above, where the boundary power laws
# become smooth; integrate() is unreliable next to them on the x scale.
s1_integral <- function(f, par) {
  d <- fam_fun(f, "d")
  p5 <- to_gkw(f, par)
  dens <- function(x) do.call(d, c(list(x), as.list(par)))
  q1 <- integrate(function(u) dens(exp(u)) * exp(u), log(1e-8), log(0.5),
                  rel.tol = 1e-11, subdivisions = 2000L, stop.on.error = FALSE)
  q2 <- integrate(function(u) dens(-expm1(u)) * exp(u), log(1e-8), log(0.5),
                  rel.tol = 1e-11, subdivisions = 2000L, stop.on.error = FALSE)
  a <- p5[1]; b <- p5[2]; g <- p5[3]; dl <- p5[4]; l <- p5[5]
  ylo <- -expm1(b * log1p(-(1e-8)^a))               # Kw CDF at the lower cut
  lower <- pbeta(ylo^l, g, dl + 1)
  vhi <- exp(b * log(-expm1(a * log1p(-1e-8))))      # (1 - x^a)^b at the upper cut
  upper <- pbeta(-expm1(l * log1p(-vhi)), dl + 1, g)  # P(X > 1 - 1e-8)
  ok <- q1$message == "OK" && q2$message == "OK"
  c(dev = abs(q1$value + q2$value + lower + upper - 1), ok = ok)
}

# Stop if a comparison is missing where it applies; only the one-sided columns
# without a boundary parameter and the (b) columns of gkw may be NA.
s1_check <- function(f, m) {
  always <- c("a_gr", "a_hs", "c_ll", if (f != "gkw") c("b_gr", "b_hs", "b_ll"))
  bd <- m[, "boundary"] == 1
  stopifnot(!anyNA(m[, always]), !anyNA(m[bd, c("a_gr_1s", "a_hs_1s")]))
}

progress("S1 start")
s1 <- list()
s1_int <- list()
s1_clamped <- setNames(numeric(length(fams)), fams)
s1_ref <- list(beta = numeric(), kw = numeric())
xg1 <- c(1e-6, 1e-4, (1:999) / 1000, 1 - 1e-4, 1 - 1e-6)
for (f in fams) {
  cfgs <- lapply(seq_len(S1_R), function(i) s1_config(f))
  s1_clamped[f] <- sum(vapply(cfgs, function(cfg) cfg$clamped, numeric(1)))
  s1[[f]] <- do.call(rbind, lapply(cfgs, function(cfg) s1_eval(f, cfg)))
  s1_check(f, s1[[f]])
  s1_int[[f]] <- do.call(rbind, lapply(cfgs, function(cfg) s1_integral(f, cfg$par)))
  stopifnot(!anyNA(s1_int[[f]]))
  if (f == "beta") {
    s1_ref$beta <- unlist(lapply(cfgs, function(cfg) {
      b <- dbeta(xg1, cfg$par[1], cfg$par[2] + 1)
      abs(dbeta_(xg1, cfg$par[1], cfg$par[2]) - b) / b
    }))
  }
  if (f == "kw") {
    s1_ref$kw <- unlist(lapply(cfgs, function(cfg) {
      a <- cfg$par[1]; b <- cfg$par[2]
      cf <- a * b * xg1^(a - 1) * (-expm1(a * log(xg1)))^(b - 1)
      abs(dkw(xg1, a, b) - cf) / cf
    }))
  }
  if (f %in% names(s1_ref)) stopifnot(!anyNA(s1_ref[[f]]))
  progress("S1 ", f, " done")
}

rule()
say("S1. Derivatives, log-likelihoods and densities")
say(sprintf("%d configurations per family, %d in total (seed 20260101). Each draws its", S1_R, S1_R * 7))
say("free parameters log-uniformly on (0.3, 5), forces each one independently to its")
say(sprintf("degenerate value (alpha = beta = gamma = lambda = 1, delta = 0) with probability %.2f,", S1_pdeg))
say("and simulates n ~ U{50..100} observations from that member, of which four are")
say("replaced by 1e-4, 1e-3, 1 - 1e-3, 1 - 1e-4. Maxima of componentwise relative error:")
say("  (a) gr*/hs* vs Richardson extrapolation of ll* (numDeriv::grad / numDeriv::hessian,")
say("      default settings). For delta = 0, a boundary, that component is instead the")
say("      one-sided Richardson extrapolation (forward differences, h = 4e-3/2^k,")
say("      k = 0..4) of ll* for the gradient and of gr* for the Hessian row/column;")
say("      these are reported separately as 'one-sided'.")
say("  (b) gr*/hs*/ll* vs grgkw/hsgkw/llgkw at the constrained point (sub-block).")
say("  (c) ll* vs an independent log-space reference written in plain R.")
hdr <- sprintf("%-6s %6s %9s %9s %9s %9s %9s %9s %9s %9s", "family", "delta0",
               "(a)grad", "(a)grad1s", "(a)hess", "(a)hess1s", "(b)grad", "(b)hess", "(b)ll", "(c)ll")
say(hdr)
mx <- function(v) { v <- v[!is.na(v)]; if (length(v)) fmt(max(v)) else "n/a" }
for (f in fams) {
  m <- s1[[f]]
  say(sprintf("%-6s %6d %9s %9s %9s %9s %9s %9s %9s %9s", f, sum(m[, "boundary"]),
              mx(m[, "a_gr"]), mx(m[, "a_gr_1s"]), mx(m[, "a_hs"]), mx(m[, "a_hs_1s"]),
              mx(m[, "b_gr"]), mx(m[, "b_hs"]), mx(m[, "b_ll"]), mx(m[, "c_ll"])))
}
M <- do.call(rbind, s1)
say(sprintf("%-6s %6d %9s %9s %9s %9s %9s %9s %9s %9s", "all", sum(M[, "boundary"]),
            mx(M[, "a_gr"]), mx(M[, "a_gr_1s"]), mx(M[, "a_hs"]), mx(M[, "a_hs_1s"]),
            mx(M[, "b_gr"]), mx(M[, "b_hs"]), mx(M[, "b_ll"]), mx(M[, "c_ll"])))
say("delta0 = configurations with delta = 0 (families with a free delta).")
say(sprintf("Simulated draws equal to 0 or 1 in double precision, moved inside (0, 1): %s.",
            paste(sprintf("%s %d", fams, s1_clamped), collapse = ", ")))
say("Percentiles over all configurations (per-configuration maxima):")
for (k in c("a_gr", "a_hs", "b_gr", "b_hs", "c_ll")) {
  v <- M[, k]; v <- v[!is.na(v)]
  q <- quantile(v, c(0.5, 0.99))
  say(sprintf("  %-5s median %s, 99th pct %s", k, fmt(q[1]), fmt(q[2])))
}
I <- do.call(rbind, s1_int)
say("Density integral over (0,1): quadrature (integrate, rel.tol 1e-11) in log(x) on")
say("[1e-8, 0.5] and in log(1 - x) on [0.5, 1 - 1e-8], plus the two tail masses")
say("from the closed-form CDF via stats::pbeta.")
for (f in fams) {
  say(sprintf("  %-5s max |integral - 1| = %s (quadrature warnings: %d)", f,
              fmt(max(s1_int[[f]][, "dev"])), sum(s1_int[[f]][, "ok"] == 0)))
}
say(sprintf("  all   max |integral - 1| = %s", fmt(max(I[, "dev"]))))
say(sprintf("dbeta_(x, g, d) vs stats::dbeta(x, g, d + 1), %d beta configurations x %d points",
            S1_R, length(xg1)))
say(sprintf("  (x in 1e-6, 1e-4, 0.001..0.999, 1 - 1e-4, 1 - 1e-6): max relative difference %s",
            fmt(max(s1_ref$beta))))
say(sprintf("dkw vs a*b*x^(a-1)*(1-x^a)^(b-1) (1-x^a via expm1), same points, %d kw configurations: max relative difference %s",
            S1_R, fmt(max(s1_ref$kw))))

# ===========================================================================
# S2. Speed at n = 20,000
# ===========================================================================

progress("S2 start")
set.seed(20260202)
n2 <- 20000
th2 <- c(2, 3, 1.5, 0.5, 2)
x2 <- rgkw(n2, th2[1], th2[2], th2[3], th2[4], th2[5])
# Median elapsed seconds per call over `reps` repetitions of `inner` calls.
time_med <- function(fun, reps, inner = 1L) {
  median(vapply(seq_len(reps), function(i) {
    system.time(for (k in seq_len(inner)) fun())[["elapsed"]] / inner
  }, numeric(1)))
}
ll2 <- function(p) llgkw(p, x2)
t_gr <- time_med(function() grgkw(th2, x2), reps = 21, inner = 20)
t_ngr <- time_med(function() numDeriv::grad(ll2, th2), reps = 11)
t_hs <- time_med(function() hsgkw(th2, x2), reps = 21, inner = 20)
t_nhs <- time_med(function() numDeriv::hessian(ll2, th2), reps = 11)
e_gr2 <- max(relerr(grgkw(th2, x2), numDeriv::grad(ll2, th2)))
e_hs2 <- max(relerr(hsgkw(th2, x2), numDeriv::hessian(ll2, th2)))

fit_specs <- list(kw = c(2, 3), ekw = c(2, 3, 2))
fit_rows <- list()
for (f in names(fit_specs)) {
  th <- fit_specs[[f]]
  xf <- do.call(fam_fun(f, "r"), c(list(n2), as.list(th)))
  llf <- fam_fun(f, "ll"); grf <- fam_fun(f, "gr")
  st <- rep(1, length(th))
  run <- function(use_gr) {
    optim(st, llf, if (use_gr) grf else NULL, data = xf, method = "BFGS",
          control = list(maxit = 1000))
  }
  for (use_gr in c(TRUE, FALSE)) {
    fit <- run(use_gr)
    tt <- time_med(function() run(use_gr), reps = 5)
    fit_rows[[length(fit_rows) + 1]] <- data.frame(
      family = f, gradient = if (use_gr) "analytical" else "finite diff.",
      time = tt, fn = fit$counts[1], gr = fit$counts[2], conv = fit$convergence,
      nll = fit$value)
  }
}
fit_tab <- do.call(rbind, fit_rows)

rule()
say("S2. Speed at n = 20,000 (seed 20260202; timings are machine-dependent)")
say("GKw sample at (alpha, beta, gamma, delta, lambda) = (2, 3, 1.5, 0.5, 2). Median")
say("elapsed time per call: analytical routines over 21 repetitions of 20 calls,")
say("numDeriv (Richardson, default settings) over 11 calls.")
say(sprintf("  grgkw            %10.5f s", t_gr))
say(sprintf("  numDeriv::grad   %10.5f s   ratio %.1f", t_ngr, t_ngr / t_gr))
say(sprintf("  hsgkw            %10.5f s", t_hs))
say(sprintf("  numDeriv::hessian%10.5f s   ratio %.1f", t_nhs, t_nhs / t_hs))
say(sprintf("  agreement at this point: gradient %s, Hessian %s", fmt(e_gr2), fmt(e_hs2)))
say("ML fit, optim(method = \"BFGS\", maxit = 1000) from all-ones start, n = 20,000,")
say("Kw(2, 3) and EKw(2, 3, 2) samples; median of 5 timed runs; without gr* optim")
say("uses its own finite differences.")
say(sprintf("  %-6s %-13s %9s %6s %6s %5s %14s", "family", "gradient", "time (s)", "fn", "gr", "conv", "final nll"))
for (i in seq_len(nrow(fit_tab))) {
  r <- fit_tab[i, ]
  say(sprintf("  %-6s %-13s %9.4f %6d %6d %5d %14.6f", r$family, r$gradient, r$time,
              r$fn, r$gr, r$conv, r$nll))
}
for (f in names(fit_specs)) {
  r <- fit_tab[fit_tab$family == f, ]
  say(sprintf("  %-6s time ratio finite diff. / analytical = %.2f", f,
              r$time[r$gradient == "finite diff."] / r$time[r$gradient == "analytical"]))
}
say("  platform: ", R.version$platform, "; ", R.version.string)

# ===========================================================================
# S3. Recovery study
# ===========================================================================

progress("S3 start")
S3_reps <- 100
S3_n <- 1000
s3_truth <- list(
  gkw = list(c(2.0, 3.0, 1.5, 0.5, 2.0), c(0.8, 1.2, 2.0, 1.0, 0.9)),
  bkw = list(c(2.0, 3.0, 1.5, 0.5), c(0.8, 1.2, 2.0, 1.0)),
  kkw = list(c(2.0, 3.0, 0.5, 2.0), c(0.8, 1.2, 1.0, 0.9)),
  ekw = list(c(2.0, 3.0, 2.0), c(0.8, 1.2, 0.9)),
  mc = list(c(1.5, 0.5, 2.0), c(2.0, 1.0, 0.9)),
  kw = list(c(2.0, 3.0), c(0.8, 1.2)),
  beta = list(c(2.0, 3.0), c(0.8, 1.2))
)
set.seed(20260303)
s3 <- list()
for (f in fams) {
  llf <- fam_fun(f, "ll"); grf <- fam_fun(f, "gr"); rf <- fam_fun(f, "r")
  for (v in 1:2) {
    th <- s3_truth[[f]][[v]]
    res <- t(vapply(seq_len(S3_reps), function(i) {
      x <- do.call(rf, c(list(S3_n), as.list(th)))
      nll_true <- llf(th, x)
      fit <- tryCatch({
        st <- gkwgetstartvalues(x, family = f)
        optim(unname(st), llf, grf, data = x, method = "BFGS",
              control = list(maxit = 1000))
      }, error = function(e) NULL)
      if (is.null(fit) || !is.finite(fit$value) || any(!is.finite(fit$par))) {
        return(c(fail = 1, conv = NA, gap = NA, rep(NA, length(th))))
      }
      c(fail = 0, conv = fit$convergence, gap = fit$value - nll_true,
        abs(fit$par - th) / th)
    }, numeric(3 + length(th))))
    s3[[paste(f, v)]] <- list(f = f, v = v, th = th, res = res)
  }
  progress("S3 ", f, " done")
}

rule()
say("S3. Recovery study (seed 20260303)")
say(sprintf("7 families x 2 true vectors x %d replicates = %d fits, n = %d each.", S3_reps,
            7 * 2 * S3_reps, S3_n))
say("Start: gkwgetstartvalues(x, family) (defaults). Fit: optim(method = \"BFGS\",")
say("gr = gr*, maxit = 1000). A failure is an error or a non-finite result.")
say("'nll<=true': fits whose final negative log-likelihood is <= the one at the")
say("data-generating parameter. 'worst gap': largest nll(fit) - nll(truth) (> 0 means")
say("the fit stopped short of the truth's likelihood). Relative error |est - true| / true:")
say("median and 90th percentile per parameter, in the family's parameter order.")
say(sprintf("%-5s %-30s %4s %4s %6s %10s %10s  %s", "fam", "truth", "fail", "conv0",
            "other", "nll<=true", "worst gap", "rel. error median / p90"))
tot <- c(n = 0, fail = 0, le = 0)
for (k in names(s3)) {
  s <- s3[[k]]; r <- s$res
  okk <- r[, "fail"] == 0
  le <- sum(r[okk, "gap"] <= 0)
  pe <- r[okk, -(1:3), drop = FALSE]
  med <- apply(pe, 2, median); p90 <- apply(pe, 2, quantile, 0.9)
  nm <- par_all[fam_idx[[s$f]]]
  say(sprintf("%-5s %-30s %4d %4d %6d %6d/%-3d %10s  %s", s$f,
              paste0("(", paste(format(s$th, nsmall = 1), collapse = ", "), ")"),
              sum(!okk), sum(r[okk, "conv"] == 0), sum(r[okk, "conv"] != 0),
              le, sum(okk), fmt(max(r[okk, "gap"]), 1),
              paste(sprintf("%s %.3f/%.3f", substr(nm, 1, 3), med, p90), collapse = "  ")))
  tot <- tot + c(nrow(r), sum(!okk), le)
}
say(sprintf("Total: %d fits, %d failures, %d with nll(fit) <= nll(truth).", tot["n"], tot["fail"], tot["le"]))

# ===========================================================================
# S4. Modality sweep of the GKw density
# ===========================================================================

progress("S4 start")
S4_levels <- 10                   # factorial levels per parameter
S4_random <- 100000               # log-uniform random vectors
S4_lin <- 700; S4_geo <- 300      # grid sizes, see make_tgrid
S4_peak <- 2                      # log-units drop on both sides marking an unresolved peak
S4_check <- 2000                  # vectors reclassified on a 10 times finer grid
S4_pkg <- 500                     # 'other' shapes cross-checked with dgkw
set.seed(20260404)
lev <- exp(seq(log(1e-3), log(300), length.out = S4_levels))
P4 <- rbind(
  as.matrix(expand.grid(alpha = lev, beta = lev, gamma = lev, delta = lev, lambda = lev)),
  matrix(exp(runif(5 * S4_random, log(1e-3), log(300))), ncol = 5,
         dimnames = list(NULL, par_all))
)
N4 <- nrow(P4)
tg4 <- make_tgrid(S4_lin, S4_geo)
# Range of t where x = exp(-exp(t)) is a double in (1e-300, 1 - 2^-52).
t_rep <- c(log(-log1p(-2^-52)), log(-log(1e-300)))

# Re-evaluate one vector with the neighborhood of its highest point refined.
refine_peak <- function(p, y, s, tg) {
  m <- which.max(y)
  tt <- seq(tg[m - 1], tg[m + 1], length.out = 4001)
  yr <- ref_logf_t(tt, p[1], p[2], p[3], p[4], p[5], scale = TRUE)
  keep_l <- seq_len(m - 2)
  keep_r <- if (m + 2 <= length(y)) (m + 2):length(y) else integer()
  k <- which.max(yr)
  drop <- if (k == 1L || k == length(yr)) 0 else min(yr[k] - yr[k - 1], yr[k] - yr[k + 1])
  list(y = c(y[keep_l], as.numeric(yr), y[keep_r]),
       s = c(s[keep_l], attr(yr, "scale"), s[keep_r]),
       t = c(tg[keep_l], tt, tg[keep_r]), ok = drop <= S4_peak)
}

# Shape class of each row of P on grid tg, with the t position and log-density
# of the first interior maximum and minimum.
classify_rows <- function(P, tg) {
  RG <- ref_logf_grid(tg, P)
  Y <- RG$Y
  S <- RG$S
  G <- length(tg)
  rows <- seq_len(nrow(P))
  bad <- rowSums(!is.finite(Y)) > 0
  Y[!is.finite(Y)] <- 0
  ce <- count_extrema(Y, tol_of(S))
  cl <- shape_class(ce$first, ce$nmax, ce$nmin)
  at <- function(pos, v) ifelse(pos > 0, v[cbind(rows, pmax(pos, 1L))], NA_real_)
  tmax <- ifelse(ce$pmax1 > 0, tg[pmax(ce$pmax1, 1L)], NA_real_)
  tmin <- ifelse(ce$pmin1 > 0, tg[pmax(ce$pmin1, 1L)], NA_real_)
  ymax <- at(ce$pmax1, Y)
  ymin <- at(ce$pmin1, Y)
  # Peaks narrower than the grid: refine and reclassify, else mark unresolved.
  mxi <- max.col(Y, ties.method = "first")
  dl <- Y[cbind(rows, mxi)] - Y[cbind(rows, pmax(mxi - 1L, 1L))]
  dr <- Y[cbind(rows, mxi)] - Y[cbind(rows, pmin(mxi + 1L, G))]
  sharp <- which(mxi > 1L & mxi < G & pmin(dl, dr) > S4_peak & !bad)
  for (j in sharp) {
    rp <- refine_peak(P[j, ], Y[j, ], S[j, ], tg)
    if (!rp$ok) { cl[j] <- "unresolved"; next }
    e <- extrema_seq(rp$y, tol_of(rp$s))
    cl[j] <- shape_class(e$first, e$nmax, e$nmin)
    pm <- e$pos[e$type == "max"][1]; pn <- e$pos[e$type == "min"][1]
    tmax[j] <- rp$t[pm]; ymax[j] <- rp$y[pm]
    tmin[j] <- rp$t[pn]; ymin[j] <- rp$y[pn]
  }
  cl[bad] <- "unresolved"
  data.frame(class = cl, tmax = tmax, tmin = tmin, ymax = ymax, ymin = ymin,
             refined = rows %in% sharp, bad = bad, stringsAsFactors = FALSE)
}

chunk <- 5000
res4 <- do.call(rbind, lapply(seq(1, N4, by = chunk), function(st) {
  classify_rows(P4[st:min(st + chunk - 1, N4), , drop = FALSE], tg4)
}))
progress("S4 sweep done")

# Re-examine every multi-mode candidate on a 100 times finer grid, with the
# reference and with dgkw(log = TRUE) on the representable range of x.
cand <- which(res4$class == "two or more interior modes")
tfine <- make_tgrid(100 * S4_lin, 100 * S4_geo)
trep <- tfine[tfine > t_rep[1] & tfine < t_rep[2]]
cand_tab <- NULL
cand_ext <- list()
for (j in cand) {
  p <- P4[j, ]
  yr <- ref_logf_t(tfine, p[1], p[2], p[3], p[4], p[5], scale = TRUE)
  er <- extrema_seq(as.numeric(yr), tol_of(attr(yr, "scale")))
  sr <- attr(ref_logf_t(trep, p[1], p[2], p[3], p[4], p[5], scale = TRUE), "scale")
  yp <- dgkw(exp(-exp(trep)), p[1], p[2], p[3], p[4], p[5], log = TRUE)
  okp <- is.finite(yp)
  ep <- extrema_seq(yp[okp], tol_of(sr[okp]))
  cand_tab <- rbind(cand_tab, data.frame(row = j, t(p), ref_nmax = er$nmax, pkg_nmax = ep$nmax))
  cand_ext[[length(cand_ext) + 1]] <- list(type = er$type, t = tfine[er$pos],
                                           y = as.numeric(yr)[er$pos])
  if (er$nmax < 2L) res4$class[j] <- shape_class(er$first, er$nmax, er$nmin)
}
progress("S4 candidates done")

# Resolution check: a random subsample reclassified on a grid 10 times finer.
chk <- sort(sample(N4, S4_check))
tg10 <- make_tgrid(10 * S4_lin, 10 * S4_geo)
cl10 <- unlist(lapply(split(chk, ceiling(seq_along(chk) / 250)), function(ii) {
  classify_rows(P4[ii, , drop = FALSE], tg10)$class
}))
progress("S4 resolution check done")

# Shapes with one interior mode and one interior minimum: location, depth of the
# dip, and confirmation with dgkw(log = TRUE) where both extrema, with a margin
# of 1 in t on each side, are at representable x.
nsh <- grepl("^other: (rise|fall), interior", res4$class)
inrep <- nsh & pmin(res4$tmax, res4$tmin) > t_rep[1] + 1 &
  pmax(res4$tmax, res4$tmin) < t_rep[2] - 1
pick <- which(inrep)
pick <- if (length(pick) > S4_pkg) sort(sample(pick, S4_pkg)) else pick
pkg_ok <- vapply(pick, function(j) {
  p <- P4[j, ]
  lim <- range(res4$tmax[j], res4$tmin[j]) + c(-1, 1)
  tt <- seq(lim[2], lim[1], length.out = 4001)
  sr <- attr(ref_logf_t(tt, p[1], p[2], p[3], p[4], p[5], scale = TRUE), "scale")
  yp <- dgkw(exp(-exp(tt)), p[1], p[2], p[3], p[4], p[5], log = TRUE)
  if (any(!is.finite(yp))) return(FALSE)
  e <- extrema_seq(yp, tol_of(sr))
  e$nmax == 1L && e$nmin == 1L
}, logical(1))
# Vectors with more than two interior extrema: pattern on the fine grid.
many <- which(res4$class == "other: more than two interior extrema, at most one maximum")
many_ext <- lapply(many, function(j) {
  p <- P4[j, ]
  yr <- ref_logf_t(tfine, p[1], p[2], p[3], p[4], p[5], scale = TRUE)
  er <- extrema_seq(as.numeric(yr), tol_of(attr(yr, "scale")))
  sr <- attr(ref_logf_t(trep, p[1], p[2], p[3], p[4], p[5], scale = TRUE), "scale")
  yp <- dgkw(exp(-exp(trep)), p[1], p[2], p[3], p[4], p[5], log = TRUE)
  okp <- is.finite(yp)
  ep <- extrema_seq(yp[okp], tol_of(sr[okp]))
  list(first = er$first, type = er$type, t = tfine[er$pos], y = as.numeric(yr)[er$pos],
       pkg = paste(ep$type, collapse = ", "))
})
progress("S4 dgkw check done")

# GKw CDF at x = exp(-exp(t)) from the closed form, via stats::pbeta.
cdf_t <- function(t, p) {
  y <- -expm1(p[2] * log(-expm1(-p[1] * exp(t))))
  pbeta(exp(p[5] * log(y)), p[3], p[4] + 1)
}

# Readable location of t = log(-log(x)).
xloc <- function(t, digits = 3) {
  x <- exp(-exp(t))
  if (x > 0 && x < 0.5) sprintf("x = %.*g", digits, x)
  else if (x >= 0.5 && x < 1) sprintf("1 - x = %.*g", digits, -expm1(-exp(t)))
  else if (t > 0) sprintf("log10(x) = %.4g", -exp(t) / log(10))
  else sprintf("log10(1 - x) = %.4g", t / log(10))
}

rule()
say("S4. Modality sweep of the GKw density (seed 20260404)")
say(sprintf("%d parameter vectors: a full factorial of %d log-spaced levels per parameter",
            N4, S4_levels))
say(sprintf("on [1e-3, 300] (%d vectors) plus %d vectors drawn log-uniformly on",
            S4_levels^5, S4_random))
say("(1e-3, 300) in each of the five parameters.")
say("Shape is read from the log-density, evaluated with the reference above on a")
say(sprintf("grid of %d points in t = log(-log x): %d uniform on [-50, 25] and %d geometric",
            length(tg4), S4_lin, S4_geo))
say("in |t| on [-2e5, -50]. This spans x from exp(-exp(25)) to 1 - exp(-2e5), beyond")
say("which every member is monotone (its log-density is linear in log x or log(1 - x)).")
say("Interior extrema are counted with hysteresis: a maximum needs a rise and a fall")
say("each larger than 1e-10 times the log-density's rounding scale (sum of absolute")
say(sprintf("terms) + 1e-13. A highest point dropping by more than %g log-units to both", S4_peak))
say("neighbors is re-evaluated on 4001 points between them; still that sharp, the vector")
say("is 'unresolved'. Candidates with >= 2 interior maxima are re-examined on a grid")
say(sprintf("100 times finer (%d points) and kept only if the count persists.", length(tfine)))
tab <- table(res4$class)
ord <- c("monotone increasing", "monotone decreasing", "unimodal (one interior mode)",
         "U-shaped (one interior minimum)",
         "other: rise, interior mode, interior minimum, rise to x = 1",
         "other: fall, interior minimum, interior mode, fall to x = 1",
         "other: more than two interior extrema, at most one maximum",
         "constant", "unresolved", "two or more interior modes")
stopifnot(all(names(tab) %in% ord))
for (k in ord) say(sprintf("  %-62s %7d", k, if (k %in% names(tab)) tab[[k]] else 0L))
say(sprintf("  %-62s %7d", "total", N4))
say(sprintf("Peaks refined: %d; vectors with non-finite evaluations: %d.",
            sum(res4$refined), sum(res4$bad)))
say(sprintf("Candidates with >= 2 interior maxima on the grid: %d.", length(cand)))
if (length(cand)) {
  say("  alpha, beta, gamma, delta, lambda; interior maxima on the fine grid by the")
  say("  reference and by dgkw(log = TRUE) on the representable range of x; then each")
  say("  interior extremum on the fine grid: location, log-density, CDF there")
  say("  (closed form via stats::pbeta):")
  for (i in seq_len(nrow(cand_tab))) {
    r <- cand_tab[i, ]
    p <- unlist(r[2:6])
    say(sprintf("  %s; reference %d, dgkw %d", paste(signif(p, 6), collapse = ", "),
                r$ref_nmax, r$pkg_nmax))
    ce <- cand_ext[[i]]
    for (k in seq_along(ce$type)) {
      say(sprintf("    %s at %s, log f = %.4f, F = %s", ce$type[k], xloc(ce$t[k]), ce$y[k],
                  fmt(cdf_t(ce$t[k], p))))
    }
  }
}
surv <- if (is.null(cand_tab)) 0L else sum(cand_tab$ref_nmax >= 2L)
say(sprintf("Vectors with two or more interior modes after re-examination: %d.", surv))
say(sprintf("Resolution check: %d random vectors reclassified on a grid 10 times finer", S4_check))
say(sprintf("(%d points): same class for %d of %d.", length(tg10),
            sum(cl10 == res4$class[chk]), S4_check))
dis <- which(cl10 != res4$class[chk])
for (i in dis) say(sprintf("  %s: '%s' -> '%s'", paste(signif(P4[chk[i], ], 4), collapse = ", "),
                           res4$class[chk[i]], cl10[i]))
if (length(many)) {
  say("Vectors with more than two interior extrema but at most one maximum, with their")
  say("extrema on the fine grid (location, log-density):")
  for (i in seq_along(many)) {
    me <- many_ext[[i]]
    say(sprintf("  %s; starts %s; dgkw(log = TRUE) on the representable range: %s",
                paste(signif(P4[many[i], ], 6), collapse = ", "),
                if (me$first == 1L) "rising" else "falling", me$pkg))
    for (k in seq_along(me$type)) {
      say(sprintf("    %s at %s, log f = %.4f", me$type[k], xloc(me$t[k]), me$y[k]))
    }
  }
}
say("Shapes with one interior mode and one interior minimum (a boundary divergence")
say("plus an interior mode):")
for (k in ord[5:6]) {
  w <- which(res4$class == k)
  if (!length(w)) next
  dep <- res4$ymax[w] - res4$ymin[w]
  say(sprintf("  %s: %d", k, length(w)))
  say(sprintf("    log-density drop from the mode to the dip: min %s, median %s, max %s",
              fmt(min(dep)), fmt(median(dep)), fmt(max(dep))))
  say(sprintf("    both extrema at representable x (see below): %d", sum(inrep[w])))
  for (j in head(w[inrep[w]], 3)) {
    say(sprintf("    e.g. (%s): mode at %s, dip at %s",
                paste(signif(P4[j, ], 4), collapse = ", "), xloc(res4$tmax[j]), xloc(res4$tmin[j])))
  }
}
say("  Representable: both extrema, with a margin of 1 in t = log(-log x) on each")
say("  side, inside 1e-300 < x < 1 - 2^-52. dgkw(log = TRUE) on 4001 points over that")
say(sprintf("  span confirms one interior mode and one interior minimum for %d of %d",
            sum(pkg_ok), length(pick)))
say("  representable vectors checked (fixed-seed subsample).")
for (j in pick[!pkg_ok]) {
  say(sprintf("  not confirmed: %s (mode at %s, dip at %s)", paste(signif(P4[j, ], 6), collapse = ", "),
              xloc(res4$tmax[j]), xloc(res4$tmin[j])))
}

# Fixed vectors with two interior modes, evaluated three ways.
bi_vectors <- list(c(0.2435, 0.1312, 31.04, 6.819, 0.1516),
                   c(0.27722, 0.09276, 81.78, 10.055, 0.06573))
say("Two fixed vectors with two interior modes, chosen for illustration and not part")
say("of the counts above: interior extrema on the fine grid, with the density f from")
say("dgkw, the largest difference in log f among the reference, dgkw and the plain")
say("formula, and the CDF F; then the density ratio of the dip (the minimum between")
say("the modes) to the lower mode, and the probability below the dip.")
for (p in bi_vectors) {
  yr <- ref_logf_t(tfine, p[1], p[2], p[3], p[4], p[5], scale = TRUE)
  e <- extrema_seq(as.numeric(yr), tol_of(attr(yr, "scale")))
  stopifnot(e$nmax == 2L)
  te <- tfine[e$pos]
  x <- exp(-exp(te))
  v <- 1 - x^p[1]
  w <- 1 - v^p[2]
  plain <- log(p[5] * p[1] * p[2]) - lbeta(p[3], p[4] + 1) + (p[1] - 1) * log(x) +
    (p[2] - 1) * log(v) + (p[3] * p[5] - 1) * log(w) + p[4] * log(1 - w^p[5])
  ld <- dgkw(x, p[1], p[2], p[3], p[4], p[5], log = TRUE)
  say(sprintf("  (%s)", paste(p, collapse = ", ")))
  for (k in seq_along(x)) {
    y3 <- c(as.numeric(yr)[e$pos[k]], ld[k], plain[k])
    say(sprintf("    %s at %s, f = %.6f, max difference %s, F = %.6g", e$type[k],
                xloc(te[k], 6), exp(ld[k]), fmt(diff(range(y3))), cdf_t(te[k], p)))
  }
  im <- which(e$type == "max")
  dip <- im[1] + 1L                 # extrema alternate, so this is the minimum between
  say(sprintf("    dip / lower mode = %.4f, probability below the dip = %.4f",
              exp(ld[dip] - min(ld[im])), cdf_t(te[dip], p)))
}
rule()

writeLines(out, out_file)
progress("done; total ", round(proc.time()[["elapsed"]] - t_start, 1), " s; written ", out_file)
