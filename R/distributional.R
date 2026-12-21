# ============================================================================#
# DISTRIBUTIONAL PACKAGE SUPPORT (Issue #45)
# ============================================================================#
# Vectorized distribution constructors and S3 methods for the `distributional`
# ecosystem (fable, ggdist, etc.). `distributional` and `generics` are optional
# Suggests dependencies; S3 methods for exported generics are declared via
# `@exportS3Method pkg::generic`, and methods for `distributional`'s unexported
# `log_density` / `log_cdf` generics are registered lazily in `.onLoad()`.

# ---- Internal helpers ------------------------------------------------------

.require_distributional <- function() {
  if (!requireNamespace("distributional", quietly = TRUE)) {
    stop(
      "Package 'distributional' is required for dist_*() constructors. ",
      "Install it with install.packages(\"distributional\").",
      call. = FALSE
    )
  }
}

.check_dist_param <- function(x, name, allow_zero = FALSE) {
  if (is.logical(x) && all(is.na(x))) {
    x <- as.double(x)
  }
  if (!is.numeric(x)) {
    stop("'", name, "' must be numeric", call. = FALSE)
  }
  x <- as.double(x)
  if (any(is.nan(x))) {
    stop("'", name, "' must not contain NaN", call. = FALSE)
  }
  ok <- !is.na(x)
  if (any(!is.finite(x[ok]))) {
    stop("'", name, "' must be finite", call. = FALSE)
  }
  if (allow_zero) {
    if (any(x[ok] < 0)) {
      stop("'", name, "' must be non-negative (>= 0)", call. = FALSE)
    }
  } else {
    if (any(x[ok] <= 0)) {
      stop("'", name, "' must be strictly positive (> 0)", call. = FALSE)
    }
  }
  x
}

# Integral of (Q(u) - center)^power over u in (0, 1), for power 1 or 2.
#
# Evaluated over t = logit(u) with each tail on its own log scale, so that mass
# confined to a tiny range of u near 0 or 1 is resolved. Q is monotone, hence
# |Q - center| on a cell is bounded by its endpoints, and cells whose bound is
# negligible are skipped. The remaining cells share a tolerance relative to the
# total, because the moments themselves can be far below 1e-10.
#
# `.kernel` (power 2 only) is the Beta representation of the distribution, as
# arguments of .dist_kernel_var(). It takes over where the rounding of Q to a
# double, relative to the spread and with the factor 10 of `noise` below,
# exceeds 1e-8, or where every quantile rounds to the center: there the
# quantiles cannot resolve the variance.
.dist_quantile_moment <- function(qfun, power, center, ..., .kernel = NULL) {
  x_at <- function(t) {
    lp <- stats::plogis(-abs(t), log.p = TRUE)
    lo <- t < 0
    x <- numeric(length(t))
    if (any(lo)) {
      x[lo] <- qfun(lp[lo], ..., lower.tail = TRUE, log.p = TRUE)
    }
    if (any(!lo)) {
      x[!lo] <- qfun(lp[!lo], ..., lower.tail = FALSE, log.p = TRUE)
    }
    x
  }
  f <- function(t) (x_at(t) - center)^power * stats::dlogis(t)

  # Widen the range only while what lies beyond it can still matter: the mass
  # past |t| = r is at most exp(-r), and Q stays between 0 and 1 there. The far
  # tails are avoided otherwise, since R::qbeta is slow and unreliable in them.
  lo <- hi <- 40
  repeat {
    grid <- seq(-lo, hi, by = 1)
    x <- x_at(grid)
    g <- abs(x - center)^power
    total <- sum(g * stats::dlogis(grid))
    if (!is.finite(total)) return(NA_real_)
    n <- length(grid)
    more_lo <- lo < 700 &&
      max(g[1L], abs(center)^power) * exp(-lo) > 1e-13 * total
    more_hi <- hi < 700 &&
      max(g[n], abs(1 - center)^power) * exp(-hi) > 1e-13 * total
    if (!more_lo && !more_hi) break
    if (more_lo) lo <- lo + 20
    if (more_hi) hi <- hi + 20
  }
  # Q is rounded to eps |Q|: relative to the spread, eps sqrt(E[X^2] / Var).
  # total = 0 means every grid quantile rounds to the center.
  if (power == 2 && !is.null(.kernel) &&
      (total == 0 ||
       10 * .Machine$double.eps * sqrt(sum(x * x * stats::dlogis(grid)) / total) > 1e-8)) {
    v <- do.call(.dist_kernel_var, .kernel)
    if (!is.na(v)) return(v)
  }
  if (total == 0) return(0)

  nearest <- pmin(abs(grid[-n]), abs(grid[-1L]))
  bound <- pmax(g[-n], g[-1L]) * stats::dlogis(nearest)
  keep <- which(bound > 1e-14 * total)

  # Rounding in Q limits the attainable accuracy of a concentrated variance
  noise <- if (power == 2) {
    10 * .Machine$double.eps * max(abs(x)) / sqrt(total)
  } else {
    0
  }
  rel_tol <- min(1e-3, max(1e-10, noise))
  sum(vapply(keep, function(i) {
    stats::integrate(
      f, grid[i], grid[i + 1L],
      rel.tol = rel_tol, abs.tol = 1e-2 * rel_tol * total,
      subdivisions = 200L, stop.on.error = FALSE
    )$value
  }, numeric(1)))
}

.dist_quantile_mean <- function(qfun, ...) {
  .dist_quantile_moment(qfun, power = 1, center = 0, ...)
}

.dist_quantile_var <- function(qfun, mu, ..., .kernel = NULL) {
  if (is.na(mu)) {
    return(NA_real_)
  }
  .dist_quantile_moment(qfun, power = 2, center = mu, ..., .kernel = .kernel)
}

# log(1 + x) - x without cancellation for small |x|
.log1pmx <- function(x) {
  out <- log1p(x) - x
  s <- abs(x) < 0.01
  if (any(s)) {
    xs <- x[s]
    # Taylor series to x^9: the next term is below 1e-18 relative
    out[s] <- xs * xs * (-1 / 2 + xs * (1 / 3 + xs * (-1 / 4 + xs * (1 / 5 +
      xs * (-1 / 6 + xs * (1 / 7 + xs * (-1 / 8 + xs / 9)))))))
  }
  out
}

# log(1 + exp(z)) and log(1 - exp(l)) for l <= 0, without overflow or cancellation
.log1pexp <- function(z) {
  ifelse(z <= -37, exp(z), ifelse(z <= 18, log1p(exp(z)),
    ifelse(z <= 33.3, z + exp(-z), z)))
}
.log1mexp <- function(l) {
  ifelse(l > -log(2), log(-expm1(l)), log1p(-exp(l)))
}

# log(-log(q)) from L = log(q) and Lc = log(1 - q), accurate for q near 0 or 1
.dist_loglog <- function(L, Lc) {
  out <- log(-pmin(L, 0))
  hi <- !is.na(L) & L > -0.5
  # -log(q) = (1 - q) (1 + (1 - q) / 2 + ...)
  lc <- Lc[hi]
  out[hi] <- ifelse(lc < -40, lc + exp(lc) / 2, log(-log1p(-exp(lc))))
  out
}

# log(1 - q^p) from m = log(-p log(q))
.dist_log1mpow <- function(m) {
  ifelse(m < -40, m - exp(m) / 2, .log1mexp(-exp(m)))
}

# One step q -> q^p of the Beta-kernel chain. `s` holds L = log(q0) and
# Lc = log(1 - q0) at the mode, and at the nodes D = log(q / q0) and
# Dc = log((1 - q) / (1 - q0)), each with its relative accuracy.
.dist_chain_pow <- function(s, p) {
  L <- p * s$L
  Lc <- .dist_log1mpow(log(p) + .dist_loglog(s$L, s$Lc))
  D <- p * s$D
  # (1 - q) / (1 - q0) = 1 - z with z = expm1(D) q0 / (1 - q0)
  em <- expm1(D)
  z <- sign(em) * exp(log(abs(em)) + L - Lc)
  Dc <- numeric(length(D))
  sm <- !is.na(z) & z < 0.5
  Dc[sm] <- log1p(-z[sm])
  # a large step: the two logarithms differ by at least log(2), and log(1 - q^p)
  # is formed from the node's own log(q) and log(1 - q)
  Dc[!sm] <- .dist_log1mpow(log(p) + .dist_loglog(s$L + s$D[!sm], s$Lc + s$Dc[!sm])) - Lc
  list(L = L, Lc = Lc, D = D, Dc = Dc)
}

# q -> 1 - q
.dist_chain_flip <- function(s) list(L = s$Lc, Lc = s$L, D = s$Dc, Dc = s$D)

# Variance of X = (1 - (1 - B^(1/l))^(1/b))^(1/a), B ~ Beta(g, d + 1): the
# Beta-kernel form of every family in the package.
#
# Gauss-Legendre quadrature (16 nodes per panel) in s = logit(B), centered at
# the mode of s, with the log density relative to the mode written so that its
# linear terms cancel exactly. The ratios X / X0 and (1 - X) / (1 - X0) to the
# value X0 at the mode are carried through the chain in log space, so X - X0
# keeps its relative accuracy however little X varies and wherever X0 lies.
# NA when B is too spread out (min(g, d + 1) < 1/16) for the panel count to
# stay small, or when the integrand still carries weight at the window's ends.
.dist_kernel_var <- function(g, d, a = 1, b = 1, l = 1) {
  d1 <- d + 1
  w <- sqrt(1 / g + 1 / d1)                # sd of logit(B), roughly
  if (!is.finite(w) || w > 4) return(NA_real_)
  rho <- d1 / g
  s0 <- log(g) - log(d1)                   # mode of logit(B)
  half <- max(10 * w, 45 * w * w)          # the density is below exp(-45) beyond
  npan <- ceiling(2 * half / min(w, 2))
  edges <- seq(-half, half, length.out = npan + 1L)

  # 16-point Gauss-Legendre rule on [-1, 1] (Golub-Welsch)
  k <- seq_len(15L)
  J <- matrix(0, 16L, 16L)
  J[cbind(k, k + 1L)] <- J[cbind(k + 1L, k)] <- k / sqrt(4 * k * k - 1)
  e <- eigen(J, symmetric = TRUE)
  gx <- e$values
  gw <- 2 * e$vectors[1L, ]^2

  mid <- (edges[-1L] + edges[-length(edges)]) / 2
  hw <- (edges[-1L] - edges[-length(edges)]) / 2
  u <- as.vector(outer(gx, hw) + rep(mid, each = 16L))
  wt <- as.vector(outer(gw, hw))

  # log density of s = s0 + u relative to the mode, g log(B / B0) + d1 log((1 - B) / (1 - B0)).
  # Near the mode, with B / B0 = 1 + e1 and (1 - B) / (1 - B0) = 1 + e2,
  # g e1 + d1 e2 = 0 exactly, so only the log1pmx() parts remain.
  near <- abs(u) <= 1
  lw <- numeric(length(u))
  lr <- numeric(length(u))                 # log(B / B0)
  lrc <- numeric(length(u))                # log((1 - B) / (1 - B0))
  un <- u[near]
  em <- expm1(un)
  e1 <- rho * em / (exp(un) + rho)
  e2 <- -em / (rho + exp(un))
  lw[near] <- g * .log1pmx(e1) + d1 * .log1pmx(e2)
  lr[near] <- log1p(e1)
  lrc[near] <- log1p(e2)
  uf <- u[!near]
  lr[!near] <- .log1pexp(-s0) - .log1pexp(-(s0 + uf))
  lrc[!near] <- .log1pexp(s0) - .log1pexp(s0 + uf)
  lw[!near] <- g * lr[!near] + d1 * lrc[!near]
  wt <- wt * exp(lw)
  wt <- wt / sum(wt)

  # B -> V = B^(1/l) -> W = 1 - (1 - V)^(1/b) -> X = W^(1/a)
  s <- list(L = -.log1pexp(-s0), Lc = -.log1pexp(s0), D = lr, Dc = lrc)
  s <- .dist_chain_pow(s, 1 / l)
  if (b != 1) s <- .dist_chain_flip(.dist_chain_pow(.dist_chain_flip(s), 1 / b))
  s <- .dist_chain_pow(s, 1 / a)
  # a step that overflowed leaves no usable node values
  if (!all(is.finite(s$D[wt > 0])) || !all(is.finite(s$Dc[wt > 0]))) return(NA_real_)

  # Var X = Z0^2 Var(expm1(DZ)) for Z = X or 1 - X, whichever is below 1/2
  if (s$L <= -log(2)) {
    LZ <- s$L; DZ <- s$D
  } else {
    LZ <- s$Lc; DZ <- s$Dc
  }
  pos <- wt > 0
  if (!all(is.finite(DZ[pos]))) return(NA_real_)
  S <- max(0, DZ[pos])
  r <- if (S > 300) exp(DZ - S) - exp(-S) else expm1(DZ)
  if (S <= 300) S <- 0
  r[!pos] <- 0
  dr <- wt * (r - sum(wt * r))^2
  vr <- sum(dr)
  # weight left at the window's ends means the window misses the moments' mass
  ends <- c(seq_len(16L), length(u) + 1L - seq_len(16L))
  if (!is.finite(vr) || sum(dr[ends]) > 1e-12 * vr) return(NA_real_)
  if (vr == 0) return(0)
  v <- exp(2 * (LZ + S) + log(vr))
  if (is.finite(v)) v else NA_real_
}


# ---- Constructors ----------------------------------------------------------

#' Generalized Kumaraswamy Family Distributions for `distributional`
#'
#' Construct vectorized \pkg{distributional} objects for the Generalized
#' Kumaraswamy (GKw) distribution and all six nested sub-families so they can
#' be used directly with \pkg{distributional}, \pkg{ggdist}, \pkg{fable}, and
#' related packages.
#'
#' @param alpha Numeric vector of positive shape parameters (\eqn{\alpha > 0}).
#'   Default \code{1}.
#' @param beta Numeric vector of positive shape parameters (\eqn{\beta > 0}).
#'   Default \code{1}.
#' @param gamma Numeric vector of positive shape parameters (\eqn{\gamma > 0}).
#'   Default \code{1}.
#' @param delta Numeric vector of non-negative shape parameters
#'   (\eqn{\delta \ge 0}). Default \code{0}.
#' @param lambda Numeric vector of positive shape parameters
#'   (\eqn{\lambda > 0}). Default \code{1}.
#'
#' @return A vectorized \code{distribution} object from \pkg{distributional}
#'   whose elements have class \code{"dist_gkw"}, \code{"dist_bkw"},
#'   \code{"dist_kkw"}, \code{"dist_ekw"}, \code{"dist_mc"}, \code{"dist_kw"},
#'   or \code{"dist_beta_"}.
#'
#' @details
#' These constructors require the suggested \pkg{distributional} package and
#' wrap the C++ \code{d*}/\code{p*}/\code{q*}/\code{r*} functions in
#' \pkg{gkwdist}. Supported \pkg{distributional} verbs include
#' \code{\link[stats]{density}} (with \code{log = TRUE} evaluated natively in
#' log space), \code{\link[distributional]{cdf}} (with \code{log = TRUE}
#' evaluated natively in log space), \code{\link[stats]{quantile}},
#' \code{\link[generics]{generate}}, \code{\link[base]{mean}},
#' \code{\link[distributional]{variance}},
#' \code{\link[distributional]{covariance}},
#' \code{\link[distributional]{log_likelihood}},
#' \code{\link[distributional]{support}},
#' \code{\link[distributional]{parameters}},
#' \code{\link[distributional]{hilo}}, and \code{\link[distributional]{hdr}}.
#'
#' Parameter vectors are recycled according to \pkg{vctrs} rules. Missing
#' (\code{NA}) parameter values are preserved and propagate \code{NA_real_}
#' through all distribution methods.
#'
#' Note that \code{dist_beta_(gamma, delta)} uses the \pkg{gkwdist}
#' parameterization \eqn{\mathrm{Beta}(\gamma, \delta + 1)} (with
#' \eqn{\delta \ge 0}) and keeps the trailing underscore so it does not mask
#' \code{\link[distributional]{dist_beta}}.
#'
#' @seealso \code{\link{dgkw}}, \code{\link{dbkw}}, \code{\link{dkkw}},
#'   \code{\link{dekw}}, \code{\link{dmc}}, \code{\link{dkw}},
#'   \code{\link{dbeta_}}
#'
#' @examples
#' if (requireNamespace("distributional", quietly = TRUE)) {
#'   d <- dist_gkw(alpha = c(1, 2), beta = 3, gamma = 1.5, delta = 0.5, lambda = 1.2)
#'   d
#'   stats::density(d, at = 0.5)
#'   distributional::cdf(d, q = 0.5)
#'   stats::quantile(d, p = c(0.25, 0.5, 0.75))
#'   mean(d)
#'   distributional::variance(d)
#'   distributional::support(d)
#'
#'   ## Nested sub-families
#'   dist_kw(alpha = 2, beta = 5)
#'   dist_beta_(gamma = 2, delta = 3)
#' }
#'
#' @name dist_gkw
#' @rdname dist_gkw
#' @export
dist_gkw <- function(alpha = 1, beta = 1, gamma = 1, delta = 0, lambda = 1) {
  .require_distributional()
  alpha  <- .check_dist_param(alpha,  "alpha")
  beta   <- .check_dist_param(beta,   "beta")
  gamma  <- .check_dist_param(gamma,  "gamma")
  delta  <- .check_dist_param(delta,  "delta", allow_zero = TRUE)
  lambda <- .check_dist_param(lambda, "lambda")
  distributional::new_dist(
    alpha = alpha, beta = beta, gamma = gamma, delta = delta, lambda = lambda,
    class = "dist_gkw"
  )
}

#' @rdname dist_gkw
#' @export
dist_bkw <- function(alpha = 1, beta = 1, gamma = 1, delta = 0) {
  .require_distributional()
  alpha <- .check_dist_param(alpha, "alpha")
  beta  <- .check_dist_param(beta,  "beta")
  gamma <- .check_dist_param(gamma, "gamma")
  delta <- .check_dist_param(delta, "delta", allow_zero = TRUE)
  distributional::new_dist(
    alpha = alpha, beta = beta, gamma = gamma, delta = delta,
    class = "dist_bkw"
  )
}

#' @rdname dist_gkw
#' @export
dist_kkw <- function(alpha = 1, beta = 1, delta = 0, lambda = 1) {
  .require_distributional()
  alpha  <- .check_dist_param(alpha,  "alpha")
  beta   <- .check_dist_param(beta,   "beta")
  delta  <- .check_dist_param(delta,  "delta", allow_zero = TRUE)
  lambda <- .check_dist_param(lambda, "lambda")
  distributional::new_dist(
    alpha = alpha, beta = beta, delta = delta, lambda = lambda,
    class = "dist_kkw"
  )
}

#' @rdname dist_gkw
#' @export
dist_ekw <- function(alpha = 1, beta = 1, lambda = 1) {
  .require_distributional()
  alpha  <- .check_dist_param(alpha,  "alpha")
  beta   <- .check_dist_param(beta,   "beta")
  lambda <- .check_dist_param(lambda, "lambda")
  distributional::new_dist(
    alpha = alpha, beta = beta, lambda = lambda,
    class = "dist_ekw"
  )
}

#' @rdname dist_gkw
#' @export
dist_mc <- function(gamma = 1, delta = 0, lambda = 1) {
  .require_distributional()
  gamma  <- .check_dist_param(gamma,  "gamma")
  delta  <- .check_dist_param(delta,  "delta", allow_zero = TRUE)
  lambda <- .check_dist_param(lambda, "lambda")
  distributional::new_dist(
    gamma = gamma, delta = delta, lambda = lambda,
    class = "dist_mc"
  )
}

#' @rdname dist_gkw
#' @export
dist_kw <- function(alpha = 1, beta = 1) {
  .require_distributional()
  alpha <- .check_dist_param(alpha, "alpha")
  beta  <- .check_dist_param(beta,  "beta")
  distributional::new_dist(
    alpha = alpha, beta = beta,
    class = "dist_kw"
  )
}

#' @rdname dist_gkw
#' @export
dist_beta_ <- function(gamma = 1, delta = 0) {
  .require_distributional()
  gamma <- .check_dist_param(gamma, "gamma")
  delta <- .check_dist_param(delta, "delta", allow_zero = TRUE)
  distributional::new_dist(
    gamma = gamma, delta = delta,
    class = "dist_beta_"
  )
}


# ============================================================================#
# S3 METHODS: GKw (dist_gkw)
# ============================================================================#

#' @exportS3Method base::format
format.dist_gkw <- function(x, digits = 2, ...) {
  sprintf(
    "GKw(%s, %s, %s, %s, %s)",
    format(x[["alpha"]],  digits = digits, ...),
    format(x[["beta"]],   digits = digits, ...),
    format(x[["gamma"]],  digits = digits, ...),
    format(x[["delta"]],  digits = digits, ...),
    format(x[["lambda"]], digits = digits, ...)
  )
}

#' @exportS3Method stats::density
density.dist_gkw <- function(x, at, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]
  d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, g, d, l))) return(rep(NA_real_, length(at)))
  dgkw(at, alpha = a, beta = b, gamma = g, delta = d, lambda = l, log = FALSE)
}

log_density.dist_gkw <- function(x, at, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]
  d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, g, d, l))) return(rep(NA_real_, length(at)))
  dgkw(at, alpha = a, beta = b, gamma = g, delta = d, lambda = l, log = TRUE)
}

#' @exportS3Method distributional::cdf
cdf.dist_gkw <- function(x, q, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]
  d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, g, d, l))) return(rep(NA_real_, length(q)))
  pgkw(q, alpha = a, beta = b, gamma = g, delta = d, lambda = l, log.p = FALSE)
}

log_cdf.dist_gkw <- function(x, q, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]
  d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, g, d, l))) return(rep(NA_real_, length(q)))
  pgkw(q, alpha = a, beta = b, gamma = g, delta = d, lambda = l, log.p = TRUE)
}

#' @exportS3Method stats::quantile
quantile.dist_gkw <- function(x, p, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]
  d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, g, d, l))) return(rep(NA_real_, length(p)))
  qgkw(p, alpha = a, beta = b, gamma = g, delta = d, lambda = l)
}

#' @exportS3Method generics::generate
generate.dist_gkw <- function(x, times, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]
  d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, g, d, l))) return(rep(NA_real_, times))
  rgkw(times, alpha = a, beta = b, gamma = g, delta = d, lambda = l)
}

#' @exportS3Method base::mean
mean.dist_gkw <- function(x, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]
  d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, g, d, l))) return(NA_real_)
  .dist_quantile_mean(qgkw, alpha = a, beta = b, gamma = g, delta = d, lambda = l)
}

#' @exportS3Method distributional::covariance
covariance.dist_gkw <- function(x, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]
  d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, g, d, l))) return(NA_real_)
  mu <- mean.dist_gkw(x)
  .dist_quantile_var(qgkw, mu, alpha = a, beta = b, gamma = g, delta = d, lambda = l,
                     .kernel = list(g = g, d = d, a = a, b = b, l = l))
}

#' @exportS3Method distributional::log_likelihood
log_likelihood.dist_gkw <- function(x, sample, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]
  d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, g, d, l))) return(NA_real_)
  sum(dgkw(sample, alpha = a, beta = b, gamma = g, delta = d, lambda = l, log = TRUE))
}


# ============================================================================#
# S3 METHODS: BKw (dist_bkw)
# ============================================================================#

#' @exportS3Method base::format
format.dist_bkw <- function(x, digits = 2, ...) {
  sprintf(
    "BKw(%s, %s, %s, %s)",
    format(x[["alpha"]], digits = digits, ...),
    format(x[["beta"]],  digits = digits, ...),
    format(x[["gamma"]], digits = digits, ...),
    format(x[["delta"]], digits = digits, ...)
  )
}

#' @exportS3Method stats::density
density.dist_bkw <- function(x, at, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(a, b, g, d))) return(rep(NA_real_, length(at)))
  dbkw(at, alpha = a, beta = b, gamma = g, delta = d, log = FALSE)
}

log_density.dist_bkw <- function(x, at, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(a, b, g, d))) return(rep(NA_real_, length(at)))
  dbkw(at, alpha = a, beta = b, gamma = g, delta = d, log = TRUE)
}

#' @exportS3Method distributional::cdf
cdf.dist_bkw <- function(x, q, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(a, b, g, d))) return(rep(NA_real_, length(q)))
  pbkw(q, alpha = a, beta = b, gamma = g, delta = d, log.p = FALSE)
}

log_cdf.dist_bkw <- function(x, q, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(a, b, g, d))) return(rep(NA_real_, length(q)))
  pbkw(q, alpha = a, beta = b, gamma = g, delta = d, log.p = TRUE)
}

#' @exportS3Method stats::quantile
quantile.dist_bkw <- function(x, p, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(a, b, g, d))) return(rep(NA_real_, length(p)))
  qbkw(p, alpha = a, beta = b, gamma = g, delta = d)
}

#' @exportS3Method generics::generate
generate.dist_bkw <- function(x, times, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(a, b, g, d))) return(rep(NA_real_, times))
  rbkw(times, alpha = a, beta = b, gamma = g, delta = d)
}

#' @exportS3Method base::mean
mean.dist_bkw <- function(x, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(a, b, g, d))) return(NA_real_)
  .dist_quantile_mean(qbkw, alpha = a, beta = b, gamma = g, delta = d)
}

#' @exportS3Method distributional::covariance
covariance.dist_bkw <- function(x, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(a, b, g, d))) return(NA_real_)
  mu <- mean.dist_bkw(x)
  .dist_quantile_var(qbkw, mu, alpha = a, beta = b, gamma = g, delta = d,
                     .kernel = list(g = g, d = d, a = a, b = b))
}

#' @exportS3Method distributional::log_likelihood
log_likelihood.dist_bkw <- function(x, sample, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(a, b, g, d))) return(NA_real_)
  sum(dbkw(sample, alpha = a, beta = b, gamma = g, delta = d, log = TRUE))
}


# ============================================================================#
# S3 METHODS: KKw (dist_kkw)
# ============================================================================#

#' @exportS3Method base::format
format.dist_kkw <- function(x, digits = 2, ...) {
  sprintf(
    "KKw(%s, %s, %s, %s)",
    format(x[["alpha"]],  digits = digits, ...),
    format(x[["beta"]],   digits = digits, ...),
    format(x[["delta"]],  digits = digits, ...),
    format(x[["lambda"]], digits = digits, ...)
  )
}

#' @exportS3Method stats::density
density.dist_kkw <- function(x, at, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, d, l))) return(rep(NA_real_, length(at)))
  dkkw(at, alpha = a, beta = b, delta = d, lambda = l, log = FALSE)
}

log_density.dist_kkw <- function(x, at, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, d, l))) return(rep(NA_real_, length(at)))
  dkkw(at, alpha = a, beta = b, delta = d, lambda = l, log = TRUE)
}

#' @exportS3Method distributional::cdf
cdf.dist_kkw <- function(x, q, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, d, l))) return(rep(NA_real_, length(q)))
  pkkw(q, alpha = a, beta = b, delta = d, lambda = l, log.p = FALSE)
}

log_cdf.dist_kkw <- function(x, q, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, d, l))) return(rep(NA_real_, length(q)))
  pkkw(q, alpha = a, beta = b, delta = d, lambda = l, log.p = TRUE)
}

#' @exportS3Method stats::quantile
quantile.dist_kkw <- function(x, p, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, d, l))) return(rep(NA_real_, length(p)))
  qkkw(p, alpha = a, beta = b, delta = d, lambda = l)
}

#' @exportS3Method generics::generate
generate.dist_kkw <- function(x, times, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, d, l))) return(rep(NA_real_, times))
  rkkw(times, alpha = a, beta = b, delta = d, lambda = l)
}

#' @exportS3Method base::mean
mean.dist_kkw <- function(x, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, d, l))) return(NA_real_)
  .dist_quantile_mean(qkkw, alpha = a, beta = b, delta = d, lambda = l)
}

#' @exportS3Method distributional::covariance
covariance.dist_kkw <- function(x, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, d, l))) return(NA_real_)
  mu <- mean.dist_kkw(x)
  .dist_quantile_var(qkkw, mu, alpha = a, beta = b, delta = d, lambda = l,
                     .kernel = list(g = 1, d = d, a = a, b = b, l = l))
}

#' @exportS3Method distributional::log_likelihood
log_likelihood.dist_kkw <- function(x, sample, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, d, l))) return(NA_real_)
  sum(dkkw(sample, alpha = a, beta = b, delta = d, lambda = l, log = TRUE))
}


# ============================================================================#
# S3 METHODS: EKw (dist_ekw)
# ============================================================================#

#' @exportS3Method base::format
format.dist_ekw <- function(x, digits = 2, ...) {
  sprintf(
    "EKw(%s, %s, %s)",
    format(x[["alpha"]],  digits = digits, ...),
    format(x[["beta"]],   digits = digits, ...),
    format(x[["lambda"]], digits = digits, ...)
  )
}

#' @exportS3Method stats::density
density.dist_ekw <- function(x, at, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, l))) return(rep(NA_real_, length(at)))
  dekw(at, alpha = a, beta = b, lambda = l, log = FALSE)
}

log_density.dist_ekw <- function(x, at, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, l))) return(rep(NA_real_, length(at)))
  dekw(at, alpha = a, beta = b, lambda = l, log = TRUE)
}

#' @exportS3Method distributional::cdf
cdf.dist_ekw <- function(x, q, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, l))) return(rep(NA_real_, length(q)))
  pekw(q, alpha = a, beta = b, lambda = l, log.p = FALSE)
}

log_cdf.dist_ekw <- function(x, q, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, l))) return(rep(NA_real_, length(q)))
  pekw(q, alpha = a, beta = b, lambda = l, log.p = TRUE)
}

#' @exportS3Method stats::quantile
quantile.dist_ekw <- function(x, p, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, l))) return(rep(NA_real_, length(p)))
  qekw(p, alpha = a, beta = b, lambda = l)
}

#' @exportS3Method generics::generate
generate.dist_ekw <- function(x, times, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, l))) return(rep(NA_real_, times))
  rekw(times, alpha = a, beta = b, lambda = l)
}

#' @exportS3Method base::mean
mean.dist_ekw <- function(x, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, l))) return(NA_real_)
  .dist_quantile_mean(qekw, alpha = a, beta = b, lambda = l)
}

#' @exportS3Method distributional::covariance
covariance.dist_ekw <- function(x, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, l))) return(NA_real_)
  mu <- mean.dist_ekw(x)
  .dist_quantile_var(qekw, mu, alpha = a, beta = b, lambda = l,
                     .kernel = list(g = 1, d = 0, a = a, b = b, l = l))
}

#' @exportS3Method distributional::log_likelihood
log_likelihood.dist_ekw <- function(x, sample, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]; l <- x[["lambda"]]
  if (anyNA(c(a, b, l))) return(NA_real_)
  sum(dekw(sample, alpha = a, beta = b, lambda = l, log = TRUE))
}


# ============================================================================#
# S3 METHODS: McDonald (dist_mc)
# ============================================================================#

#' @exportS3Method base::format
format.dist_mc <- function(x, digits = 2, ...) {
  sprintf(
    "Mc(%s, %s, %s)",
    format(x[["gamma"]],  digits = digits, ...),
    format(x[["delta"]],  digits = digits, ...),
    format(x[["lambda"]], digits = digits, ...)
  )
}

#' @exportS3Method stats::density
density.dist_mc <- function(x, at, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(g, d, l))) return(rep(NA_real_, length(at)))
  dmc(at, gamma = g, delta = d, lambda = l, log = FALSE)
}

log_density.dist_mc <- function(x, at, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(g, d, l))) return(rep(NA_real_, length(at)))
  dmc(at, gamma = g, delta = d, lambda = l, log = TRUE)
}

#' @exportS3Method distributional::cdf
cdf.dist_mc <- function(x, q, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(g, d, l))) return(rep(NA_real_, length(q)))
  pmc(q, gamma = g, delta = d, lambda = l, log.p = FALSE)
}

log_cdf.dist_mc <- function(x, q, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(g, d, l))) return(rep(NA_real_, length(q)))
  pmc(q, gamma = g, delta = d, lambda = l, log.p = TRUE)
}

#' @exportS3Method stats::quantile
quantile.dist_mc <- function(x, p, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(g, d, l))) return(rep(NA_real_, length(p)))
  qmc(p, gamma = g, delta = d, lambda = l)
}

#' @exportS3Method generics::generate
generate.dist_mc <- function(x, times, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(g, d, l))) return(rep(NA_real_, times))
  rmc(times, gamma = g, delta = d, lambda = l)
}

#' @exportS3Method base::mean
mean.dist_mc <- function(x, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(g, d, l))) return(NA_real_)
  lb1 <- lbeta(g + 1 / l, d + 1)
  lb <- lbeta(g, d + 1)
  # Each lbeta is accurate to eps relative, so the mean's relative error is
  # eps (|lb1| + |lb|): at most 3.3e-13 for tiny shapes (|lbeta| <= ~745), and
  # past 1e-12 only for large ones, where the quantile integral is accurate
  if (isTRUE(.Machine$double.eps * (abs(lb1) + abs(lb)) > 1e-12)) {
    return(.dist_quantile_mean(qmc, gamma = g, delta = d, lambda = l))
  }
  exp(lb1 - lb)
}

#' @exportS3Method distributional::covariance
covariance.dist_mc <- function(x, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(g, d, l))) return(NA_real_)
  lb <- lbeta(g, d + 1)
  lb1 <- lbeta(g + 1 / l, d + 1)
  lb2 <- lbeta(g + 2 / l, d + 1)
  m1 <- exp(lb1 - lb)
  m2 <- exp(lb2 - lb)
  if (isTRUE(m2 == 0)) return(0)           # Var X <= E[X^2], which underflows
  v  <- m2 - m1 * m1
  # m2 - m1^2 cancels for concentrated distributions, and the lbeta
  # differences round to eps |lbeta| each: bound of the closed form's error
  err <- 3 * .Machine$double.eps * (abs(lb2) + abs(lb1) + abs(lb)) * m2 / v
  if (!is.finite(v) || v < 1e-4 * m1 * m1 || !isTRUE(err <= 1e-10)) {
    return(.dist_quantile_var(qmc, mean.dist_mc(x), gamma = g, delta = d, lambda = l,
                              .kernel = list(g = g, d = d, l = l)))
  }
  max(0, v)
}

#' @exportS3Method distributional::log_likelihood
log_likelihood.dist_mc <- function(x, sample, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(g, d, l))) return(NA_real_)
  sum(dmc(sample, gamma = g, delta = d, lambda = l, log = TRUE))
}


# ============================================================================#
# S3 METHODS: Kumaraswamy (dist_kw)
# ============================================================================#

#' @exportS3Method base::format
format.dist_kw <- function(x, digits = 2, ...) {
  sprintf(
    "Kw(%s, %s)",
    format(x[["alpha"]], digits = digits, ...),
    format(x[["beta"]],  digits = digits, ...)
  )
}

#' @exportS3Method stats::density
density.dist_kw <- function(x, at, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]
  if (anyNA(c(a, b))) return(rep(NA_real_, length(at)))
  dkw(at, alpha = a, beta = b, log = FALSE)
}

log_density.dist_kw <- function(x, at, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]
  if (anyNA(c(a, b))) return(rep(NA_real_, length(at)))
  dkw(at, alpha = a, beta = b, log = TRUE)
}

#' @exportS3Method distributional::cdf
cdf.dist_kw <- function(x, q, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]
  if (anyNA(c(a, b))) return(rep(NA_real_, length(q)))
  pkw(q, alpha = a, beta = b, log.p = FALSE)
}

log_cdf.dist_kw <- function(x, q, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]
  if (anyNA(c(a, b))) return(rep(NA_real_, length(q)))
  pkw(q, alpha = a, beta = b, log.p = TRUE)
}

#' @exportS3Method stats::quantile
quantile.dist_kw <- function(x, p, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]
  if (anyNA(c(a, b))) return(rep(NA_real_, length(p)))
  qkw(p, alpha = a, beta = b)
}

#' @exportS3Method generics::generate
generate.dist_kw <- function(x, times, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]
  if (anyNA(c(a, b))) return(rep(NA_real_, times))
  rkw(times, alpha = a, beta = b)
}

#' @exportS3Method base::mean
mean.dist_kw <- function(x, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]
  if (anyNA(c(a, b))) return(NA_real_)
  lb <- log(b)
  lb1 <- lbeta(1 + 1 / a, b)
  # The sum rounds to eps (|lb| + |lb1|), the mean's relative error; past
  # 1e-12 the quantile integral is the more accurate
  if (isTRUE(.Machine$double.eps * (abs(lb) + abs(lb1)) > 1e-12)) {
    return(.dist_quantile_mean(qkw, alpha = a, beta = b))
  }
  exp(lb + lb1)
}

#' @exportS3Method distributional::covariance
covariance.dist_kw <- function(x, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]
  if (anyNA(c(a, b))) return(NA_real_)
  lb <- log(b)
  lb1 <- lbeta(1 + 1 / a, b)
  lb2 <- lbeta(1 + 2 / a, b)
  m1 <- exp(lb + lb1)
  m2 <- exp(lb + lb2)
  if (isTRUE(m2 == 0)) return(0)           # Var X <= E[X^2], which underflows
  v  <- m2 - m1 * m1
  # m2 - m1^2 cancels for concentrated distributions, and each log moment
  # rounds to eps (|lb| + |lbeta|): bound of the closed form's error
  err <- 3 * .Machine$double.eps * (2 * abs(lb) + abs(lb1) + abs(lb2)) * m2 / v
  if (!is.finite(v) || v < 1e-4 * m1 * m1 || !isTRUE(err <= 1e-10)) {
    return(.dist_quantile_var(qkw, mean.dist_kw(x), alpha = a, beta = b,
                              .kernel = list(g = 1, d = 0, a = a, b = b)))
  }
  max(0, v)
}

#' @exportS3Method distributional::log_likelihood
log_likelihood.dist_kw <- function(x, sample, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]
  if (anyNA(c(a, b))) return(NA_real_)
  sum(dkw(sample, alpha = a, beta = b, log = TRUE))
}


# ============================================================================#
# S3 METHODS: Beta in GKw parameterization (dist_beta_)
# ============================================================================#

#' @exportS3Method base::format
format.dist_beta_ <- function(x, digits = 2, ...) {
  sprintf(
    "Beta_(%s, %s)",
    format(x[["gamma"]], digits = digits, ...),
    format(x[["delta"]], digits = digits, ...)
  )
}

#' @exportS3Method stats::density
density.dist_beta_ <- function(x, at, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(g, d))) return(rep(NA_real_, length(at)))
  dbeta_(at, gamma = g, delta = d, log = FALSE)
}

log_density.dist_beta_ <- function(x, at, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(g, d))) return(rep(NA_real_, length(at)))
  dbeta_(at, gamma = g, delta = d, log = TRUE)
}

#' @exportS3Method distributional::cdf
cdf.dist_beta_ <- function(x, q, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(g, d))) return(rep(NA_real_, length(q)))
  pbeta_(q, gamma = g, delta = d, log.p = FALSE)
}

log_cdf.dist_beta_ <- function(x, q, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(g, d))) return(rep(NA_real_, length(q)))
  pbeta_(q, gamma = g, delta = d, log.p = TRUE)
}

#' @exportS3Method stats::quantile
quantile.dist_beta_ <- function(x, p, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(g, d))) return(rep(NA_real_, length(p)))
  qbeta_(p, gamma = g, delta = d)
}

#' @exportS3Method generics::generate
generate.dist_beta_ <- function(x, times, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(g, d))) return(rep(NA_real_, times))
  rbeta_(times, gamma = g, delta = d)
}

#' @exportS3Method base::mean
mean.dist_beta_ <- function(x, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(g, d))) return(NA_real_)
  s <- g + d + 1
  if (is.finite(s)) return(g / s)
  # g + d + 1 overflows: the same ratio in scaled form
  1 / (1 + (d + 1) / g)
}

#' @exportS3Method distributional::covariance
covariance.dist_beta_ <- function(x, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(g, d))) return(NA_real_)
  dp1 <- d + 1
  s <- g + dp1
  if (s < 1e100) return((g * dp1) / (s * s * (s + 1)))
  # s^3 overflows: p^2 q / (g + p) with p = g / s and q = dp1 / s in scaled form
  r <- dp1 / g
  if (r <= 1) {
    p <- 1 / (1 + r); q <- r / (1 + r)
  } else {
    p <- (1 / r) / (1 + 1 / r); q <- 1 / (1 + 1 / r)
  }
  p * q * (p / (g + p))
}

#' @exportS3Method distributional::log_likelihood
log_likelihood.dist_beta_ <- function(x, sample, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(g, d))) return(NA_real_)
  sum(dbeta_(sample, gamma = g, delta = d, log = TRUE))
}
