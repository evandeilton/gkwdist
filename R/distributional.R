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
.dist_quantile_moment <- function(qfun, power, center, ...) {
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

.dist_quantile_var <- function(qfun, mu, ...) {
  if (is.na(mu)) {
    return(NA_real_)
  }
  .dist_quantile_moment(qfun, power = 2, center = mu, ...)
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
  .dist_quantile_var(qgkw, mu, alpha = a, beta = b, gamma = g, delta = d, lambda = l)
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
  .dist_quantile_var(qbkw, mu, alpha = a, beta = b, gamma = g, delta = d)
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
  .dist_quantile_var(qkkw, mu, alpha = a, beta = b, delta = d, lambda = l)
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
  .dist_quantile_var(qekw, mu, alpha = a, beta = b, lambda = l)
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
  exp(lbeta(g + 1 / l, d + 1) - lbeta(g, d + 1))
}

#' @exportS3Method distributional::covariance
covariance.dist_mc <- function(x, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]; l <- x[["lambda"]]
  if (anyNA(c(g, d, l))) return(NA_real_)
  lb <- lbeta(g, d + 1)
  m1 <- exp(lbeta(g + 1 / l, d + 1) - lb)
  m2 <- exp(lbeta(g + 2 / l, d + 1) - lb)
  v  <- m2 - m1 * m1
  # m2 - m1^2 cancels for concentrated distributions
  if (!is.finite(v) || v < 1e-4 * m1 * m1) {
    return(.dist_quantile_var(qmc, m1, gamma = g, delta = d, lambda = l))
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
  exp(log(b) + lbeta(1 + 1 / a, b))
}

#' @exportS3Method distributional::covariance
covariance.dist_kw <- function(x, ...) {
  a <- x[["alpha"]]; b <- x[["beta"]]
  if (anyNA(c(a, b))) return(NA_real_)
  lb <- log(b)
  m1 <- exp(lb + lbeta(1 + 1 / a, b))
  m2 <- exp(lb + lbeta(1 + 2 / a, b))
  v  <- m2 - m1 * m1
  # m2 - m1^2 cancels for concentrated distributions
  if (!is.finite(v) || v < 1e-4 * m1 * m1) {
    return(.dist_quantile_var(qkw, m1, alpha = a, beta = b))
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
  g / (g + d + 1)
}

#' @exportS3Method distributional::covariance
covariance.dist_beta_ <- function(x, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(g, d))) return(NA_real_)
  dp1 <- d + 1
  s <- g + dp1
  (g * dp1) / (s * s * (s + 1))
}

#' @exportS3Method distributional::log_likelihood
log_likelihood.dist_beta_ <- function(x, sample, ...) {
  g <- x[["gamma"]]; d <- x[["delta"]]
  if (anyNA(c(g, d))) return(NA_real_)
  sum(dbeta_(sample, gamma = g, delta = d, log = TRUE))
}
