#' @title Estimate Distribution Parameters Using Method of Moments
#'
#' @description
#' Estimates starting parameters for any distribution in the Generalized
#' Kumaraswamy family using the method of moments. Closed-form raw moments are
#' used for the Beta, McDonald, and Kumaraswamy sub-families, and 32-point
#' Gauss-Legendre quadrature in quantile space is used for EKw, BKw, KKw, and
#' GKw, optimized via multi-start Nelder-Mead.
#'
#' @param x Numeric vector of observations. All values must lie in the open
#'   interval \eqn{(0, 1)}. Values outside it --- including exact 0 and exact 1
#'   --- are clamped to \eqn{[10^{-10}, 1 - 10^{-10}]} so that a single boundary
#'   observation does not abort a fit, and a warning naming the number of
#'   clamped observations and their observed range is issued. Clamping shifts
#'   every sample moment and therefore every returned estimate, so treat the
#'   warning as a signal to check the scale of the data (for example, percentage
#'   or 0--100 scales must be rescaled first). \code{NA} and non-finite values
#'   are dropped without a warning.
#' @param family Character string specifying the distribution family. Valid
#'   options are:
#'   \code{"gkw"} (Generalized Kumaraswamy --- 5 parameters),
#'   \code{"bkw"} (Beta-Kumaraswamy --- 4 parameters),
#'   \code{"kkw"} (Kumaraswamy-Kumaraswamy --- 4 parameters),
#'   \code{"ekw"} (Exponentiated Kumaraswamy --- 3 parameters),
#'   \code{"mc"} (McDonald --- 3 parameters),
#'   \code{"kw"} (Kumaraswamy --- 2 parameters),
#'   \code{"beta"} (Beta --- 2 parameters).
#'   The string is case-insensitive. Default is \code{"gkw"}.
#' @param n_starts Positive integer specifying the number of initial parameter
#'   vectors to optimize. Every starting point is optimized and the candidate
#'   with the smallest objective is returned, so more starting points can only
#'   improve the fit, at a cost that grows linearly in \code{n_starts}. Default
#'   is \code{5L}. Four fixed, family-specific starting points are always used,
#'   so values below 4 behave as 4.
#'
#' @return Named numeric vector containing the estimated parameters for the
#'   specified distribution family. Parameter names match the distribution
#'   specification. If estimation cannot proceed (for example, empty or all-NA
#'   input), returns a named vector of \code{NA} values.
#'
#' @details
#' The function estimates distribution parameters by minimizing the weighted sum
#' of squared relative errors between theoretical and sample raw moments of
#' orders 1 through 5 (weights \code{1.0, 0.8, 0.6, 0.4, 0.2}) using the
#' derivative-free Nelder-Mead simplex algorithm.
#'
#' Theoretical moments are computed in exact closed form for \code{"beta"},
#' \code{"mc"}, and \code{"kw"}, and via 32-point Gauss-Legendre quadrature of
#' \eqn{\int_0^1 [Q(u)]^r\,du} for \code{"ekw"}, \code{"bkw"}, \code{"kkw"},
#' and \code{"gkw"}. Evaluating moments in quantile space avoids endpoint
#' singularities and narrow density spikes near 0 or 1.
#'
#' Multiple starts: the grid of starting points consists of four fixed,
#' family-specific points --- one derived from the sample mean and variance ---
#' plus \code{max(0, n_starts - 4)} additional points drawn over the family's
#' parameter box. Nelder-Mead is run from every point in the grid, each result
#' is clipped to the parameter box, and the clipped candidate with the smallest
#' objective is returned. Because the candidate set grows with \code{n_starts},
#' the returned objective is non-increasing in \code{n_starts}.
#'
#' Determinism: the extra starting points are drawn from a generator with a
#' fixed internal seed, deliberately not from R's random number stream. The
#' function is therefore deterministic --- two calls with the same \code{x},
#' \code{family}, and \code{n_starts} return the same vector, so a fit seeded by
#' these values is reproducible without any further precaution. Two consequences
#' are worth stating explicitly: \code{\link[base]{set.seed}} has no effect on
#' \code{gkwgetstartvalues}, and the function neither reads, creates, nor
#' advances \code{.Random.seed}, so it cannot perturb simulations running
#' alongside it. To widen the search, raise \code{n_starts} rather than looking
#' for a seed argument.
#'
#' Parameter constraints: all returned parameters are strictly positive and
#' bounded to family-specific boxes: \code{alpha} and \code{beta} in
#' \eqn{[0.1, 50.0]}, \code{gamma} in \eqn{[0.1, 10.0]} for GKw/BKw (or
#' \eqn{[0.1, 20.0]} for Mc, \eqn{[0.1, 50.0]} for Beta), \code{delta} in
#' \eqn{[0.01, 10.0]} (or \eqn{[0.1, 20.0]} for Mc, \eqn{[0.1, 50.0]} for Beta),
#' and \code{lambda} in \eqn{[0.1, 20.0]}.
#'
#' The function issues warnings for empty input vectors, observations outside
#' the open interval \eqn{(0, 1)} (clamped to it), sample sizes less than 10
#' (unreliable estimation), or failure to find valid parameter estimates
#' (returns defaults).
#'
#' @examples
#' \donttest{
#' # Generate sample data from a Beta distribution. set.seed() here makes the
#' # SAMPLE reproducible; gkwgetstartvalues() itself is deterministic and is
#' # unaffected by the seed (see the Determinism note in Details).
#' set.seed(123)
#' x <- rbeta(100, shape1 = 2, shape2 = 3)
#'
#' # Estimate Beta parameters
#' params_beta <- gkwgetstartvalues(x, family = "beta")
#' print(params_beta)
#'
#' # Estimate Kumaraswamy parameters
#' params_kw <- gkwgetstartvalues(x, family = "kw")
#' print(params_kw)
#'
#' # Estimate GKw parameters with more starting points
#' params_gkw <- gkwgetstartvalues(x, family = "gkw", n_starts = 10)
#' print(params_gkw)
#'
#' # Deterministic: the seed in force does not change the answer, and the
#' # function does not consume draws from R's stream.
#' set.seed(1)
#' identical(gkwgetstartvalues(x, family = "kw"), params_kw)
#' set.seed(9999)
#' identical(gkwgetstartvalues(x, family = "kw"), params_kw)
#'
#' before <- .Random.seed
#' invisible(gkwgetstartvalues(x, family = "kw"))
#' identical(before, .Random.seed)
#' }
#'
#' @references
#' Jones, M. C. (2009). Kumaraswamy's distribution: A beta-type distribution
#' with some tractability advantages. *Statistical Methodology*, *6*(1), 70--81.
#' \doi{10.1016/j.stamet.2008.04.001}
#'
#' @seealso
#' \code{\link{llgkw}}, \code{\link{llbkw}}, \code{\link{llkkw}},
#' \code{\link{llekw}}, \code{\link{llmc}}, \code{\link{llkw}},
#' \code{\link{llbeta}} (the objectives these values are meant to seed),
#' \code{\link[stats]{optim}}
#'
#' @export
gkwgetstartvalues <- function(x, family = "gkw", n_starts = 5L) {
  if (!is.numeric(x)) {
    stop("'x' must be numeric")
  }
  if (!is.character(family) || length(family) != 1L || is.na(family)) {
    stop("'family' must be a single non-missing character string")
  }
  if (!is.numeric(n_starts) || length(n_starts) != 1L || is.na(n_starts) ||
      !is.finite(n_starts) || n_starts < 1 ||
      n_starts > .Machine$integer.max || n_starts != trunc(n_starts)) {
    stop("'n_starts' must be a single positive integer")
  }

  .Call("_gkwdist_gkwgetstartvalues",
        as.numeric(x), family, as.integer(n_starts),
        PACKAGE = "gkwdist")
}
