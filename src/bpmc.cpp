/**
 * @file bpmc.cpp
 * @brief Beta-Power / McDonald (BP/Mc) Distribution Functions
 * 
 * @details
 * This file implements the full suite of distribution functions for the
 * three-parameter Beta-Power (BP) or McDonald (Mc) distribution, which is
 * a sub-family of the Generalized Kumaraswamy (GKw) distribution obtained
 * by setting α = 1 and β = 1.
 * 
 * **Relationship to GKw:**
 * \deqn{BP(\gamma, \delta, \lambda) = GKw(1, 1, \gamma, \delta, \lambda)}
 * 
 * The BP distribution has probability density function:
 * \deqn{
 *   f(x; \gamma, \delta, \lambda) = 
 *   \frac{\lambda}{B(\gamma, \delta+1)} x^{\gamma\lambda-1} (1-x^\lambda)^\delta
 * }
 * for \eqn{x \in (0,1)}, where \eqn{B(\cdot,\cdot)} is the Beta function.
 * 
 * **Derivation from GKw:**
 * Setting α=1 and β=1 in the GKw PDF:
 * - \eqn{x^{\alpha-1} = x^0 = 1}
 * - \eqn{(1-x^\alpha)^{\beta-1} = (1-x)^0 = 1}
 * - \eqn{[1-(1-x^\alpha)^\beta] = [1-(1-x)] = x}
 * - \eqn{[1-(1-x^\alpha)^\beta]^{\gamma\lambda-1} = x^{\gamma\lambda-1}}
 * - \eqn{\{1-[1-(1-x^\alpha)^\beta]^\lambda\}^\delta = (1-x^\lambda)^\delta}
 * - The Beta function becomes: \eqn{B(\gamma, \delta+1)}
 * 
 * The cumulative distribution function is:
 * \deqn{
 *   F(x) = I_{x^\lambda}(\gamma, \delta+1)
 * }
 * where \eqn{I_y(a,b)} is the regularized incomplete Beta function.
 * 
 * The quantile function (inverse CDF) is:
 * \deqn{
 *   Q(p) = \left[Q_{Beta}(p; \gamma, \delta+1)\right]^{1/\lambda}
 * }
 * 
 * **Parameter Constraints:**
 * - \eqn{\gamma > 0} (shape parameter)
 * - \eqn{\delta \geq 0} (shape parameter)
 * - \eqn{\lambda > 0} (power parameter)
 * 
 * **Special Cases:**
 * | Distribution | Condition | Relation |
 * |--------------|-----------|----------|
 * | Power function | \eqn{\delta = 0} | BP(γ, 0, λ) |
 * | Beta | \eqn{\lambda = 1} | Beta(γ, δ+1) |
 * 
 * **Random Variate Generation:**
 * Uses transformation method:
 * 1. Generate \eqn{U \sim Beta(\gamma, \delta+1)}
 * 2. Return \eqn{X = U^{1/\lambda}}
 * 
 * **Numerical Stability:**
 * All computations use log-space arithmetic and numerically stable helper
 * functions from utils.h to prevent overflow/underflow.
 * 
 * **Implemented Functions:**
 * - dmc(): Probability density function (PDF)
 * - pmc(): Cumulative distribution function (CDF)
 * - qmc(): Quantile function (inverse CDF)
 * - rmc(): Random variate generation
 * - llmc(): Negative log-likelihood for MLE
 * - grmc(): Gradient of negative log-likelihood
 * - hsmc(): Hessian of negative log-likelihood
 * 
 * **Alternative Names:**
 * This distribution is also known as:
 * - McDonald distribution (McDonald, 1984)
 * - Generalized Beta of the first kind
 * - Libby-Novick Beta
 * 
 * @author Lopes, J. E.
 * @date 2025-01-07
 * 
 * @see gkw.cpp for the parent distribution
 * @see utils.h for numerical stability functions and parameter validators
 * 
 * @note All functions use R's vectorization conventions with parameter recycling.
 * @note Thread-safe: No global state is modified.
 */

// [[Rcpp::plugins(cpp11)]]
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include "utils.h"


// ============================================================================
// PROBABILITY DENSITY FUNCTION
// ============================================================================

/**
 * @brief Probability Density Function of the BP/McDonald Distribution
 * 
 * Computes the density (or log-density) for the Beta-Power distribution
 * at specified quantiles.
 * 
 * @param x Vector of quantiles (values in (0,1))
 * @param gamma Shape parameter vector (γ > 0)
 * @param delta Shape parameter vector (δ ≥ 0)
 * @param lambda Power parameter vector (λ > 0)
 * @param log_prob If TRUE, returns log-density; otherwise returns density
 * 
 * @return NumericVector of density values (or log-density if log_prob=TRUE)
 * 
 * @details
 * The log-density is computed as:
 * \deqn{
 *   \log f(x) = \log(\lambda) - \log B(\gamma, \delta+1)
 *   + (\gamma\lambda-1)\log(x) + \delta\log(1-x^\lambda)
 * }
 * 
 * @note Exported as .dmc_cpp for internal package use
 */
// [[Rcpp::export(.dmc_cpp, rng = false)]]
Rcpp::NumericVector dmc(
    const arma::vec& x,
    const Rcpp::NumericVector& gamma,
    const Rcpp::NumericVector& delta,
    const Rcpp::NumericVector& lambda,
    bool log_prob = false
) {
  // Convert R vectors to Armadillo vectors
  arma::vec g_vec(gamma.begin(), gamma.size());
  arma::vec d_vec(delta.begin(), delta.size());
  arma::vec l_vec(lambda.begin(), lambda.size());
  
  // Determine output length for recycling
  // Zero-length input: follow R's recycling convention and return an empty
  // vector, as dbeta(numeric(0), 1, 1) does. This also guards the
  // `i % vec.n_elem` recycling below against integer division by zero.
  if (x.n_elem == 0 || g_vec.n_elem == 0 || d_vec.n_elem == 0 || l_vec.n_elem == 0) {
    return Rcpp::NumericVector(0);
  }

  size_t N = std::max({x.n_elem, g_vec.n_elem, d_vec.n_elem, l_vec.n_elem});
  
  // Initialize result with appropriate default
  arma::vec out(N);
  out.fill(log_prob ? R_NegInf : 0.0);
  bool bad_par = false;
  
  for (size_t i = 0; i < N; i++) {
    // Extract recycled parameters
    double gg = g_vec[i % g_vec.n_elem];
    double dd = d_vec[i % d_vec.n_elem];
    double ll = l_vec[i % l_vec.n_elem];
    double xx = x[i % x.n_elem];
    
    // Validate parameters
    if (!check_bp_pars(gg, dd, ll)) {
      bad_par = true;
      continue;
    }
    
    // Missing and undefined input propagates, as base R does: dbeta(NA) is NA
    // and dbeta(NaN) is NaN. Both used to fall into the "outside the support"
    // branch below -- !R_finite() is true for a NaN -- and were silently
    // replaced by the fill value, 0 or -Inf in log. NA_REAL is itself a NaN
    // carrying a distinguishing payload, so R_IsNA() must be asked first.
    if (ISNAN(xx)) {
      out(i) = R_IsNA(xx) ? NA_REAL : R_NaN;
      continue;
    }
    
    // The closed boundaries carry the limiting density, as base R does:
    // dbeta(0, 0.5, 1) is Inf and dbeta(1, 2, 1) is 2, where this package
    // returned 0 at both ends. Anything strictly outside stays 0.
    if (xx == 0.0 || xx == 1.0) {
      out(i) = gkw_boundary_pdf(xx == 0.0, 1.0, 1.0, gg, dd, ll, log_prob);
      continue;
    }
    
    // Check support: x must be in (0, 1)
    if (xx <= 0.0 || xx >= 1.0 || !R_finite(xx)) {
      continue;
    }
    
    // ---- Log-space computation of density ----
    
    // Normalization constant: log(λ / B(γ, δ+1))
    double logB = R::lbeta(gg, dd + 1.0);
    double logCst = safe_log(ll) - logB;
    
    // Exponent: γλ - 1
    double exponent = gg * ll - 1.0;
    double lx = safe_log(xx);
    
    // Term 1: (γλ - 1) * log(x)
    double term1 = exponent * lx;

    // Term 2: δ * log(1 - x^λ), formed from λ·log(x) so the subtraction never
    // happens in linear space. Building x^λ first and then log(1 - x^λ) throws
    // away exactly the digits that matter as x approaches 1: doubles are spaced
    // 2.2e-16 apart there, so 1 - x^λ carries an absolute error of one ulp of 1
    // however small it is, and x^λ rounds to 1 outright at 1 - x ~ 1e-16. The
    // former `if (x_pow_l >= 1.0) continue;` then returned a density of zero
    // where the true density is finite. At γ=1.5, δ=2, λ=0.8 the log-density
    // was off by 0.446 nats at x = 1 - 1e-16 and dmc() disagreed with
    // dgkw(x, 1, 1, γ, δ, λ), which is the same distribution.
    //
    // Guarded on δ because δ = 0 with log(1 - x^λ) at the boundary would give
    // 0 * -Inf = NaN; the same guard llmc(), grmc() and dgkw() already carry.
    double term2 = 0.0;
    if (dd != 0.0) {
      term2 = dd * gkw_log1mexp(ll * lx);
    }

    // Assemble log-density
    double log_pdf = logCst + term1 + term2;

    // Past GKW_LBETA_SADDLE the sum rounds to eps * |logB|: write it as
    // log(λ) + (λ - 1) log(x) + K with the Beta(γ, δ+1) kernel K at y = x^λ
    if (std::fabs(logB) > GKW_LBETA_SADDLE) {
      const double log_y = ll * lx;
      log_pdf = safe_log(ll) +
        gkw_log_beta_kernel(log_y, gkw_log1mexp(log_y), gg, dd + 1.0, logB);
      if (ll != 1.0) log_pdf += (ll - 1.0) * lx;
    }

    // Validate result
    if (!R_finite(log_pdf)) {
      continue;
    }
    
    // Return appropriate scale
    out(i) = log_prob ? log_pdf : safe_exp(log_pdf);
  }
  
  if (bad_par) {
    gkw_warning("dmc: invalid parameters");
  }
  
  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// CUMULATIVE DISTRIBUTION FUNCTION
// ============================================================================

/**
 * @brief Cumulative Distribution Function of the BP/McDonald Distribution
 * 
 * Computes the cumulative probability for the Beta-Power distribution
 * at specified quantiles.
 * 
 * @param q Vector of quantiles
 * @param gamma Shape parameter vector (γ > 0)
 * @param delta Shape parameter vector (δ ≥ 0)
 * @param lambda Power parameter vector (λ > 0)
 * @param lower_tail If TRUE, returns P(X ≤ q); otherwise P(X > q)
 * @param log_p If TRUE, returns log-probability
 * 
 * @return NumericVector of cumulative probabilities
 * 
 * @details
 * The CDF is computed as:
 * \deqn{F(x) = I_{x^\lambda}(\gamma, \delta+1)}
 * where \eqn{I_y(a,b)} is the regularized incomplete Beta function.
 * 
 * @note Exported as .pmc_cpp for internal package use
 */
// [[Rcpp::export(.pmc_cpp, rng = false)]]
Rcpp::NumericVector pmc(
    const arma::vec& q,
    const Rcpp::NumericVector& gamma,
    const Rcpp::NumericVector& delta,
    const Rcpp::NumericVector& lambda,
    bool lower_tail = true,
    bool log_p = false
) {
  // Convert R vectors to Armadillo vectors
  arma::vec g_vec(gamma.begin(), gamma.size());
  arma::vec d_vec(delta.begin(), delta.size());
  arma::vec l_vec(lambda.begin(), lambda.size());
  
  // Determine output length for recycling
  // Zero-length input: follow R's recycling convention and return an empty
  // vector, as dbeta(numeric(0), 1, 1) does. This also guards the
  // `i % vec.n_elem` recycling below against integer division by zero.
  if (q.n_elem == 0 || g_vec.n_elem == 0 || d_vec.n_elem == 0 || l_vec.n_elem == 0) {
    return Rcpp::NumericVector(0);
  }

  size_t N = std::max({q.n_elem, g_vec.n_elem, d_vec.n_elem, l_vec.n_elem});
  
  arma::vec out(N);
  bool bad_par = false;
  
  for (size_t i = 0; i < N; i++) {
    // Extract recycled parameters
    double gg = g_vec[i % g_vec.n_elem];
    double dd = d_vec[i % d_vec.n_elem];
    double ll = l_vec[i % l_vec.n_elem];
    double xx = q[i % q.n_elem];
    
    // Validate parameters
    if (!check_bp_pars(gg, dd, ll)) {
      out(i) = NA_REAL;
      bad_par = true;
      continue;
    }
    
    // Missing and undefined input propagates, as in d*() above.
    if (ISNAN(xx)) {
      out(i) = R_IsNA(xx) ? NA_REAL : R_NaN;
      continue;
    }
    
    // Handle boundary: q ≤ 0
    if (xx <= 0.0) {
      double val0 = lower_tail ? 0.0 : 1.0;
      out(i) = log_p ? safe_log(val0) : val0;
      continue;
    }
    
    // Handle boundary: q ≥ 1
    if (xx >= 1.0) {
      double val1 = lower_tail ? 1.0 : 0.0;
      out(i) = log_p ? safe_log(val1) : val1;
      continue;
    }
    
    // ---- Cumulative probability ----
    // F = I_{x^lambda}(gamma, delta+1). lower_tail and log_p go straight to
    // R::pbeta: computing p first and then forming 1 - p or log(p) lost the
    // whole upper tail (pmc(1 - 1e-06, 2, 3, 2.5, lower.tail = FALSE) returned
    // exactly 0 against a true 1.95e-22).
    //
    // The remaining loss is in the argument rather than the tail flag. Once
    // x^lambda passes 1/2 a double can hold it no more finely than 1.1e-16, so
    // the upper tail -- which is a function of 1 - x^lambda alone -- is
    // quantised to whatever that leaves. Against a 120-digit incomplete beta,
    // pmc(x, 1.5, 2, 0.8, lower.tail = FALSE) was 95% relative in error by
    // x = 1 - 1.1e-16, and 8.3e-04 out by 1 - 1e-13.
    //
    // I_y(a,b) = 1 - I_{1-y}(b,a) is exact, and 1 - x^lambda comes from -expm1
    // of the same exponent that produces x^lambda, at full relative accuracy.
    // Reflecting sends the small quantity into pbeta and the large one out of
    // it. Below the crossover the direct form is already the one holding the
    // small quantity and is used for both tails. LOG1MEXP_CROSSOVER is -log(2),
    // the same crossover gkw_log1mexp() uses to decide which of x^lambda and
    // 1 - x^lambda a double can hold.
    //
    // The lower tail on the probability scale is reflected as well whenever
    // x^lambda is rounded (lambda != 1): its value depends on 1 - x^lambda, and
    // the rounding error of 1.1e-16 is multiplied by the slope of the CDF, of
    // order gamma. With lambda = 1 the argument is x itself, exact, and the
    // direct call is R::pbeta on the same argument.
    const double DBL_MIN_NORMAL = std::numeric_limits<double>::min();
    double log_x = std::log(xx);
    double log_xpow = ll * log_x;
    const bool reflect = !lower_tail || log_p || ll != 1.0;
    if (reflect && log_xpow > LOG1MEXP_CROSSOVER) {
      // Reflect through I_y(g, d+1) = 1 - I_{1-y}(d+1, g) for both upper tail
      // and log lower tail near 1, bridging subnormal 1 - x^lambda (including
      // when ll * log(x) itself underflows) via log space.
      double log_1m_xpow = (log_xpow > -DBL_MIN_NORMAL)
          ? (std::log(ll) + std::log(-log_x))
          : gkw_log1mexp(log_xpow);
      if (log_1m_xpow < LOG_DBL_MIN) {
        out(i) = gkw_pbeta_from_log(log_1m_xpow, dd + 1.0, gg, !lower_tail, log_p);
      } else {
        out(i) = gkw_pbeta(-std::expm1(log_xpow), dd + 1.0, gg, !lower_tail, log_p);
      }
    } else if (log_xpow < LOG_DBL_MIN) {
      // x^lambda is a subnormal or 0 here and R::pbeta returned 0, yet
      // I_y(gamma, delta+1) is not small when gamma is: y^gamma is e^-46 at
      // y = e^-921, gamma = 0.05. gkw_pbeta_from_log() carries y through its
      // logarithm and the leading term of the incomplete beta.
      out(i) = gkw_pbeta_from_log(log_xpow, gg, dd + 1.0, lower_tail, log_p);
    } else {
      // std::pow rather than exp(log_xpow): C99 requires pow(x, 1.0) == x
      // exactly, so pmc(x, g, d, 1) is bit-for-bit R::pbeta(x, g, d+1) on every
      // platform. The round trip through exp(1 * log(x)) is not: it already
      // misses on 2 of 9 ordinary x under glibc, and misses on a different
      // pair under the macOS ARM64 libm. std::pow is also the more accurate
      // form -- see the note on safe_pow() in utils.h.
      out(i) = gkw_pbeta(std::pow(xx, ll), gg, dd + 1.0, lower_tail, log_p);
    }
  }
  
  if (bad_par) {
    gkw_warning("pmc: NAs produced");
  }
  
  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// QUANTILE FUNCTION
// ============================================================================

/**
 * @brief Quantile Function (Inverse CDF) of the BP/McDonald Distribution
 * 
 * Computes quantiles for the Beta-Power distribution
 * given probability values.
 * 
 * @param p Vector of probabilities (values in [0,1])
 * @param gamma Shape parameter vector (γ > 0)
 * @param delta Shape parameter vector (δ ≥ 0)
 * @param lambda Power parameter vector (λ > 0)
 * @param lower_tail If TRUE, probabilities are P(X ≤ x); otherwise P(X > x)
 * @param log_p If TRUE, probabilities are given as log(p)
 * 
 * @return NumericVector of quantiles
 * 
 * @details
 * The quantile function inverts the CDF:
 * \deqn{Q(p) = \left[Q_{Beta}(p; \gamma, \delta+1)\right]^{1/\lambda}}
 * 
 * @note Exported as .qmc_cpp for internal package use
 */
// [[Rcpp::export(.qmc_cpp, rng = false)]]
Rcpp::NumericVector qmc(
    const arma::vec& p,
    const Rcpp::NumericVector& gamma,
    const Rcpp::NumericVector& delta,
    const Rcpp::NumericVector& lambda,
    bool lower_tail = true,
    bool log_p = false
) {
  // Convert R vectors to Armadillo vectors
  arma::vec g_vec(gamma.begin(), gamma.size());
  arma::vec d_vec(delta.begin(), delta.size());
  arma::vec l_vec(lambda.begin(), lambda.size());
  
  // Determine output length for recycling
  // Zero-length input: follow R's recycling convention and return an empty
  // vector, as dbeta(numeric(0), 1, 1) does. This also guards the
  // `i % vec.n_elem` recycling below against integer division by zero.
  if (p.n_elem == 0 || g_vec.n_elem == 0 || d_vec.n_elem == 0 || l_vec.n_elem == 0) {
    return Rcpp::NumericVector(0);
  }

  size_t N = std::max({p.n_elem, g_vec.n_elem, d_vec.n_elem, l_vec.n_elem});
  
  arma::vec out(N);
  bool bad_par = false;
  
  for (size_t i = 0; i < N; i++) {
    // Extract recycled parameters
    double gg = g_vec[i % g_vec.n_elem];
    double dd = d_vec[i % d_vec.n_elem];
    double ll = l_vec[i % l_vec.n_elem];
    double pp = p[i % p.n_elem];
    
    // Validate parameters
    if (!check_bp_pars(gg, dd, ll)) {
      out(i) = NA_REAL;
      bad_par = true;
      continue;
    }
    
    // ---- Normalise the probability, without leaving log space ----
    // The former code did exp(log p) and then 1 - p in linear space. The first
    // flushed the deep tail to zero (qbeta_(-1000, 2, 3, log.p = TRUE) gave 0
    // against a true 2.25e-218); the second cost the upper tail.
    // Missing and undefined input propagates.
    if (ISNAN(pp)) {
      out(i) = R_IsNA(pp) ? NA_REAL : R_NaN;
      continue;
    }
    
    // A probability outside its range has no quantile. The wrappers have
    // always warned that such a value "will produce NaN"; the C++ saturated
    // at 0 or 1 instead, which are outside the open support and which
    // defensive code testing is.nan() could not detect.
    if (log_p ? (pp > 0.0) : (pp < 0.0 || pp > 1.0)) {
      out(i) = R_NaN;
      continue;
    }

    // x = [I^-1_{gamma,delta+1}(u)]^(1/lambda), with both flags passed through.
    //
    // std::pow(y, 1/lambda) is kept wherever y is a normal double at most 1/2.
    // Above 1/2 the upper tail lives in 1 - y, which a double near 1 holds only
    // to 1.1e-16, so log(y) comes from gkw_log_qbeta() through the reflected
    // quantile, as in qbkw(). Below DBL_MIN, R::qbeta returned 0 while
    // x = y^(1/lambda) is ordinary for large lambda; gkw_log_qbeta_tiny()
    // carries y through the leading term of the incomplete beta there.
    //
    // The side of 1/2 comes from gkw_qbeta_upper_half(), so R::qbeta is only
    // asked for a root at most 1/2.
    const double DBL_MIN_NORMAL = std::numeric_limits<double>::min();
    if (gkw_qbeta_upper_half(pp, gg, dd + 1.0, lower_tail, log_p)) {
      double log_y, log_1my;
      gkw_log_qbeta_upper(pp, gg, dd + 1.0, lower_tail, log_p, log_y, log_1my);
      if (log_1my < LOG_DBL_MIN) {
        // log(y) = log(1 - exp(log_1my)) ~ -exp(log_1my); divide by ll in log space
        out(i) = std::exp(-std::exp(log_1my - std::log(ll)));
      } else {
        out(i) = std::exp(log_y / ll);
      }
    } else {
      double log_y;
      const double y = gkw_qbeta_small_root(pp, gg, dd + 1.0, lower_tail, log_p, log_y);
      if (y < DBL_MIN_NORMAL) {
        out(i) = std::exp(log_y / ll);
      } else {
        out(i) = std::pow(y, 1.0 / ll);
      }
    }
  }
  
  if (bad_par) {
    gkw_warning("qmc: NAs produced");
  }
  
  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// RANDOM NUMBER GENERATION
// ============================================================================

/**
 * @brief Random Variate Generation for the BP/McDonald Distribution
 * 
 * Generates random samples from the Beta-Power distribution
 * using the transformation method.
 * 
 * @param n Number of random variates to generate
 * @param gamma Shape parameter vector (γ > 0)
 * @param delta Shape parameter vector (δ ≥ 0)
 * @param lambda Power parameter vector (λ > 0)
 * 
 * @return NumericVector of n random variates from BP distribution
 * 
 * @details
 * Algorithm:
 * 1. Generate U ~ Beta(γ, δ+1)
 * 2. Return X = U^(1/λ)
 * 
 * @note Exported as .rmc_cpp for internal package use
 */
// [[Rcpp::export(.rmc_cpp)]]
Rcpp::NumericVector rmc(
    int n,
    const Rcpp::NumericVector& gamma,
    const Rcpp::NumericVector& delta,
    const Rcpp::NumericVector& lambda
) {
  // n = 0 returns numeric(0), matching stats::rbeta(0, 2, 3). Only a
  // negative n is an error.
  if (n < 0) {
    Rcpp::stop("rmc: n must be non-negative");
  }
  if (n == 0) {
    return Rcpp::NumericVector(0);
  }
  
  // Convert R vectors to Armadillo vectors
  arma::vec g_vec(gamma.begin(), gamma.size());
  arma::vec d_vec(delta.begin(), delta.size());
  arma::vec l_vec(lambda.begin(), lambda.size());
  
  // A zero-length parameter cannot be recycled. Match R's convention
  // (rbeta(3, numeric(0), 1) is NA NA NA with a warning) instead of
  // reaching the `i % vec.n_elem` recycling with a zero divisor.
  if (g_vec.n_elem == 0 || d_vec.n_elem == 0 || l_vec.n_elem == 0) {
    gkw_warning("rmc: NAs produced");
    return Rcpp::NumericVector(n, NA_REAL);
  }

  arma::vec out(n);

  // One warning per call, not one per element. Warning inside the loop cost 51x
  // on 50,000 values with half the parameters invalid, and under
  // options(warn = 2) each call longjmps out of the loop through C++ frames
  // holding live Armadillo objects. R's own convention is a single
  // "NAs produced" per call.
  bool bad_par = false;

  for (int i = 0; i < n; i++) {
    // Extract recycled parameters (direct modulo, no intermediate variable)
    double gg = g_vec[i % g_vec.n_elem];
    double dd = d_vec[i % d_vec.n_elem];
    double ll = l_vec[i % l_vec.n_elem];
    
    // Validate parameters
    if (!check_bp_pars(gg, dd, ll)) {
      out(i) = NA_REAL;
      bad_par = true;
      continue;
    }
    
    // Generate U ~ Beta(γ, δ+1); for small γ the draw is made in log space,
    // since U itself underflows, and for γ far above δ + 1, since 1 - U is lost.
    double U, log_U, log_1mU;
    if (gkw_rbeta_log(gg, dd + 1.0, U, log_U, log_1mU)) {
      // X = exp(log(U) / λ) is exact even where U underflows. With U near 1 and
      // log(1 - U) below log(DBL_MIN), log(U) ~ -exp(log(1 - U)) is divided by λ
      // in log space, as in qmc(), since log(U) itself is subnormal.
      if (log_1mU < LOG_DBL_MIN) {
        out(i) = std::exp(-std::exp(log_1mU - std::log(ll)));
      } else {
        out(i) = std::exp(log_U / ll);
      }
      continue;
    }

    // Transform: X = U^(1/λ) in log space (avoids 1/λ underflow for huge λ)
    double xval;
    if (ll == 1.0) {
      xval = U;
    } else if (U <= 0.0) {
      xval = 0.0;
    } else {
      xval = std::exp(std::log(U) / ll);
    }
    
    // Clamp to valid support
    xval = std::max(0.0, std::min(1.0, xval));
    
    out(i) = xval;
  }

  if (bad_par) {
    gkw_warning("rmc: NAs produced");
  }

  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// NEGATIVE LOG-LIKELIHOOD FUNCTION
// ============================================================================

/**
 * @brief Negative Log-Likelihood for BP/McDonald Distribution
 * 
 * Computes the negative log-likelihood function for parameter estimation
 * via maximum likelihood.
 * 
 * @param par Parameter vector of length 3: (γ, δ, λ)
 * @param data Vector of observations (must be in (0,1))
 * 
 * @return Negative log-likelihood value (scalar)
 * 
 * @details
 * The log-likelihood for n observations is:
 * \deqn{
 *   \ell(\theta) = n[\ln\lambda - \ln B(\gamma,\delta+1)]
 *   + (\gamma\lambda-1)\sum\ln x_i + \delta\sum\ln(1-x_i^\lambda)
 * }
 * 
 * Returns +Inf for invalid parameters or data outside (0,1).
 * 
 * @note Exported as .llmc_cpp for internal package use
 */
// [[Rcpp::export(.llmc_cpp, rng = false)]]
double llmc(const Rcpp::NumericVector& par, const Rcpp::NumericVector& data) {
  // Validate parameter vector length
  if (par.size() < 3) return R_PosInf;
  
  // Extract parameters
  double gamma = par[0];
  double delta = par[1];
  double lambda = par[2];
  
  // Validate parameters using consistent checker
  if (!check_bp_pars(gamma, delta, lambda)) return R_PosInf;
  
  // Convert and validate data
  arma::vec x = Rcpp::as<arma::vec>(data);
  if (x.n_elem < 1 || x.has_nan() || arma::any(x <= 0.0) || arma::any(x >= 1.0)) return R_PosInf;
  
  int n = x.n_elem;

  // log B(γ, δ+1) via R::lbeta, at every γ and δ. The former code switched to
  // lgamma(γ) + lgamma(δ+1) - lgamma(γ+δ+1) above 100, which is the very
  // cancellation R::lbeta exists to avoid. At γ = 1e12, δ = 2 the two outer
  // lgamma values are 2.66e13, where one ulp is 3.9e-03, so their difference
  // cannot resolve an answer of -82.2 any better than that:
  //
  //   R::lbeta(1e12, 3)                       -82.1999161672287  (exact)
  //   lgamma(1e12) + lgamma(3) - lgamma(1e12+3)  -82.203125      (off by 3.2e-03)
  //
  // dmc() and llbeta() always called R::lbeta, so llmc() also disagreed with
  // -sum(dmc(..., log = TRUE)) and with llbeta() at λ = 1, where the two are
  // the same model.
  double log_B = R::lbeta(gamma, delta + 1.0);

  // Constant term: n * [log(λ) - log(B(γ, δ+1))]
  double log_lambda = safe_log(lambda);
  double const_term = n * (log_lambda - log_B);
  
  // Calculate γλ - 1
  double gl_minus_1 = gamma * lambda - 1.0;
  
  // Initialize accumulators
  double sum_term1 = 0.0;  // (γλ-1) * Σlog(x)
  double sum_term2 = 0.0;  // δ * Σlog(1-x^λ)
  
  for (int i = 0; i < n; i++) {
    // Observations are used as given. Clamping them to [1e-10, 1-1e-10] moved
    // the likelihood by (γλ-1)(log(1e-10) - log(x)) nats -- 23 nats for a
    // single observation at 1e-20 -- and made llmc() disagree with llbeta()
    // at λ = 1, where the two are the same model. Validation above already
    // guarantees x is strictly inside (0,1), so log(x) is finite.
    double log_xi = std::log(x(i));

    // Term 1: (γλ-1) * log(x)
    sum_term1 += gl_minus_1 * log_xi;

    // Term 2: δ * log(1-x^λ), formed from λ*log(x) so the subtraction never
    // happens in linear space. llmc() used log1p(-x^λ), which cannot recover
    // the digits x^λ has already lost, so the objective and its gradient
    // disagreed as x approached 1.
    //
    // log(-expm1(u)) covers x -> 1 but not x -> 0: there 1 - exp(u) is a value
    // just below 1, which doubles cannot resolve more finely than 1.1e-16, so
    // log(1 - x^λ) came back one ulp of 1 wide however small x^λ actually was.
    // gkw_log1mexp() switches to log1p(-exp(u)) past -log(2) and keeps the full
    // relative accuracy; at δ = 1e12 that ulp was worth 2.6e-05 nats.
    // Guarded on δ because δ = 0 with an underflowing term would give 0 * -Inf.
    if (delta > 0.0) {
      sum_term2 += delta * gkw_log1mexp(lambda * log_xi);
    }
  }
  
  double loglike = const_term + sum_term1 + sum_term2;

  // Past GKW_LBETA_SADDLE the sum rounds to n * eps * |log B|; sum the
  // per-observation form of dmc() with the saddle-point Beta kernel instead
  if (std::fabs(log_B) > GKW_LBETA_SADDLE) {
    loglike = 0.0;
    for (int i = 0; i < n; i++) {
      const double log_xi = std::log(x(i));
      const double log_y = lambda * log_xi;
      double lf = log_lambda +
        gkw_log_beta_kernel(log_y, gkw_log1mexp(log_y), gamma, delta + 1.0, log_B);
      if (lambda != 1.0) lf += (lambda - 1.0) * log_xi;
      loglike += lf;
    }
  }

  // Check for invalid results
  if (!std::isfinite(loglike)) return R_PosInf;
  
  return -loglike;
}


// ============================================================================
// GRADIENT OF NEGATIVE LOG-LIKELIHOOD
// ============================================================================

/**
 * @brief Gradient of Negative Log-Likelihood for BP/McDonald Distribution
 * 
 * Computes the gradient vector of the negative log-likelihood for
 * optimization-based parameter estimation.
 * 
 * @param par Parameter vector of length 3: (γ, δ, λ)
 * @param data Vector of observations (must be in (0,1))
 * 
 * @return NumericVector of length 3 containing partial derivatives
 *         with respect to (γ, δ, λ)
 * 
 * @details
 * The gradient components are:
 * - ∂ℓ/∂γ = -n[ψ(γ) - ψ(γ+δ+1)] + λ Σlog(x)
 * - ∂ℓ/∂δ = -n[ψ(δ+1) - ψ(γ+δ+1)] + Σlog(1-x^λ)
 * - ∂ℓ/∂λ = n/λ + γ Σlog(x) - δ Σ[x^λ log(x)/(1-x^λ)]
 * 
 * @note Exported as .grmc_cpp for internal package use
 */
// [[Rcpp::export(.grmc_cpp, rng = false)]]
Rcpp::NumericVector grmc(const Rcpp::NumericVector& par, const Rcpp::NumericVector& data) {
  // Validate parameter vector length
  if (par.size() < 3) {
    gkw_warning("Parameter vector must have at least 3 elements for Mc");
    return Rcpp::NumericVector(3, R_NaN);
  }
  
  // Extract parameters
  double gamma = par[0];
  double delta = par[1];
  double lambda = par[2];
  
  // Validate parameters using consistent checker
  if (!check_bp_pars(gamma, delta, lambda)) {
    gkw_warning("Invalid parameters in grmc");
    return Rcpp::NumericVector(3, R_NaN);
  }
  
  // Convert and validate data
  arma::vec x = Rcpp::as<arma::vec>(data);
  if (x.n_elem < 1 || x.has_nan() || arma::any(x <= 0) || arma::any(x >= 1)) {
    gkw_warning("Data must be strictly in (0,1) and non-empty for grmc");
    return Rcpp::NumericVector(3, R_NaN);
  }
  
  const size_t n = x.n_elem;
  const double nd = static_cast<double>(n);
  Rcpp::NumericVector grad(3, 0.0);

  // ψ(γ+δ+1) - ψ(γ) and ψ(γ+δ+1) - ψ(δ+1) through gkw_digamma_diff(), which
  // does not cancel when one shape dominates.
  double dpsi_gamma = gkw_digamma_diff(gamma, delta + 1.0);
  double dpsi_delta = gkw_digamma_diff(delta + 1.0, gamma);

  // Initialize accumulators
  double sum_log_x = 0.0;
  double sum_log_v = 0.0;
  double sum_term_lambda = 0.0;
  
  for (size_t i = 0; i < n; i++) {
    // Observations are used as given; see the note in llmc().
    double log_xi = std::log(x(i));
    sum_log_x += log_xi;

    // v = 1 - x^λ in log space via gkw_log1mexp() so x^λ / v never divides
    // tiny by tiny and matches llmc() bit for bit.
    double log_x_lambda = lambda * log_xi;
    double log_v = gkw_log1mexp(log_x_lambda);
    sum_log_v += log_v;

    // Term for the λ gradient: x^λ log(x) / (1 - x^λ). Guarded on delta != 0
    // so an extreme boundary term never forms 0 * Inf = NaN. The product is
    // formed in log space once exp() alone would overflow (1 - x^λ < 1e-304);
    // log(x) <= -1.1e-16 for a double x < 1, so its magnitude argument is unused.
    if (delta != 0.0) {
      sum_term_lambda += gkw_mul_small_log(log_xi, log_xi, log_x_lambda - log_v);
    }
  }
  
  // =========================================================================
  // Compute gradient of LOG-LIKELIHOOD ℓ
  // =========================================================================
  
  // ∂ℓ/∂γ = -n[ψ(γ) - ψ(γ+δ+1)] + λ·Σlog(x)
  double d_gamma = nd * dpsi_gamma + lambda * sum_log_x;
  
  // ∂ℓ/∂δ = -n[ψ(δ+1) - ψ(γ+δ+1)] + Σlog(1-x^λ)
  double d_delta = nd * dpsi_delta + sum_log_v;
  
  // ∂ℓ/∂λ = n/λ + γ·Σlog(x) - δ·Σ[x^λ*log(x)/(1-x^λ)]
  double d_lambda = nd / lambda + gamma * sum_log_x;
  if (delta != 0.0) {
    d_lambda -= delta * sum_term_lambda;
  }
  
  if (!std::isfinite(d_gamma) || !std::isfinite(d_delta) || !std::isfinite(d_lambda)) {
    gkw_warning("Gradient calculation produced non-finite values in grmc");
    return Rcpp::NumericVector(3, R_NaN);
  }
  
  // =========================================================================
  // Return NEGATIVE gradient (for minimization of negative log-likelihood)
  // =========================================================================
  grad[0] = -d_gamma;
  grad[1] = -d_delta;
  grad[2] = -d_lambda;
  
  return grad;
}


// ============================================================================
// HESSIAN OF NEGATIVE LOG-LIKELIHOOD
// ============================================================================

/**
 * @brief Hessian Matrix of Negative Log-Likelihood for BP/McDonald Distribution
 * 
 * Computes the Hessian matrix (matrix of second partial derivatives) of
 * the negative log-likelihood for standard error estimation and
 * optimization algorithms.
 * 
 * @param par Parameter vector of length 3: (γ, δ, λ)
 * @param data Vector of observations (must be in (0,1))
 * 
 * @return NumericMatrix of dimension 3×3 containing the Hessian
 * 
 * @details
 * Computes analytical second derivatives. The Hessian is symmetric.
 * Parameter ordering: (γ, δ, λ) → indices (0, 1, 2).
 * 
 * Returns NaN matrix for invalid inputs.
 * 
 * @note Exported as .hsmc_cpp for internal package use
 */
// [[Rcpp::export(.hsmc_cpp, rng = false)]]
Rcpp::NumericMatrix hsmc(const Rcpp::NumericVector& par, const Rcpp::NumericVector& data) {
  // Initialize NaN matrix for error cases
  Rcpp::NumericMatrix nanHess(3, 3);
  nanHess.fill(R_NaN);
  
  // Validate parameter vector length
  if (par.size() < 3) {
    gkw_warning("Parameter vector must have at least 3 elements for Mc");
    return nanHess;
  }
  
  // Extract parameters
  double gamma = par[0];
  double delta = par[1];
  double lambda = par[2];
  
  // Validate parameters using consistent checker
  if (!check_bp_pars(gamma, delta, lambda)) {
    gkw_warning("Invalid parameters in hsmc");
    return nanHess;
  }
  
  // Convert and validate data
  arma::vec x = Rcpp::as<arma::vec>(data);
  if (x.n_elem < 1 || x.has_nan() || arma::any(x <= 0) || arma::any(x >= 1)) {
    gkw_warning("Data must be strictly in (0,1) and non-empty for hsmc");
    return nanHess;
  }
  
  const size_t n = x.n_elem;
  const double nd = static_cast<double>(n);
  Rcpp::NumericMatrix hess(3, 3);

  double trigamma_gamma_plus_delta_plus_1 = R::trigamma(gamma + delta + 1.0);

  // Initialize accumulators for data-dependent terms
  double sum_log_x = 0.0;
  double sum_x_lambda_log_x_div_v = 0.0;
  double sum_lambda_term = 0.0;
  
  for (size_t i = 0; i < n; i++) {
    // Observations are used as given; see the note in llmc().
    double log_xi = std::log(x(i));
    sum_log_x += log_xi;

    // Evaluate ratios in log space so v*v never underflows prematurely when
    // v < 1.5e-154 (matches hsgkw()).
    double log_x_lambda = lambda * log_xi;
    double log_v = gkw_log1mexp(log_x_lambda);

    // Term for H[δ,λ]: Σ[x^λ*log(x)/(1-x^λ)]
    sum_x_lambda_log_x_div_v += log_xi * std::exp(log_x_lambda - log_v);

    // Term for H[λ,λ]: Σ[x^λ*(log(x))²/(1-x^λ)²], guarded on delta != 0.
    // Fold 2*log(-log_xi) inside the single exp() so neither v*v underflows
    // nor exp(-2*log_v) overflows prematurely when the product is finite.
    if (delta != 0.0) {
      sum_lambda_term += std::exp(log_x_lambda + 2.0 * std::log(-log_xi) - 2.0 * log_v);
    }
  }
  
  // =========================================================================
  // Compute Hessian of LOG-LIKELIHOOD ℓ (not negative log-likelihood)
  // =========================================================================
  
  // H[γ,γ] = ∂²ℓ/∂γ² = -n[ψ'(γ) - ψ'(γ+δ+1)]
  double H_gamma_gamma = -nd * gkw_trigamma_diff(gamma, delta + 1.0);
  
  // H[γ,δ] = ∂²ℓ/∂γ∂δ = n·ψ'(γ+δ+1)
  double H_gamma_delta = nd * trigamma_gamma_plus_delta_plus_1;
  
  // H[γ,λ] = ∂²ℓ/∂γ∂λ = Σlog(x)
  double H_gamma_lambda = sum_log_x;
  
  // H[δ,δ] = ∂²ℓ/∂δ² = -n[ψ'(δ+1) - ψ'(γ+δ+1)]
  double H_delta_delta = -nd * gkw_trigamma_diff(delta + 1.0, gamma);
  
  // H[δ,λ] = ∂²ℓ/∂δ∂λ = -Σ[x^λ*log(x)/(1-x^λ)]
  double H_delta_lambda = -sum_x_lambda_log_x_div_v;
  
  // H[λ,λ] = ∂²ℓ/∂λ² = -n/λ² - δ·Σ[x^λ*(log(x))²/(1-x^λ)²]
  double H_lambda_lambda = -nd / (lambda * lambda);
  if (delta != 0.0) {
    H_lambda_lambda -= delta * sum_lambda_term;
  }
  
  if (!std::isfinite(H_gamma_gamma) || !std::isfinite(H_gamma_delta) ||
      !std::isfinite(H_gamma_lambda) || !std::isfinite(H_delta_delta) ||
      !std::isfinite(H_delta_lambda) || !std::isfinite(H_lambda_lambda)) {
    gkw_warning("Hessian calculation produced non-finite values in hsmc");
    return nanHess;
  }
  
  // =========================================================================
  // Fill the Hessian matrix for NEGATIVE log-likelihood: -H
  // =========================================================================
  hess(0, 0) = -H_gamma_gamma;
  hess(0, 1) = hess(1, 0) = -H_gamma_delta;
  hess(0, 2) = hess(2, 0) = -H_gamma_lambda;
  hess(1, 1) = -H_delta_delta;
  hess(1, 2) = hess(2, 1) = -H_delta_lambda;
  hess(2, 2) = -H_lambda_lambda;
  
  return hess;
}

