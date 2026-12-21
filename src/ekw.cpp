/**
 * @file ekw.cpp
 * @brief Exponentiated Kumaraswamy (EKw) Distribution Functions
 * 
 * @details
 * This file implements the full suite of distribution functions for the
 * three-parameter Exponentiated Kumaraswamy (EKw) distribution, which is a
 * sub-family of the Generalized Kumaraswamy (GKw) distribution obtained
 * by setting γ = 1 and δ = 0.
 * 
 * **Relationship to GKw:**
 * \deqn{EKw(\alpha, \beta, \lambda) = GKw(\alpha, \beta, 1, 0, \lambda)}
 * 
 * The EKw distribution has probability density function:
 * \deqn{
 *   f(x; \alpha, \beta, \lambda) = 
 *   \lambda \alpha \beta x^{\alpha-1} (1-x^\alpha)^{\beta-1}
 *   [1-(1-x^\alpha)^\beta]^{\lambda-1}
 * }
 * for \eqn{x \in (0,1)}.
 * 
 * **Derivation from GKw:**
 * Setting γ=1 and δ=0 in the GKw PDF:
 * - The Beta function term becomes: \eqn{B(1, 0+1) = B(1,1) = 1}
 * - The exponent on the outer bracket: \eqn{\gamma\lambda - 1 = 1\cdot\lambda - 1 = \lambda - 1}
 * - The final term: \eqn{\{1-[...]\}^\delta = \{1-[...]\}^0 = 1}
 * 
 * The cumulative distribution function is:
 * \deqn{
 *   F(x) = [1-(1-x^\alpha)^\beta]^\lambda
 * }
 * 
 * The quantile function (inverse CDF) is:
 * \deqn{
 *   Q(p) = \left\{1 - \left[1 - p^{1/\lambda}\right]^{1/\beta}\right\}^{1/\alpha}
 * }
 * 
 * **Parameter Constraints:**
 * - \eqn{\alpha > 0} (shape parameter)
 * - \eqn{\beta > 0} (shape parameter)
 * - \eqn{\lambda > 0} (exponentiation parameter)
 * 
 * **Special Cases:**
 * | Distribution | Condition | Relation |
 * |--------------|-----------|----------|
 * | Kumaraswamy (Kw) | \eqn{\lambda = 1} | Standard Kumaraswamy |
 * | Generalized Rayleigh | \eqn{\alpha = 2, \beta = 1} | EKw(2, 1, λ) |
 * 
 * **Random Variate Generation:**
 * Uses inverse transform method:
 * 1. Generate \eqn{U \sim Uniform(0,1)}
 * 2. Return \eqn{X = Q(U) = \{1 - [1 - U^{1/\lambda}]^{1/\beta}\}^{1/\alpha}}
 * 
 * **Numerical Stability:**
 * Special attention is given to λ ≈ 1, which can cause numerical cancellation.
 * All computations use log-space arithmetic and numerically stable helper
 * functions from utils.h.
 * 
 * **Implemented Functions:**
 * - dekw(): Probability density function (PDF)
 * - pekw(): Cumulative distribution function (CDF)
 * - qekw(): Quantile function (inverse CDF)
 * - rekw(): Random variate generation
 * - llekw(): Negative log-likelihood for MLE
 * - grekw(): Gradient of negative log-likelihood
 * - hsekw(): Hessian of negative log-likelihood
 * 
 * @author Lopes, J. E.
 * @date 2025-01-07
 * 
 * @see gkw.cpp for the parent distribution
 * @see kkw.cpp for the sister distribution with δ free
 * @see utils.h for numerical stability functions and parameter validators
 * 
 * @note All functions use R's vectorization conventions with parameter recycling.
 * @note Thread-safe: No global state is modified.
 */

// [[Rcpp::plugins(cpp11)]]
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include "utils.h"

// ----------------------------------------------------------------------------
// Shared log-space chain for the EKw likelihood family
// ----------------------------------------------------------------------------
//
// EKw is GKw at gamma = 1, delta = 0, so it needs only the first two links,
//
//     v = 1 - x^alpha        w = 1 - v^beta
//
// and the second one has the regime every other family already bridges: as
// x -> 0, log_v = log1p(-x^alpha) ~ -x^alpha is a subnormal and then exactly 0,
// log1mexp(beta*log_v) is -Inf, but w -> beta * x^alpha. EKw never received that
// bridge. dekw(1e-200, 4, 3, 0.2, log = TRUE) returned -Inf against the 92.10
// of dgkw(1e-200, 4, 3, 1, 0, 0.2, log = TRUE); llekw() plateaued at +Inf and
// grekw() returned NaN and Inf on data where the nested llkkw(delta = 0) is
// finite, so optim(method = "L-BFGS-B") stopped with "non-finite value
// supplied". This is bkw_log_chain() in bkw.cpp, which keeps
// EKw(a,b,l) == GKw(a,b,1,0,l) exact.
static inline void ekw_log_chain(double log_x, double alpha, double beta,
                                 double& log_x_alpha, double& log_v,
                                 double& log_v_beta, double& log_w) {
  log_x_alpha = alpha * log_x;
  log_v       = gkw_log1mexp(log_x_alpha);
  log_v_beta  = beta * log_v;
  log_w       = gkw_log1mexp_pow(log_x_alpha, log_v, log_v_beta, beta);
}

// log_v * exp(E) for a log_v that may be a subnormal or 0 while exp(E) has
// overflowed by the reciprocal amount -- 0 * Inf is NaN, and a subnormal * Inf
// is -Inf. This mirrors gkw_mul_small_log() in gkw.cpp exactly.
static inline double ekw_mul_small_log(double log_small, double log_magnitude,
                                       double E) {
  const double DBL_MIN_NORMAL = std::numeric_limits<double>::min();
  if (log_small < -DBL_MIN_NORMAL && E < 700.0) return log_small * std::exp(E);
  return -std::exp(gkw_log_neg_log1mexp(log_magnitude, log_small) + E);
}

// ============================================================================
// PROBABILITY DENSITY FUNCTION
// ============================================================================

/**
 * @brief Probability Density Function of the EKw Distribution
 * 
 * Computes the density (or log-density) for the Exponentiated Kumaraswamy
 * distribution at specified quantiles.
 * 
 * @param x Vector of quantiles (values in (0,1))
 * @param alpha Shape parameter vector (α > 0)
 * @param beta Shape parameter vector (β > 0)
 * @param lambda Exponentiation parameter vector (λ > 0)
 * @param log_prob If TRUE, returns log-density; otherwise returns density
 * 
 * @return NumericVector of density values (or log-density if log_prob=TRUE)
 * 
 * @details
 * The log-density is computed as:
 * \deqn{
 *   \log f(x) = \log(\lambda) + \log(\alpha) + \log(\beta)
 *   + (\alpha-1)\log(x) + (\beta-1)\log(1-x^\alpha)
 *   + (\lambda-1)\log(1-(1-x^\alpha)^\beta)
 * }
 * 
 * @note Exported as .dekw_cpp for internal package use
 */
// [[Rcpp::export(.dekw_cpp, rng = false)]]
Rcpp::NumericVector dekw(
    const arma::vec& x,
    const Rcpp::NumericVector& alpha,
    const Rcpp::NumericVector& beta,
    const Rcpp::NumericVector& lambda,
    bool log_prob = false
) {
  // Convert R vectors to Armadillo vectors
  arma::vec a_vec(alpha.begin(), alpha.size());
  arma::vec b_vec(beta.begin(), beta.size());
  arma::vec l_vec(lambda.begin(), lambda.size());
  
  // Determine output length for recycling
  // Zero-length input: follow R's recycling convention and return an empty
  // vector, as dbeta(numeric(0), 1, 1) does. This also guards the
  // `i % vec.n_elem` recycling below against integer division by zero.
  if (x.n_elem == 0 || a_vec.n_elem == 0 || b_vec.n_elem == 0 || l_vec.n_elem == 0) {
    return Rcpp::NumericVector(0);
  }

  size_t N = std::max({x.n_elem, a_vec.n_elem, b_vec.n_elem, l_vec.n_elem});
  
  // Initialize result with appropriate default
  arma::vec out(N);
  out.fill(log_prob ? R_NegInf : 0.0);
  bool bad_par = false;
  
  for (size_t i = 0; i < N; i++) {
    // Extract recycled parameters
    double a = a_vec[i % a_vec.n_elem];
    double b = b_vec[i % b_vec.n_elem];
    double l = l_vec[i % l_vec.n_elem];
    double xx = x[i % x.n_elem];
    
    // Validate parameters
    if (!check_ekw_pars(a, b, l)) {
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
      out(i) = gkw_boundary_pdf(xx == 0.0, a, b, 1.0, 0.0, l, log_prob);
      continue;
    }
    
    // Check support: x must be in (0, 1)
    if (xx <= 0.0 || xx >= 1.0 || !R_finite(xx)) {
      continue;
    }
    
    // ---- Log-space computation of density ----
    
    // Normalization constant: log(λαβ)
    double ll = safe_log(l);
    double la = safe_log(a);
    double lb = safe_log(b);
    double lx = safe_log(xx);
    
    // log(x^α), log(v) and log(w) from the shared chain, which bridges the
    // point where v underflows to 1. The `continue` guards that used to sit
    // between these steps dropped the observation and left the fill value, 0 or
    // -Inf in log, where the density is finite.
    double log_xalpha, log_v, log_v_beta, log_w;
    ekw_log_chain(lx, a, b, log_xalpha, log_v, log_v_beta, log_w);

    // Assemble log-density:
    // log(f) = log(λαβ) + (α-1)*log(x) + (β-1)*log(v) + (λ-1)*log(w)
    //
    // A coefficient that is exactly zero contributes nothing even where its
    // log is -Inf at the boundary of the support; writing 0 * -Inf gives NaN.
    double log_pdf;
    const double u = -log_xalpha;
    if (u > 1.0 && l != 1.0) {
      // log(b) - u - log(w) is O(1) but a sum of terms of size u: regrouped as
      // -log(x) + lambda*log(w) + gkw_ratio_term(). With lambda = 1 there is no
      // log(w) term, log f is of size u itself and the direct form is exact.
      log_pdf = ll + la - lx;
      if (b != 1.0) log_pdf += (b - 1.0) * log_v;
      log_pdf += gkw_ratio_term(u, lb, log_v, log_w);
      log_pdf += l * log_w;
    } else {
      log_pdf = ll + la + lb;
      if (a != 1.0) log_pdf += (a - 1.0) * lx;
      if (b != 1.0) log_pdf += (b - 1.0) * log_v;
      if (l != 1.0) log_pdf += (l - 1.0) * log_w;
    }
    
    // Validate result
    if (!R_finite(log_pdf)) {
      continue;
    }
    
    // Return appropriate scale
    out(i) = log_prob ? log_pdf : safe_exp(log_pdf);
  }
  
  if (bad_par) {
    gkw_warning("dekw: invalid parameters");
  }
  
  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// CUMULATIVE DISTRIBUTION FUNCTION
// ============================================================================

/**
 * @brief Cumulative Distribution Function of the EKw Distribution
 * 
 * Computes the cumulative probability for the Exponentiated Kumaraswamy
 * distribution at specified quantiles.
 * 
 * @param q Vector of quantiles
 * @param alpha Shape parameter vector (α > 0)
 * @param beta Shape parameter vector (β > 0)
 * @param lambda Exponentiation parameter vector (λ > 0)
 * @param lower_tail If TRUE, returns P(X ≤ q); otherwise P(X > q)
 * @param log_p If TRUE, returns log-probability
 * 
 * @return NumericVector of cumulative probabilities
 * 
 * @details
 * The CDF is computed as:
 * \deqn{F(x) = [1-(1-x^\alpha)^\beta]^\lambda}
 * 
 * @note Exported as .pekw_cpp for internal package use
 */
// [[Rcpp::export(.pekw_cpp, rng = false)]]
Rcpp::NumericVector pekw(
    const arma::vec& q,
    const Rcpp::NumericVector& alpha,
    const Rcpp::NumericVector& beta,
    const Rcpp::NumericVector& lambda,
    bool lower_tail = true,
    bool log_p = false
) {
  // Convert R vectors to Armadillo vectors
  arma::vec a_vec(alpha.begin(), alpha.size());
  arma::vec b_vec(beta.begin(), beta.size());
  arma::vec l_vec(lambda.begin(), lambda.size());
  
  // Determine output length for recycling
  // Zero-length input: follow R's recycling convention and return an empty
  // vector, as dbeta(numeric(0), 1, 1) does. This also guards the
  // `i % vec.n_elem` recycling below against integer division by zero.
  if (q.n_elem == 0 || a_vec.n_elem == 0 || b_vec.n_elem == 0 || l_vec.n_elem == 0) {
    return Rcpp::NumericVector(0);
  }

  size_t N = std::max({q.n_elem, a_vec.n_elem, b_vec.n_elem, l_vec.n_elem});
  
  arma::vec out(N);
  bool bad_par = false;
  
  for (size_t i = 0; i < N; i++) {
    // Extract recycled parameters
    double a = a_vec[i % a_vec.n_elem];
    double b = b_vec[i % b_vec.n_elem];
    double l = l_vec[i % l_vec.n_elem];
    double xx = q[i % q.n_elem];
    
    // Validate parameters
    if (!check_ekw_pars(a, b, l)) {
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
    
    // ---- Cumulative probability, computed entirely in log space ----
    // Every step below is a log(1 - exp(u)), never a 1 - u in linear space.
    // The former chain formed 1 - x^alpha and 1 - (1 - x^alpha)^beta directly:
    // once x^alpha fell below 1.1e-16 the first rounded to exactly 1, the
    // second to exactly 0, and the CDF collapsed to 0 or 1. That is not a
    // last-digit loss -- pekw(5.6e-09, 2, 5, 0.02) returned 0 where the true
    // value is 0.483.
    double log_x_alpha = a * std::log(xx);

    // F = [1 - (1 - x^alpha)^beta]^lambda
    //
    // Both links through gkw_log1mexp_pow(): the bare form returned log(t) =
    // -Inf once a*log(q) < -745, and pekw(1e-09, 40, 2, 0.02) was exactly 0 for
    // a true 6.4e-08. The second link bridges the same band at x -> 1.
    double log_v    = gkw_log1mexp(log_x_alpha);
    double log_v_b  = b * log_v;
    double log_t    = gkw_log1mexp_pow(log_x_alpha, log_v, log_v_b, b);
    double log_cdf  = l * log_t;
    double log_surv = gkw_log1mexp_pow(log_v_b, log_t, log_cdf, l);

    // Emit the requested tail on the requested scale without ever forming
    // 1 - p or log(p) from a value that has already lost its digits.
    double lg = lower_tail ? log_cdf : log_surv;
    out(i) = log_p ? lg : std::exp(lg);
  }
  
  if (bad_par) {
    gkw_warning("pekw: NAs produced");
  }
  
  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// QUANTILE FUNCTION
// ============================================================================

/**
 * @brief Quantile Function (Inverse CDF) of the EKw Distribution
 * 
 * Computes quantiles for the Exponentiated Kumaraswamy distribution
 * given probability values.
 * 
 * @param p Vector of probabilities (values in [0,1])
 * @param alpha Shape parameter vector (α > 0)
 * @param beta Shape parameter vector (β > 0)
 * @param lambda Exponentiation parameter vector (λ > 0)
 * @param lower_tail If TRUE, probabilities are P(X ≤ x); otherwise P(X > x)
 * @param log_p If TRUE, probabilities are given as log(p)
 * 
 * @return NumericVector of quantiles
 * 
 * @details
 * The quantile function inverts the CDF:
 * \deqn{Q(p) = \left\{1 - \left[1 - p^{1/\lambda}\right]^{1/\beta}\right\}^{1/\alpha}}
 * 
 * @note Exported as .qekw_cpp for internal package use
 */
// [[Rcpp::export(.qekw_cpp, rng = false)]]
Rcpp::NumericVector qekw(
    const arma::vec& p,
    const Rcpp::NumericVector& alpha,
    const Rcpp::NumericVector& beta,
    const Rcpp::NumericVector& lambda,
    bool lower_tail = true,
    bool log_p = false
) {
  // Convert R vectors to Armadillo vectors
  arma::vec a_vec(alpha.begin(), alpha.size());
  arma::vec b_vec(beta.begin(), beta.size());
  arma::vec l_vec(lambda.begin(), lambda.size());
  
  // Determine output length for recycling
  // Zero-length input: follow R's recycling convention and return an empty
  // vector, as dbeta(numeric(0), 1, 1) does. This also guards the
  // `i % vec.n_elem` recycling below against integer division by zero.
  if (p.n_elem == 0 || a_vec.n_elem == 0 || b_vec.n_elem == 0 || l_vec.n_elem == 0) {
    return Rcpp::NumericVector(0);
  }

  size_t N = std::max({p.n_elem, a_vec.n_elem, b_vec.n_elem, l_vec.n_elem});
  
  arma::vec out(N);
  bool bad_par = false;
  
  for (size_t i = 0; i < N; i++) {
    // Extract recycled parameters
    double a = a_vec[i % a_vec.n_elem];
    double b = b_vec[i % b_vec.n_elem];
    double l = l_vec[i % l_vec.n_elem];
    double pp = p[i % p.n_elem];
    
    // Validate parameters
    if (!check_ekw_pars(a, b, l)) {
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

    // log(u) and log(1-u) for the lower-tail probability u, whichever scale and
    // tail the caller used, so neither has to be recovered by subtraction.
    double log_u, log_1mu;
    if (log_p) {
      if (lower_tail) { log_u = pp;               log_1mu = gkw_log1mexp(pp); }
      else            { log_u = gkw_log1mexp(pp); log_1mu = pp; }
    } else {
      if (lower_tail) { log_u = std::log(pp);     log_1mu = std::log1p(-pp); }
      else            { log_u = std::log1p(-pp);  log_1mu = std::log(pp); }
    }
    if (log_u   == R_NegInf) { out(i) = 0.0; continue; }
    if (log_1mu == R_NegInf) { out(i) = 1.0; continue; }

    // Q(u) = [1 - (1 - u^(1/lambda))^(1/beta)]^(1/alpha)
    //
    // gkw_log_inv_link() rather than two bare log1mexp() calls, which flushed
    // the lower tail to 0 once log(u)/lambda < -745: qekw(1e-08, 40, 2, 0.02)
    // returned exactly 0 against a true 9.83e-11. log(1 - w) is bridged from
    // log(1 - u), so the deep upper tail is not flushed to 1 either.
    double log_w   = log_u / l;
    double log_1mw = gkw_log1mexp_pow(log_1mu, log_u, log_w, 1.0 / l);
    out(i) = std::exp(gkw_log_inv_link_s(log_w, log_1mw, b) / a);
  }
  
  if (bad_par) {
    gkw_warning("qekw: NAs produced");
  }
  
  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// RANDOM NUMBER GENERATION
// ============================================================================

/**
 * @brief Random Variate Generation for the EKw Distribution
 * 
 * Generates random samples from the Exponentiated Kumaraswamy distribution
 * using the inverse transform method.
 * 
 * @param n Number of random variates to generate
 * @param alpha Shape parameter vector (α > 0)
 * @param beta Shape parameter vector (β > 0)
 * @param lambda Exponentiation parameter vector (λ > 0)
 * 
 * @return NumericVector of n random variates from EKw distribution
 * 
 * @details
 * Algorithm:
 * 1. Generate U ~ Uniform(0,1)
 * 2. Return X = Q(U) = {1 - [1 - U^(1/λ)]^(1/β)}^(1/α)
 * 
 * @note Exported as .rekw_cpp for internal package use
 */
// [[Rcpp::export(.rekw_cpp)]]
Rcpp::NumericVector rekw(
    int n,
    const Rcpp::NumericVector& alpha,
    const Rcpp::NumericVector& beta,
    const Rcpp::NumericVector& lambda
) {
  // n = 0 returns numeric(0), matching stats::rbeta(0, 2, 3). Only a
  // negative n is an error.
  if (n < 0) {
    Rcpp::stop("rekw: n must be non-negative");
  }
  if (n == 0) {
    return Rcpp::NumericVector(0);
  }
  
  // Convert R vectors to Armadillo vectors
  arma::vec a_vec(alpha.begin(), alpha.size());
  arma::vec b_vec(beta.begin(), beta.size());
  arma::vec l_vec(lambda.begin(), lambda.size());
  
  // A zero-length parameter cannot be recycled. Match R's convention
  // (rbeta(3, numeric(0), 1) is NA NA NA with a warning) instead of
  // reaching the `i % vec.n_elem` recycling with a zero divisor.
  if (a_vec.n_elem == 0 || b_vec.n_elem == 0 || l_vec.n_elem == 0) {
    gkw_warning("rekw: NAs produced");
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
    double a = a_vec[i % a_vec.n_elem];
    double b = b_vec[i % b_vec.n_elem];
    double l = l_vec[i % l_vec.n_elem];
    
    // Validate parameters
    if (!check_ekw_pars(a, b, l)) {
      out(i) = NA_REAL;
      bad_par = true;
      continue;
    }
    
    // Generate U ~ Uniform(0,1)
    double U = R::runif(0.0, 1.0);

    // x = [1 - (1 - U^(1/lambda))^(1/beta)]^(1/alpha), inverted in log space.
    // The draw itself is untouched, so the RNG stream is identical to
    // before; only the inversion that follows it changes.
    // gkw_log_inv_link() as in qekw(); with lambda = 0.01 the bare form drew
    // 55 exact zeros per 1e5.
    double log_u   = std::log(U);
    double log_1mu = std::log1p(-U);
    double log_w   = log_u / l;
    double log_1mw = gkw_log1mexp_pow(log_1mu, log_u, log_w, 1.0 / l);
    out(i) = std::exp(gkw_log_inv_link_s(log_w, log_1mw, b) / a);
  }

  if (bad_par) {
    gkw_warning("rekw: NAs produced");
  }

  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// NEGATIVE LOG-LIKELIHOOD FUNCTION
// ============================================================================

/**
 * @brief Negative Log-Likelihood for EKw Distribution
 * 
 * Computes the negative log-likelihood function for parameter estimation
 * via maximum likelihood.
 * 
 * @param par Parameter vector of length 3: (α, β, λ)
 * @param data Vector of observations (must be in (0,1))
 * 
 * @return Negative log-likelihood value (scalar)
 * 
 * @details
 * The log-likelihood for n observations is:
 * \deqn{
 *   \ell(\theta) = n[\ln\lambda + \ln\alpha + \ln\beta]
 *   + (\alpha-1)\sum\ln x_i + (\beta-1)\sum\ln v_i
 *   + (\lambda-1)\sum\ln w_i
 * }
 * where:
 * - \eqn{v_i = 1 - x_i^\alpha}
 * - \eqn{w_i = 1 - v_i^\beta}
 * 
 * Returns +Inf for invalid parameters or data outside (0,1).
 * 
 * **Special handling for λ ≈ 1:**
 * When λ is very close to 1, the term (λ-1)*log(w) can suffer from
 * catastrophic cancellation. Special care is taken in this regime.
 * 
 * @note Exported as .llekw_cpp for internal package use
 */
// [[Rcpp::export(.llekw_cpp, rng = false)]]
double llekw(const Rcpp::NumericVector& par, const Rcpp::NumericVector& data) {
  // Validate parameter vector length
  if (par.size() < 3) return R_PosInf;
  
  // Extract parameters
  double alpha = par[0];
  double beta = par[1];
  double lambda = par[2];
  
  // Validate parameters using consistent checker
  if (!check_ekw_pars(alpha, beta, lambda)) return R_PosInf;
  
  // Convert and validate data
  arma::vec x = Rcpp::as<arma::vec>(data);
  if (x.n_elem < 1 || x.has_nan() || arma::any(x <= 0.0) || arma::any(x >= 1.0)) return R_PosInf;
  
  const size_t n = x.n_elem;

  // Constant term: n * [log(λ) + log(α) + log(β)]
  double log_alpha = safe_log(alpha);
  double log_beta = safe_log(beta);
  double log_lambda = safe_log(lambda);
  double const_term = static_cast<double>(n) * (log_lambda + log_alpha + log_beta);

  // Initialize accumulators
  double sum_term1 = 0.0;  // (α-1) * Σlog(x)
  double sum_term2 = 0.0;  // (β-1) * Σlog(v)
  double sum_term3 = 0.0;  // (λ-1) * Σlog(w)
  double sum_large = 0.0;  // regrouped terms where -alpha*log(x) > 1

  for (size_t i = 0; i < n; i++) {
    double log_xi = std::log(x(i));

    // Large -alpha*log(x): same regrouping as dekw(), log(beta) moves into
    // gkw_ratio_term(); lambda = 1 has no log(w) term to cancel.
    const double log_x_alpha_i = alpha * log_xi;
    if (-log_x_alpha_i > 1.0 && lambda != 1.0) {
      double log_x_alpha, log_v, log_v_beta, log_w;
      ekw_log_chain(log_xi, alpha, beta, log_x_alpha, log_v, log_v_beta, log_w);
      if (beta != 1.0) sum_term2 += (beta - 1.0) * log_v;
      sum_large += (gkw_ratio_term(-log_x_alpha, log_beta, log_v, log_w) -
                    log_beta) - log_xi +
        lambda * log_w;
      continue;
    }

    // Term 1: (α-1) * log(x)
    if (alpha != 1.0) sum_term1 += (alpha - 1.0) * log_xi;

    // log(v) and log(w) from the shared chain; guard zero coefficients to avoid 0 * -Inf = NaN.
    if (beta != 1.0 || lambda != 1.0) {
      double log_x_alpha, log_v, log_v_beta, log_w;
      ekw_log_chain(log_xi, alpha, beta, log_x_alpha, log_v, log_v_beta, log_w);
      if (beta != 1.0)   sum_term2 += (beta - 1.0) * log_v;
      if (lambda != 1.0) sum_term3 += (lambda - 1.0) * log_w;
    }
  }

  // Combine all terms
  double loglike = const_term + sum_term1 + sum_term2 + sum_term3 + sum_large;

  if (!std::isfinite(loglike)) return R_PosInf;

  return -loglike;
}


// ============================================================================
// GRADIENT OF NEGATIVE LOG-LIKELIHOOD
// ============================================================================

/**
 * @brief Gradient of Negative Log-Likelihood for EKw Distribution
 * 
 * Computes the gradient vector of the negative log-likelihood for
 * optimization-based parameter estimation.
 * 
 * @param par Parameter vector of length 3: (α, β, λ)
 * @param data Vector of observations (must be in (0,1))
 * 
 * @return NumericVector of length 3 containing partial derivatives
 *         with respect to (α, β, λ)
 * 
 * @details
 * The gradient components are:
 * - ∂ℓ/∂α = n/α + Σlog(x) - Σ[x^α log(x) * ((β-1)/v - (λ-1)βv^(β-1)/w)]
 * - ∂ℓ/∂β = n/β + Σlog(v) - (λ-1)Σ[v^β log(v)/w]
 * - ∂ℓ/∂λ = n/λ + Σlog(w)
 * 
 * @note Exported as .grekw_cpp for internal package use
 */
// [[Rcpp::export(.grekw_cpp, rng = false)]]
Rcpp::NumericVector grekw(const Rcpp::NumericVector& par, const Rcpp::NumericVector& data) {
  // Validate parameter vector length
  if (par.size() < 3) {
    gkw_warning("Parameter vector must have at least 3 elements for EKw");
    return Rcpp::NumericVector(3, R_NaN);
  }
  
  // Extract parameters
  double alpha = par[0];
  double beta = par[1];
  double lambda = par[2];
  
  // Validate parameters using consistent checker
  if (!check_ekw_pars(alpha, beta, lambda)) {
    gkw_warning("Invalid parameters in grekw");
    return Rcpp::NumericVector(3, R_NaN);
  }
  
  // Convert and validate data
  arma::vec x = Rcpp::as<arma::vec>(data);
  if (x.n_elem < 1 || x.has_nan() || arma::any(x <= 0) || arma::any(x >= 1)) {
    gkw_warning("Data must be strictly in (0,1) and non-empty for grekw");
    return Rcpp::NumericVector(3, R_NaN);
  }
  
  const size_t n = x.n_elem;
  const double nd = static_cast<double>(n);
  Rcpp::NumericVector grad(3, 0.0);

  // Initialize gradient accumulators
  double d_alpha = nd / alpha;
  double d_beta = nd / beta;
  double d_lambda = nd / lambda;

  // Sums of the log-scale scores where -alpha*log(x) > 1, and their count
  double G[3] = {0.0, 0.0, 0.0};
  int n_large = 0;
  const double log_alpha = std::log(alpha), log_beta = std::log(beta);
  const double log_lambda = std::log(lambda);
  for (size_t i = 0; i < n; i++) {
    double log_xi = std::log(x(i));

    double log_x_alpha, log_v, log_v_beta, log_w;
    ekw_log_chain(log_xi, alpha, beta, log_x_alpha, log_v, log_v_beta, log_w);

    const double u = -log_x_alpha;
    if (u > 1.0) {
      // Log-scale score through the recursion, converted after the loop
      const GkwLargeU ls(u, log_alpha, log_xi, beta, log_beta, lambda,
                         log_lambda, log_v, log_v_beta, log_w, 1.0, 0.0,
                         false);
      G[0] += ls.g_a;
      G[1] += ls.g_b;
      G[2] += ls.g_l;
      ++n_large;
      continue;
    }
    d_alpha += log_xi;
    d_beta += log_v;
    d_lambda += log_w;

    // ∂ℓ/∂α += (β-1) * P + (λ-1) * Q, guarded on zero coefficients
    if (beta != 1.0) {
      double P = -log_xi * std::exp(log_x_alpha - log_v);
      d_alpha += (beta - 1.0) * P;
    }
    if (lambda != 1.0) {
      double Q = beta * log_xi * std::exp(log_x_alpha + (beta - 1.0) * log_v - log_w);
      double R = -ekw_mul_small_log(log_v, log_x_alpha, log_v_beta - log_w);
      d_alpha += (lambda - 1.0) * Q;
      d_beta  += (lambda - 1.0) * R;
    }
  }

  // Those observations contribute g/theta in place of their 1/theta in
  // n/theta; when all of them do, n/theta cancels exactly
  if (n_large > 0) {
    d_alpha  = (d_alpha  - n_large / alpha)  + G[0] / alpha;
    d_beta   = (d_beta   - n_large / beta)   + G[1] / beta;
    d_lambda = (d_lambda - n_large / lambda) + G[2] / lambda;
  }

  // A component that is still not finite here is a genuine boundary, and the
  // whole vector goes with it, as in the other six families. grekw() used to
  // return c(Inf, -Inf, 1022.6) next to a finite llekw() and say nothing.
  if (!std::isfinite(d_alpha) || !std::isfinite(d_beta) ||
      !std::isfinite(d_lambda)) {
    gkw_warning("Gradient calculation produced non-finite values in grekw");
    return Rcpp::NumericVector(3, R_NaN);
  }

  // Return NEGATIVE gradient (for minimization)
  grad[0] = -d_alpha;
  grad[1] = -d_beta;
  grad[2] = -d_lambda;

  return grad;
}


// ============================================================================
// HESSIAN OF NEGATIVE LOG-LIKELIHOOD
// ============================================================================

/**
 * @brief Hessian Matrix of Negative Log-Likelihood for EKw Distribution
 * 
 * Computes the Hessian matrix (matrix of second partial derivatives) of
 * the negative log-likelihood for standard error estimation and
 * optimization algorithms.
 * 
 * @param par Parameter vector of length 3: (α, β, λ)
 * @param data Vector of observations (must be in (0,1))
 * 
 * @return NumericMatrix of dimension 3×3 containing the Hessian
 * 
 * @details
 * Computes analytical second derivatives. The Hessian is symmetric.
 * Parameter ordering: (α, β, λ) → indices (0, 1, 2).
 * 
 * Returns NaN matrix for invalid inputs.
 * 
 * @note Exported as .hsekw_cpp for internal package use
 */
// [[Rcpp::export(.hsekw_cpp, rng = false)]]
Rcpp::NumericMatrix hsekw(const Rcpp::NumericVector& par, const Rcpp::NumericVector& data) {
  // Initialize NaN matrix for error cases
  Rcpp::NumericMatrix nanH(3, 3);
  nanH.fill(R_NaN);
  
  // Validate parameter vector length
  if (par.size() < 3) {
    gkw_warning("Parameter vector must have at least 3 elements for EKw");
    return nanH;
  }
  
  // Extract parameters
  double alpha = par[0];
  double beta = par[1];
  double lambda = par[2];
  
  // Validate parameters using consistent checker
  if (!check_ekw_pars(alpha, beta, lambda)) {
    gkw_warning("Invalid parameters in hsekw");
    return nanH;
  }
  
  // Convert and validate data
  arma::vec x = Rcpp::as<arma::vec>(data);
  if (x.n_elem < 1 || x.has_nan() || arma::any(x <= 0) || arma::any(x >= 1)) {
    gkw_warning("Data must be strictly in (0,1) and non-empty for hsekw");
    return nanH;
  }
  
  const size_t n = x.n_elem;
  const double nd = static_cast<double>(n);
  
  // Initialize Hessian matrix
  arma::mat H(3, 3, arma::fill::zeros);

  // Constant diagonal terms
  H(0, 0) = -nd / (alpha * alpha);   // -n/alpha^2
  H(1, 1) = -nd / (beta * beta);     // -n/beta^2
  H(2, 2) = -nd / (lambda * lambda); // -n/lambda^2

  // Sums of the log-scale terms where -alpha*log(x) > 1, and their count
  double S[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  int n_large = 0;
  const double log_alpha = std::log(alpha), log_beta = std::log(beta);
  const double log_lambda = std::log(lambda);
  for (size_t i = 0; i < n; i++) {
    double log_xi = std::log(x(i));

    double log_x_alpha, log_v, log_v_beta, log_w;
    ekw_log_chain(log_xi, alpha, beta, log_x_alpha, log_v, log_v_beta, log_w);

    const double u = -log_x_alpha;
    if (u > 1.0) {
      // Log-scale second derivatives, converted after the loop
      const GkwLargeU ls(u, log_alpha, log_xi, beta, log_beta, lambda,
                         log_lambda, log_v, log_v_beta, log_w, 1.0, 0.0,
                         true);
      S[0] += ls.n_aa;
      S[1] += ls.h_ab;
      S[2] += ls.h_al;
      S[3] += ls.n_bb;
      S[4] += ls.h_bl;
      S[5] += ls.n_ll;
      ++n_large;
      continue;
    }

    double P  = -log_xi * std::exp(log_x_alpha - log_v);
    double PS =  log_xi * std::exp(log_x_alpha + (beta - 1.0) * log_v - log_w);
    double Q  =  beta * PS;
    double R  = -ekw_mul_small_log(log_v, log_x_alpha, log_v_beta - log_w);

    // d2l/dalpha^2, d2l/dalpha dbeta, d2l/dbeta^2 with cancellation-free forms:
    //   dQ/dalpha = beta * (log x)^2 * exp(log_x_alpha + (beta - 2)*log_v - log_w) * Phi(x^alpha, beta)
    //   dQ/dbeta  = PS * (1 + beta*log_v / (1 - v^beta))
    if (beta != 1.0) {
      double dP_dalpha = P * (log_xi - P);
      H(0, 0) += (beta - 1.0) * dP_dalpha;
    }
    if (lambda != 1.0) {
      double phi1 = gkw_phi_1m_cu_over_1m1muc(log_x_alpha, beta, log_w);
      double dQ_dalpha = (phi1 == 0.0) ? 0.0
          : (beta * std::exp(log_x_alpha + 2.0 * std::log(-log_xi) +
                             (beta - 2.0) * log_v - log_w) * phi1);
      double dQ_dbeta = PS * gkw_one_plus_t_over_1mexp(log_v_beta);
      double dR_dbeta = R * (log_v - R);
      H(0, 0) += (lambda - 1.0) * dQ_dalpha;
      H(0, 1) += (lambda - 1.0) * dQ_dbeta;
      H(1, 1) += (lambda - 1.0) * dR_dbeta;
    }

    // Mixed derivatives that carry no vanishing factor
    H(0, 1) += P;
    H(0, 2) += Q;
    H(1, 2) += R;
  }

  // Natural scale: (h_ij - [i == j] g_i) / (theta_i theta_j). The -1/theta^2
  // already in each diagonal is part of -g_i and is taken back out.
  if (n_large > 0) {
    const double aa = alpha * alpha, bb = beta * beta, l2 = lambda * lambda;
    H(0, 0) = (H(0, 0) + n_large / aa) + S[0] / aa;
    H(0, 1) += S[1] / (alpha * beta);
    H(0, 2) += S[2] / (alpha * lambda);
    H(1, 1) = (H(1, 1) + n_large / bb) + S[3] / bb;
    H(1, 2) += S[4] / (beta * lambda);
    H(2, 2) = (H(2, 2) + n_large / l2) + S[5] / l2;
  }

  // Symmetrize once after accumulation
  H = arma::symmatu(H);

  // An entry that is still not finite here is a genuine boundary, and the whole
  // matrix goes with it, as in the other six families; hsekw() used to return
  // its NaN entries without a word.
  if (!H.is_finite()) {
    gkw_warning("Hessian calculation produced non-finite values in hsekw");
    return nanH;
  }

  // Return NEGATIVE Hessian (for minimization)
  return Rcpp::wrap(-H);
}

