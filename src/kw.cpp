/**
 * @file kw.cpp
 * @brief Kumaraswamy (Kw) Distribution Functions
 * 
 * @details
 * This file implements the full suite of distribution functions for the
 * two-parameter Kumaraswamy (Kw) distribution, which is the base case
 * of the entire GKw family (setting γ=1, δ=0, λ=1).
 * 
 * **Relationship to GKw:**
 * \deqn{Kw(\alpha, \beta) = GKw(\alpha, \beta, 1, 0, 1)}
 * 
 * The Kumaraswamy distribution has probability density function:
 * \deqn{
 *   f(x; \alpha, \beta) = \alpha \beta x^{\alpha-1} (1-x^\alpha)^{\beta-1}
 * }
 * for \eqn{x \in (0,1)}.
 * 
 * **Historical Context:**
 * Introduced by Kumaraswamy (1980) as a tractable alternative to the Beta
 * distribution for modeling double-bounded random processes. Unlike the Beta
 * distribution, both the PDF and CDF have closed-form expressions.
 * 
 * **Derivation from GKw:**
 * Setting γ=1, δ=0, λ=1 in the GKw PDF:
 * - The Beta function becomes: \eqn{B(1,0+1) = B(1,1) = 1}
 * - The exponent simplifies: \eqn{\gamma\lambda - 1 = 1 \cdot 1 - 1 = 0}
 * - The final term vanishes: \eqn{\{...\}^\delta = \{...\}^0 = 1}
 * 
 * The cumulative distribution function is:
 * \deqn{
 *   F(x) = 1 - (1-x^\alpha)^\beta
 * }
 * 
 * The quantile function (inverse CDF) is:
 * \deqn{
 *   Q(p) = \left\{1 - (1-p)^{1/\beta}\right\}^{1/\alpha}
 * }
 * 
 * **Parameter Constraints:**
 * - \eqn{\alpha > 0} (shape parameter)
 * - \eqn{\beta > 0} (shape parameter)
 * 
 * **Special Cases:**
 * | Distribution | Condition | Relation |
 * |--------------|-----------|----------|
 * | Uniform(0,1) | \eqn{\alpha = \beta = 1} | Kw(1, 1) |
 * | Power function | \eqn{\beta = 1} | Kw(α, 1) |
 * 
 * **Random Variate Generation:**
 * Uses inverse transform method:
 * 1. Generate \eqn{U \sim Uniform(0,1)}
 * 2. Return \eqn{X = Q(U) = \{1 - (1-U)^{1/\beta}\}^{1/\alpha}}
 * 
 * **Advantages over Beta:**
 * - Closed-form CDF: \eqn{F(x) = 1-(1-x^\alpha)^\beta}
 * - Simpler moments formulas
 * - Efficient random number generation
 * - No special functions required (no Beta function in CDF/quantile)
 * 
 * **Numerical Stability:**
 * All computations use log-space arithmetic and numerically stable helper
 * functions from utils.h to prevent overflow/underflow.
 * 
 * **Implemented Functions:**
 * - dkw(): Probability density function (PDF)
 * - pkw(): Cumulative distribution function (CDF)
 * - qkw(): Quantile function (inverse CDF)
 * - rkw(): Random variate generation
 * - llkw(): Negative log-likelihood for MLE
 * - grkw(): Gradient of negative log-likelihood
 * - hskw(): Hessian of negative log-likelihood
 * 
 * @author Lopes, J. E.
 * @date 2025-01-07
 * 
 * @references
 * Kumaraswamy, P. (1980). A generalized probability density function for
 * double-bounded random processes. Journal of Hydrology, 46(1-2), 79-88.
 * 
 * Jones, M. C. (2009). Kumaraswamy's distribution: A beta-type distribution
 * with some tractability advantages. Statistical Methodology, 6(1), 70-81.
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
 * @brief Probability Density Function of the Kumaraswamy Distribution
 * 
 * Computes the density (or log-density) for the Kumaraswamy distribution
 * at specified quantiles.
 * 
 * @param x Vector of quantiles (values in (0,1))
 * @param alpha Shape parameter vector (α > 0)
 * @param beta Shape parameter vector (β > 0)
 * @param log_prob If TRUE, returns log-density; otherwise returns density
 * 
 * @return NumericVector of density values (or log-density if log_prob=TRUE)
 * 
 * @details
 * The log-density is computed as:
 * \deqn{
 *   \log f(x) = \log(\alpha) + \log(\beta)
 *   + (\alpha-1)\log(x) + (\beta-1)\log(1-x^\alpha)
 * }
 * 
 * @note Exported as .dkw_cpp for internal package use
 */
// [[Rcpp::export(.dkw_cpp, rng = false)]]
Rcpp::NumericVector dkw(
    const arma::vec& x,
    const Rcpp::NumericVector& alpha,
    const Rcpp::NumericVector& beta,
    bool log_prob = false
) {
  // Convert R vectors to Armadillo vectors
  arma::vec a_vec(alpha.begin(), alpha.size());
  arma::vec b_vec(beta.begin(), beta.size());
  
  // Determine output length for recycling
  // Zero-length input: follow R's recycling convention and return an empty
  // vector, as dbeta(numeric(0), 1, 1) does. This also guards the
  // `i % vec.n_elem` recycling below against integer division by zero.
  if (x.n_elem == 0 || a_vec.n_elem == 0 || b_vec.n_elem == 0) {
    return Rcpp::NumericVector(0);
  }

  size_t N = std::max({x.n_elem, a_vec.n_elem, b_vec.n_elem});
  
  // Initialize result with appropriate default
  arma::vec out(N);
  out.fill(log_prob ? R_NegInf : 0.0);
  bool bad_par = false;
  
  for (size_t i = 0; i < N; i++) {
    // Extract recycled parameters
    double a = a_vec[i % a_vec.n_elem];
    double b = b_vec[i % b_vec.n_elem];
    double xx = x[i % x.n_elem];
    
    // Validate parameters
    if (!check_kw_pars(a, b)) {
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
      out(i) = gkw_boundary_pdf(xx == 0.0, a, b, 1.0, 0.0, 1.0, log_prob);
      continue;
    }
    
    // Check support: x must be in (0, 1)
    if (xx <= 0.0 || xx >= 1.0 || !R_finite(xx)) {
      continue;
    }
    
    // ---- Log-space computation of density ----
    
    // Normalization constant: log(αβ)
    double la = safe_log(a);
    double lb = safe_log(b);
    
    // Compute log(x) and assemble log-density:
    // log(f) = log(α) + log(β) + (α-1)*log(x) + (β-1)*log(1-x^α)
    // Guarded on b != 1 so an underflowed a*log(x) does not form 0 * -Inf = NaN.
    double lx = safe_log(xx);
    double log_pdf = la + lb + (a - 1.0) * lx;
    if (b != 1.0) {
      double log_v = gkw_log1mexp(a * lx);
      if (!R_finite(log_v)) {
        continue;
      }
      log_pdf += (b - 1.0) * log_v;
    }
    
    // Validate result
    if (!R_finite(log_pdf)) {
      continue;
    }
    
    // Return appropriate scale
    out(i) = log_prob ? log_pdf : safe_exp(log_pdf);
  }
  
  if (bad_par) {
    gkw_warning("dkw: invalid parameters");
  }
  
  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// CUMULATIVE DISTRIBUTION FUNCTION
// ============================================================================

/**
 * @brief Cumulative Distribution Function of the Kumaraswamy Distribution
 * 
 * Computes the cumulative probability for the Kumaraswamy distribution
 * at specified quantiles.
 * 
 * @param q Vector of quantiles
 * @param alpha Shape parameter vector (α > 0)
 * @param beta Shape parameter vector (β > 0)
 * @param lower_tail If TRUE, returns P(X ≤ q); otherwise P(X > q)
 * @param log_p If TRUE, returns log-probability
 * 
 * @return NumericVector of cumulative probabilities
 * 
 * @details
 * The CDF has a closed form (unlike the Beta distribution):
 * \deqn{F(x) = 1 - (1-x^\alpha)^\beta}
 * 
 * @note Exported as .pkw_cpp for internal package use
 */
// [[Rcpp::export(.pkw_cpp, rng = false)]]
Rcpp::NumericVector pkw(
    const arma::vec& q,
    const Rcpp::NumericVector& alpha,
    const Rcpp::NumericVector& beta,
    bool lower_tail = true,
    bool log_p = false
) {
  // Convert R vectors to Armadillo vectors
  arma::vec a_vec(alpha.begin(), alpha.size());
  arma::vec b_vec(beta.begin(), beta.size());
  
  // Determine output length for recycling
  // Zero-length input: follow R's recycling convention and return an empty
  // vector, as dbeta(numeric(0), 1, 1) does. This also guards the
  // `i % vec.n_elem` recycling below against integer division by zero.
  if (q.n_elem == 0 || a_vec.n_elem == 0 || b_vec.n_elem == 0) {
    return Rcpp::NumericVector(0);
  }

  size_t N = std::max({q.n_elem, a_vec.n_elem, b_vec.n_elem});
  
  arma::vec out(N);
  bool bad_par = false;
  
  for (size_t i = 0; i < N; i++) {
    // Extract recycled parameters
    double a = a_vec[i % a_vec.n_elem];
    double b = b_vec[i % b_vec.n_elem];
    double xx = q[i % q.n_elem];
    
    // Validate parameters
    if (!check_kw_pars(a, b)) {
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
    // last-digit loss -- pkw(1e-06, 3, 100) returned 0 where the true
    // value is 1e-16.
    double log_x_alpha = a * std::log(xx);

    // F = 1 - (1 - x^alpha)^beta
    //
    // log F goes through gkw_log1mexp_pow(), which bridges the point where
    // log(1 - x^alpha) underflows: the bare log1mexp(log_surv) returned -Inf
    // there, and pkw(1e-100, 4, 3, log.p = TRUE) was -Inf for a true -919.94.
    double log_v    = gkw_log1mexp(log_x_alpha);
    double log_surv = b * log_v;
    double log_cdf  = gkw_log1mexp_pow(log_x_alpha, log_v, log_surv, b);

    // Emit the requested tail on the requested scale without ever forming
    // 1 - p or log(p) from a value that has already lost its digits.
    double lg = lower_tail ? log_cdf : log_surv;
    out(i) = log_p ? lg : std::exp(lg);
  }
  
  if (bad_par) {
    gkw_warning("pkw: NAs produced");
  }
  
  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// QUANTILE FUNCTION
// ============================================================================

/**
 * @brief Quantile Function (Inverse CDF) of the Kumaraswamy Distribution
 * 
 * Computes quantiles for the Kumaraswamy distribution
 * given probability values.
 * 
 * @param p Vector of probabilities (values in [0,1])
 * @param alpha Shape parameter vector (α > 0)
 * @param beta Shape parameter vector (β > 0)
 * @param lower_tail If TRUE, probabilities are P(X ≤ x); otherwise P(X > x)
 * @param log_p If TRUE, probabilities are given as log(p)
 * 
 * @return NumericVector of quantiles
 * 
 * @details
 * The quantile function has a closed form (unlike the Beta distribution):
 * \deqn{Q(p) = \left\{1 - (1-p)^{1/\beta}\right\}^{1/\alpha}}
 * 
 * @note Exported as .qkw_cpp for internal package use
 */
// [[Rcpp::export(.qkw_cpp, rng = false)]]
Rcpp::NumericVector qkw(
    const arma::vec& p,
    const Rcpp::NumericVector& alpha,
    const Rcpp::NumericVector& beta,
    bool lower_tail = true,
    bool log_p = false
) {
  // Convert R vectors to Armadillo vectors
  arma::vec a_vec(alpha.begin(), alpha.size());
  arma::vec b_vec(beta.begin(), beta.size());
  
  // Determine output length for recycling
  // Zero-length input: follow R's recycling convention and return an empty
  // vector, as dbeta(numeric(0), 1, 1) does. This also guards the
  // `i % vec.n_elem` recycling below against integer division by zero.
  if (p.n_elem == 0 || a_vec.n_elem == 0 || b_vec.n_elem == 0) {
    return Rcpp::NumericVector(0);
  }

  size_t N = std::max({p.n_elem, a_vec.n_elem, b_vec.n_elem});
  
  arma::vec out(N);
  bool bad_par = false;
  
  for (size_t i = 0; i < N; i++) {
    // Extract recycled parameters
    double a = a_vec[i % a_vec.n_elem];
    double b = b_vec[i % b_vec.n_elem];
    double pp = p[i % p.n_elem];
    
    // Validate parameters
    if (!check_kw_pars(a, b)) {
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

    // Q(u) = [1 - (1-u)^(1/beta)]^(1/alpha)
    //
    // Bridged through log(u) where log(1 - u) is no longer a normal double: for
    // u < 2.2e-308 the bare form lost the quantile, although x = (u/beta)^(1/alpha)
    // is ordinary once alpha is large.
    out(i) = std::exp(gkw_log1mexp_pow(log_u, log_1mu, log_1mu / b, 1.0 / b) / a);
  }
  
  if (bad_par) {
    gkw_warning("qkw: NAs produced");
  }
  
  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// RANDOM NUMBER GENERATION
// ============================================================================

/**
 * @brief Random Variate Generation for the Kumaraswamy Distribution
 * 
 * Generates random samples from the Kumaraswamy distribution
 * using the inverse transform method.
 * 
 * @param n Number of random variates to generate
 * @param alpha Shape parameter vector (α > 0)
 * @param beta Shape parameter vector (β > 0)
 * 
 * @return NumericVector of n random variates from Kw distribution
 * 
 * @details
 * Algorithm (extremely efficient due to closed-form quantile):
 * 1. Generate U ~ Uniform(0,1)
 * 2. Return X = Q(U) = {1 - (1-U)^(1/β)}^(1/α)
 * 
 * This is faster than Beta distribution random generation which requires
 * rejection sampling or more complex algorithms.
 * 
 * @note Exported as .rkw_cpp for internal package use
 */
// [[Rcpp::export(.rkw_cpp)]]
Rcpp::NumericVector rkw(
    int n,
    const Rcpp::NumericVector& alpha,
    const Rcpp::NumericVector& beta
) {
  // n = 0 returns numeric(0), matching stats::rbeta(0, 2, 3). Only a
  // negative n is an error.
  if (n < 0) {
    Rcpp::stop("rkw: n must be non-negative");
  }
  if (n == 0) {
    return Rcpp::NumericVector(0);
  }
  
  // Convert R vectors to Armadillo vectors
  arma::vec a_vec(alpha.begin(), alpha.size());
  arma::vec b_vec(beta.begin(), beta.size());
  
  // A zero-length parameter cannot be recycled. Match R's convention
  // (rbeta(3, numeric(0), 1) is NA NA NA with a warning) instead of
  // reaching the `i % vec.n_elem` recycling with a zero divisor.
  if (a_vec.n_elem == 0 || b_vec.n_elem == 0) {
    gkw_warning("rkw: NAs produced");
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

    // Validate parameters
    if (!check_kw_pars(a, b)) {
      out(i) = NA_REAL;
      bad_par = true;
      continue;
    }
    
    // Generate U ~ Uniform(0,1)
    double U = R::runif(0.0, 1.0);

    // x = [1 - (1-U)^(1/beta)]^(1/alpha), inverted in log space. Forming
    // 1 - U and then 1 - (1-U)^(1/beta) in linear arithmetic is what drove the
    // draw out of the open support: once either subtraction rounded to 0 the
    // generator returned exactly 0 or 1.
    // The draw itself is untouched, so the RNG stream is identical to
    // before; only the inversion that follows it changes.
    double log_u = std::log(U);
    double log_1mu = std::log1p(-U);
    out(i) = std::exp(gkw_log1mexp_pow(log_u, log_1mu, log_1mu / b, 1.0 / b) / a);
  }

  if (bad_par) {
    gkw_warning("rkw: NAs produced");
  }

  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// NEGATIVE LOG-LIKELIHOOD FUNCTION
// ============================================================================

/**
 * @brief Negative Log-Likelihood for Kumaraswamy Distribution
 * 
 * Computes the negative log-likelihood function for parameter estimation
 * via maximum likelihood.
 * 
 * @param par Parameter vector of length 2: (α, β)
 * @param data Vector of observations (must be in (0,1))
 * 
 * @return Negative log-likelihood value (scalar)
 * 
 * @details
 * The log-likelihood for n observations is:
 * \deqn{
 *   \ell(\theta) = n[\ln\alpha + \ln\beta]
 *   + (\alpha-1)\sum\ln x_i + (\beta-1)\sum\ln(1-x_i^\alpha)
 * }
 * 
 * Returns +Inf for invalid parameters or data outside (0,1).
 * 
 * @note Exported as .llkw_cpp for internal package use
 */
// [[Rcpp::export(.llkw_cpp, rng = false)]]
double llkw(const Rcpp::NumericVector& par, const Rcpp::NumericVector& data) {
  // Validate parameter vector length
  if (par.size() < 2) {
    return R_PosInf;
  }
  
  // Extract parameters
  double a = par[0];
  double b = par[1];
  
  // Validate parameters using consistent checker
  if (!check_kw_pars(a, b)) {
    return R_PosInf;
  }
  
  // Convert and validate data
  arma::vec x = Rcpp::as<arma::vec>(data);
  if (x.n_elem < 1) {
    return R_PosInf;
  }
  if (x.has_nan() || arma::any(x <= 0.0) || arma::any(x >= 1.0)) {
    return R_PosInf;
  }
  
  const double nd = static_cast<double>(x.n_elem);
  
  // Constant term: n * [log(α) + log(β)]
  double cst = nd * (safe_log(a) + safe_log(b));
  
  // Term 1: (α-1) * Σ log(x)
  arma::vec lx = vec_safe_log(x);
  double sum1 = (a != 1.0) ? ((a - 1.0) * arma::sum(lx)) : 0.0;
  
  // Term 2: (β-1) * Σ log(1-x^α), guarded on b != 1 to avoid 0 * -Inf = NaN
  double sum2 = 0.0;
  if (b != 1.0) {
    arma::vec log_xalpha = a * lx;
    arma::vec log_v = vec_log1mexp(log_xalpha);
    sum2 = (b - 1.0) * arma::sum(log_v);
  }
  
  double loglike = cst + sum1 + sum2;
  if (!std::isfinite(loglike)) {
    return R_PosInf;
  }
  
  return -loglike;
}


// ============================================================================
// GRADIENT OF NEGATIVE LOG-LIKELIHOOD
// ============================================================================

/**
 * @brief Gradient of Negative Log-Likelihood for Kumaraswamy Distribution
 * 
 * Computes the gradient vector of the negative log-likelihood for
 * optimization-based parameter estimation.
 * 
 * @param par Parameter vector of length 2: (α, β)
 * @param data Vector of observations (must be in (0,1))
 * 
 * @return NumericVector of length 2 containing partial derivatives
 *         with respect to (α, β)
 * 
 * @details
 * The gradient components are:
 * - ∂ℓ/∂α = n/α + Σlog(x) - (β-1)Σ[x^α log(x)/(1-x^α)]
 * - ∂ℓ/∂β = n/β + Σlog(1-x^α)
 * 
 * @note Exported as .grkw_cpp for internal package use
 */
// [[Rcpp::export(.grkw_cpp, rng = false)]]
Rcpp::NumericVector grkw(const Rcpp::NumericVector& par, const Rcpp::NumericVector& data) {
  // Validate parameter vector length
  if (par.size() < 2) {
    gkw_warning("Parameter vector must have at least 2 elements for Kw");
    return Rcpp::NumericVector(2, R_NaN);
  }
  
  // Extract parameters
  double alpha = par[0];
  double beta = par[1];
  
  // Validate parameters using consistent checker
  if (!check_kw_pars(alpha, beta)) {
    gkw_warning("Invalid parameters in grkw");
    return Rcpp::NumericVector(2, R_NaN);
  }
  
  // Convert and validate data
  arma::vec x = Rcpp::as<arma::vec>(data);
  if (x.n_elem < 1 || x.has_nan() || arma::any(x <= 0) || arma::any(x >= 1)) {
    gkw_warning("Data must be strictly in (0,1) and non-empty for grkw");
    return Rcpp::NumericVector(2, R_NaN);
  }
  
  const size_t n = x.n_elem;
  const double nd = static_cast<double>(n);
  Rcpp::NumericVector grad(2, 0.0);
  
  double d_alpha = nd / alpha;
  double d_beta = nd / beta;
  
  for (size_t i = 0; i < n; i++) {
    double log_xi = std::log(x(i));
    d_alpha += log_xi;
    
    double log_x_alpha = alpha * log_xi;
    double log_v = gkw_log1mexp(log_x_alpha);
    d_beta += log_v;
    
    // dl/dalpha += (beta-1) * P, guarded on beta != 1 to avoid 0 * Inf = NaN
    if (beta != 1.0) {
      double P = std::exp(log_x_alpha + std::log(-log_xi) - log_v);
      d_alpha += (beta - 1.0) * P;
    }
  }
  
  if (!std::isfinite(d_alpha) || !std::isfinite(d_beta)) {
    gkw_warning("Gradient calculation produced non-finite values in grkw");
    return Rcpp::NumericVector(2, R_NaN);
  }
  
  // Return NEGATIVE gradient (for minimization of negative log-likelihood)
  grad[0] = -d_alpha;
  grad[1] = -d_beta;
  
  return grad;
}


// ============================================================================
// HESSIAN OF NEGATIVE LOG-LIKELIHOOD
// ============================================================================

/**
 * @brief Hessian Matrix of Negative Log-Likelihood for Kumaraswamy Distribution
 * 
 * Computes the Hessian matrix (matrix of second partial derivatives) of
 * the negative log-likelihood for standard error estimation and
 * optimization algorithms.
 * 
 * @param par Parameter vector of length 2: (α, β)
 * @param data Vector of observations (must be in (0,1))
 * 
 * @return NumericMatrix of dimension 2×2 containing the Hessian
 * 
 * @details
 * Computes analytical second derivatives. The Hessian is symmetric.
 * Parameter ordering: (α, β) → indices (0, 1).
 * 
 * The Hessian components are:
 * - H[α,α] = -n/α² - (β-1)Σ[x^α(log x)²(1+x^α/(1-x^α))/(1-x^α)]
 * - H[α,β] = -Σ[x^α log(x)/(1-x^α)]
 * - H[β,β] = -n/β²
 * 
 * Returns NaN matrix for invalid inputs.
 * 
 * @note Exported as .hskw_cpp for internal package use
 */
// [[Rcpp::export(.hskw_cpp, rng = false)]]
Rcpp::NumericMatrix hskw(const Rcpp::NumericVector& par, const Rcpp::NumericVector& data) {
  // Initialize NaN matrix for error cases
  Rcpp::NumericMatrix nanHess(2, 2);
  nanHess.fill(R_NaN);
  
  // Validate parameter vector length
  if (par.size() < 2) {
    gkw_warning("Parameter vector must have at least 2 elements for Kw");
    return nanHess;
  }
  
  // Extract parameters
  double alpha = par[0];
  double beta = par[1];
  
  // Validate parameters using consistent checker
  if (!check_kw_pars(alpha, beta)) {
    gkw_warning("Invalid parameters in hskw");
    return nanHess;
  }
  
  // Convert and validate data
  arma::vec x = Rcpp::as<arma::vec>(data);
  if (x.n_elem < 1 || x.has_nan() || arma::any(x <= 0) || arma::any(x >= 1)) {
    gkw_warning("Data must be strictly in (0,1) and non-empty for hskw");
    return nanHess;
  }
  
  const size_t n = x.n_elem;
  const double nd = static_cast<double>(n);
  Rcpp::NumericMatrix hess(2, 2);
  
  double h_alpha_alpha = -nd / (alpha * alpha);
  double h_alpha_beta = 0.0;
  
  for (size_t i = 0; i < n; i++) {
    double log_xi = std::log(x(i));
    double log_neg_lx = std::log(-log_xi);
    double log_x_alpha = alpha * log_xi;
    double log_v = gkw_log1mexp(log_x_alpha);
    
    // -(beta-1) * x^alpha (log x)^2 / v^2, guarded on beta != 1
    if (beta != 1.0) {
      h_alpha_alpha -= (beta - 1.0) * std::exp(log_x_alpha + 2.0 * log_neg_lx - 2.0 * log_v);
    }
    
    // -x^alpha log(x) / v = +(-log x) * x^alpha / v
    h_alpha_beta += std::exp(log_x_alpha + log_neg_lx - log_v);
  }
  
  // H[β,β] = ∂²ℓ/∂β² = -n/β²
  double h_beta_beta = -nd / (beta * beta);
  
  if (!std::isfinite(h_alpha_alpha) || !std::isfinite(h_alpha_beta) || !std::isfinite(h_beta_beta)) {
    gkw_warning("Hessian calculation produced non-finite values in hskw");
    return nanHess;
  }
  
  // Fill the Hessian matrix (symmetric) - NEGATE for negative log-likelihood
  hess(0, 0) = -h_alpha_alpha;
  hess(0, 1) = hess(1, 0) = -h_alpha_beta;
  hess(1, 1) = -h_beta_beta;
  
  return hess;
}
