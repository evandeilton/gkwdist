/**
 * @file beta.cpp
 * @brief Beta Distribution Functions (GKw Parameterization)
 * 
 * @details
 * This file implements the full suite of distribution functions for the
 * two-parameter Beta distribution using the GKw family parameterization.
 * This is obtained from the Generalized Kumaraswamy distribution by setting
 * α = 1, β = 1, and λ = 1.
 * 
 * **Relationship to GKw:**
 * \deqn{Beta(\gamma, \delta) = GKw(1, 1, \gamma, \delta, 1)}
 * 
 * **Important Parameterization Note:**
 * Unlike the standard Beta(a, b) parameterization, this implementation uses:
 * \deqn{Beta_{GKw}(\gamma, \delta) \equiv Beta_{standard}(\gamma, \delta+1)}
 * 
 * This parameterization ensures consistency across the entire GKw family of
 * distributions where the second shape parameter can be zero (δ ≥ 0).
 * 
 * The Beta distribution has probability density function:
 * \deqn{
 *   f(x; \gamma, \delta) = 
 *   \frac{1}{B(\gamma, \delta+1)} x^{\gamma-1} (1-x)^\delta
 * }
 * for \eqn{x \in (0,1)}, where \eqn{B(\cdot,\cdot)} is the Beta function.
 * 
 * **Derivation from GKw:**
 * Setting α=1, β=1, λ=1 in the GKw PDF:
 * - \eqn{x^{\alpha-1} = x^0 = 1}
 * - \eqn{(1-x^\alpha)^{\beta-1} = (1-x)^0 = 1}
 * - \eqn{[1-(1-x^\alpha)^\beta] = [1-(1-x)] = x}
 * - \eqn{[1-(1-x^\alpha)^\beta]^{\gamma\lambda-1} = x^{\gamma-1}}
 * - \eqn{\{1-[1-(1-x^\alpha)^\beta]^\lambda\}^\delta = (1-x)^\delta}
 * - The constant becomes: \eqn{1/(B(\gamma,\delta+1))}
 * 
 * The cumulative distribution function is:
 * \deqn{
 *   F(x) = I_x(\gamma, \delta+1)
 * }
 * where \eqn{I_x(a,b)} is the regularized incomplete Beta function.
 * 
 * The quantile function (inverse CDF) is:
 * \deqn{
 *   Q(p) = I_p^{-1}(\gamma, \delta+1)
 * }
 * 
 * **Parameter Constraints:**
 * - \eqn{\gamma > 0} (shape parameter)
 * - \eqn{\delta \ge 0} (shape parameter; second Beta shape is \eqn{\delta + 1 \ge 1})
 *
 * **Note on δ = 0:**
 * Because the GKw Beta sub-family is \eqn{\text{Beta}(\gamma, \delta + 1)},
 * \eqn{\delta = 0} is a valid boundary case corresponding to
 * \eqn{\text{Beta}(\gamma, 1)} (the power function distribution; Uniform(0,1)
 * when \eqn{\gamma = 1, \delta = 0}).
 *
 * **Special Cases:**
 * | Distribution | Condition | Relation |
 * |--------------|-----------|----------|
 * | Uniform(0,1) | \eqn{\gamma = 1, \delta = 0} | Beta(1, 1) in this param. |
 * | Power(\eqn{\gamma}) | \eqn{\delta = 0} | Beta(\eqn{\gamma}, 1) in this param. |
 * 
 * **Random Variate Generation:**
 * Uses R's built-in rbeta with adjusted parameters:
 * \deqn{X \sim rbeta(\gamma, \delta+1)}
 * 
 * **Numerical Stability:**
 * All computations use log-space arithmetic and numerically stable helper
 * functions from utils.h to prevent overflow/underflow.
 * 
 * **Implemented Functions:**
 * - dbeta_(): Probability density function (PDF)
 * - pbeta_(): Cumulative distribution function (CDF)
 * - qbeta_(): Quantile function (inverse CDF)
 * - rbeta_(): Random variate generation
 * - llbeta(): Negative log-likelihood for MLE
 * - grbeta(): Gradient of negative log-likelihood
 * - hsbeta(): Hessian of negative log-likelihood
 * 
 * @author Lopes, J. E.
 * @date 2025-01-07
 * 
 * @references
 * Johnson, N. L., Kotz, S., & Balakrishnan, N. (1995). Continuous Univariate
 * Distributions, Volume 2 (2nd ed.). Wiley.
 * 
 * @see gkw.cpp for the parent distribution
 * @see utils.h for numerical stability functions and parameter validators
 * 
 * @note All functions use R's vectorization conventions with parameter recycling.
 * @note Thread-safe: No global state is modified.
 * @note Function names have trailing underscore to avoid conflicts with R's built-in beta functions.
 */

// [[Rcpp::plugins(cpp11)]]
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include "utils.h"


// ============================================================================
// PROBABILITY DENSITY FUNCTION
// ============================================================================

/**
 * @brief Probability Density Function of the Beta Distribution (GKw Parameterization)
 * 
 * Computes the density (or log-density) for the Beta distribution
 * at specified quantiles using GKw-consistent parameterization.
 *
 * @param x Vector of quantiles (values in (0,1))
 * @param gamma Shape parameter vector (γ > 0)
 * @param delta Shape parameter vector (δ ≥ 0)
 * @param log_prob If TRUE, returns log-density; otherwise returns density
 * 
 * @return NumericVector of density values (or log-density if log_prob=TRUE)
 * 
 * @details
 * The log-density is computed as:
 * \deqn{
 *   \log f(x) = -\log B(\gamma, \delta+1)
 *   + (\gamma-1)\log(x) + \delta\log(1-x)
 * }
 * 
 * This corresponds to Beta(γ, δ+1) in standard parameterization.
 * 
 * @note Exported as .dbeta_cpp for internal package use
 */
// [[Rcpp::export(.dbeta_cpp, rng = false)]]
Rcpp::NumericVector dbeta_(
    const arma::vec& x,
    const Rcpp::NumericVector& gamma,
    const Rcpp::NumericVector& delta,
    bool log_prob = false
) {
  // Convert R vectors to Armadillo vectors
  arma::vec g_vec(gamma.begin(), gamma.size());
  arma::vec d_vec(delta.begin(), delta.size());
  
  // Determine output length for recycling
  // Zero-length input: follow R's recycling convention and return an empty
  // vector, as dbeta(numeric(0), 1, 1) does. This also guards the
  // `i % vec.n_elem` recycling below against integer division by zero.
  if (x.n_elem == 0 || g_vec.n_elem == 0 || d_vec.n_elem == 0) {
    return Rcpp::NumericVector(0);
  }

  size_t N = std::max({x.n_elem, g_vec.n_elem, d_vec.n_elem});
  
  // Initialize result with appropriate default
  arma::vec out(N);
  out.fill(log_prob ? R_NegInf : 0.0);
  bool bad_par = false;
  
  for (size_t i = 0; i < N; i++) {
    // Extract recycled parameters
    double g = g_vec[i % g_vec.n_elem];
    double d = d_vec[i % d_vec.n_elem];
    double xx = x[i % x.n_elem];
    
    // Validate parameters (Beta in GKw parameterization requires γ > 0, δ ≥ 0)
    if (!check_beta_pars(g, d)) {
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
      out(i) = gkw_boundary_pdf(xx == 0.0, 1.0, 1.0, g, d, 1.0, log_prob);
      continue;
    }
    
    // Check support: x must be in (0, 1)
    if (xx <= 0.0 || xx >= 1.0 || !R_finite(xx)) {
      continue;
    }
    
    // ---- Log-space computation of density ----
    
    // Normalization constant: -log(B(γ, δ+1))
    double lB = R::lbeta(g, d + 1.0);
    
    // Compute log(x) and log(1-x) without 1.0 - x cancellation near 0
    double lx = safe_log(xx);
    double log_pdf = -lB;
    if (g != 1.0) {
      log_pdf += (g - 1.0) * lx;
    }
    if (d != 0.0) {
      double log_1_minus_x = std::log1p(-xx);
      if (!R_finite(log_1_minus_x)) {
        continue;
      }
      log_pdf += d * log_1_minus_x;
    }
    // The sum above rounds to eps * |lB|; past GKW_LBETA_SADDLE the
    // saddle-point kernel replaces it
    if (std::fabs(lB) > GKW_LBETA_SADDLE) {
      log_pdf = gkw_log_beta_kernel(lx, std::log1p(-xx), g, d + 1.0, lB);
    }

    // Validate result
    if (!R_finite(log_pdf)) {
      continue;
    }
    
    // Return appropriate scale
    out(i) = log_prob ? log_pdf : safe_exp(log_pdf);
  }
  
  if (bad_par) {
    gkw_warning("dbeta_: invalid parameters");
  }
  
  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// CUMULATIVE DISTRIBUTION FUNCTION
// ============================================================================

/**
 * @brief Cumulative Distribution Function of the Beta Distribution (GKw Parameterization)
 * 
 * Computes the cumulative probability for the Beta distribution
 * at specified quantiles using GKw-consistent parameterization.
 * 
 * @param q Vector of quantiles
 * @param gamma Shape parameter vector (γ > 0)
 * @param delta Shape parameter vector (δ > 0)
 * @param lower_tail If TRUE, returns P(X ≤ q); otherwise P(X > q)
 * @param log_p If TRUE, returns log-probability
 * 
 * @return NumericVector of cumulative probabilities
 * 
 * @details
 * The CDF is computed as:
 * \deqn{F(x) = I_x(\gamma, \delta+1)}
 * where \eqn{I_x(a,b)} is the regularized incomplete Beta function.
 * 
 * Uses R's pbeta with adjusted parameters: pbeta(x, γ, δ+1).
 * 
 * @note Exported as .pbeta_cpp for internal package use
 */
// [[Rcpp::export(.pbeta_cpp, rng = false)]]
Rcpp::NumericVector pbeta_(
    const arma::vec& q,
    const Rcpp::NumericVector& gamma,
    const Rcpp::NumericVector& delta,
    bool lower_tail = true,
    bool log_p = false
) {
  // Convert R vectors to Armadillo vectors
  arma::vec g_vec(gamma.begin(), gamma.size());
  arma::vec d_vec(delta.begin(), delta.size());
  
  // Determine output length for recycling
  // Zero-length input: follow R's recycling convention and return an empty
  // vector, as dbeta(numeric(0), 1, 1) does. This also guards the
  // `i % vec.n_elem` recycling below against integer division by zero.
  if (q.n_elem == 0 || g_vec.n_elem == 0 || d_vec.n_elem == 0) {
    return Rcpp::NumericVector(0);
  }

  size_t N = std::max({q.n_elem, g_vec.n_elem, d_vec.n_elem});
  
  arma::vec out(N);
  bool bad_par = false;
  
  for (size_t i = 0; i < N; i++) {
    // Extract recycled parameters
    double g = g_vec[i % g_vec.n_elem];
    double d = d_vec[i % d_vec.n_elem];
    double qq = q[i % q.n_elem];
    
    // Validate parameters
    if (!check_beta_pars(g, d)) {
      out(i) = NA_REAL;
      bad_par = true;
      continue;
    }
    
    // Missing and undefined input propagates, as in d*() above.
    if (ISNAN(qq)) {
      out(i) = R_IsNA(qq) ? NA_REAL : R_NaN;
      continue;
    }
    
    // Handle boundary: q ≤ 0
    if (qq <= 0.0) {
      double v0 = lower_tail ? 0.0 : 1.0;
      out(i) = log_p ? safe_log(v0) : v0;
      continue;
    }
    
    // Handle boundary: q ≥ 1
    if (qq >= 1.0) {
      double v1 = lower_tail ? 1.0 : 0.0;
      out(i) = log_p ? safe_log(v1) : v1;
      continue;
    }
    
    // ---- Compute CDF via R's pbeta with adjusted parameters ----
    // Beta_GKw(γ, δ) = Beta_standard(γ, δ+1)
    // log_p goes to R::pbeta rather than being applied afterwards: taking
    // log() of an already underflowed probability returned -Inf where the log
    // scale still has room (pbeta_(1e-200, 2, 3, log.p = TRUE) gave -Inf
    // against a true -918.73).
    out(i) = gkw_pbeta(qq, g, d + 1.0, lower_tail, log_p);
  }
  
  if (bad_par) {
    gkw_warning("pbeta_: NAs produced");
  }
  
  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// QUANTILE FUNCTION
// ============================================================================

/**
 * @brief Quantile Function (Inverse CDF) of the Beta Distribution (GKw Parameterization)
 * 
 * Computes quantiles for the Beta distribution given probability values
 * using GKw-consistent parameterization.
 * 
 * @param p Vector of probabilities (values in [0,1])
 * @param gamma Shape parameter vector (γ > 0)
 * @param delta Shape parameter vector (δ > 0)
 * @param lower_tail If TRUE, probabilities are P(X ≤ x); otherwise P(X > x)
 * @param log_p If TRUE, probabilities are given as log(p)
 * 
 * @return NumericVector of quantiles
 * 
 * @details
 * The quantile function inverts the CDF:
 * \deqn{Q(p) = I_p^{-1}(\gamma, \delta+1)}
 * 
 * Uses R's qbeta with adjusted parameters: qbeta(p, γ, δ+1).
 * 
 * @note Exported as .qbeta_cpp for internal package use
 */
// [[Rcpp::export(.qbeta_cpp, rng = false)]]
Rcpp::NumericVector qbeta_(
    const arma::vec& p,
    const Rcpp::NumericVector& gamma,
    const Rcpp::NumericVector& delta,
    bool lower_tail = true,
    bool log_p = false
) {
  // Convert R vectors to Armadillo vectors
  arma::vec g_vec(gamma.begin(), gamma.size());
  arma::vec d_vec(delta.begin(), delta.size());
  
  // Determine output length for recycling
  // Zero-length input: follow R's recycling convention and return an empty
  // vector, as dbeta(numeric(0), 1, 1) does. This also guards the
  // `i % vec.n_elem` recycling below against integer division by zero.
  if (p.n_elem == 0 || g_vec.n_elem == 0 || d_vec.n_elem == 0) {
    return Rcpp::NumericVector(0);
  }

  size_t N = std::max({p.n_elem, g_vec.n_elem, d_vec.n_elem});
  
  arma::vec out(N);
  bool bad_par = false;
  
  for (size_t i = 0; i < N; i++) {
    // Extract recycled parameters
    double g = g_vec[i % g_vec.n_elem];
    double d = d_vec[i % d_vec.n_elem];
    double pp = p[i % p.n_elem];
    
    // Validate parameters
    if (!check_beta_pars(g, d)) {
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

    // The Beta quantile comes from R::qbeta through gkw_qbeta_small_root();
    // lower_tail and log_p belong to it rather than being undone beforehand.
    // R::qbeta is only asked for a root at most 1/2: above 1/2 the root is
    // 1 - (reflected root), rounded once. Below DBL_MIN, where R::qbeta
    // saturates, gkw_qbeta_small_root() returns the correct subnormal or 0.
    double log_y;
    if (gkw_qbeta_upper_half(pp, g, d + 1.0, lower_tail, log_p)) {
      out(i) = 1.0 - gkw_qbeta_small_root(pp, d + 1.0, g, !lower_tail, log_p, log_y);
    } else {
      out(i) = gkw_qbeta_small_root(pp, g, d + 1.0, lower_tail, log_p, log_y);
    }
  }
  
  if (bad_par) {
    gkw_warning("qbeta_: NAs produced");
  }
  
  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// RANDOM NUMBER GENERATION
// ============================================================================

/**
 * @brief Random Variate Generation for the Beta Distribution (GKw Parameterization)
 * 
 * Generates random samples from the Beta distribution
 * using GKw-consistent parameterization.
 * 
 * @param n Number of random variates to generate
 * @param gamma Shape parameter vector (γ > 0)
 * @param delta Shape parameter vector (δ > 0)
 * 
 * @return NumericVector of n random variates from Beta distribution
 * 
 * @details
 * Uses R's built-in rbeta with adjusted parameters:
 * \deqn{X \sim rbeta(\gamma, \delta+1)}
 * 
 * @note Exported as .rbeta_cpp for internal package use
 */
// [[Rcpp::export(.rbeta_cpp)]]
Rcpp::NumericVector rbeta_(
    int n,
    const Rcpp::NumericVector& gamma,
    const Rcpp::NumericVector& delta
) {
  // n = 0 returns numeric(0), matching stats::rbeta(0, 2, 3). Only a
  // negative n is an error.
  if (n < 0) {
    Rcpp::stop("rbeta_: n must be non-negative");
  }
  if (n == 0) {
    return Rcpp::NumericVector(0);
  }
  
  // Convert R vectors to Armadillo vectors
  arma::vec g_vec(gamma.begin(), gamma.size());
  arma::vec d_vec(delta.begin(), delta.size());
  
  // A zero-length parameter cannot be recycled. Match R's convention
  // (rbeta(3, numeric(0), 1) is NA NA NA with a warning) instead of
  // reaching the `i % vec.n_elem` recycling with a zero divisor.
  if (g_vec.n_elem == 0 || d_vec.n_elem == 0) {
    gkw_warning("rbeta_: NAs produced");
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
    double g = g_vec[i % g_vec.n_elem];
    double d = d_vec[i % d_vec.n_elem];
    
    // Validate parameters
    if (!check_beta_pars(g, d)) {
      out(i) = NA_REAL;
      bad_par = true;
      continue;
    }
    
    // Generate from Beta(γ, δ+1) using R's rbeta
    double val = R::rbeta(g, d + 1.0);
    out(i) = val;
  }

  if (bad_par) {
    gkw_warning("rbeta_: NAs produced");
  }

  return Rcpp::NumericVector(out.memptr(), out.memptr() + out.n_elem);
}


// ============================================================================
// NEGATIVE LOG-LIKELIHOOD FUNCTION
// ============================================================================

/**
 * @brief Negative Log-Likelihood for Beta Distribution (GKw Parameterization)
 * 
 * Computes the negative log-likelihood function for parameter estimation
 * via maximum likelihood.
 * 
 * @param par Parameter vector of length 2: (γ, δ)
 * @param data Vector of observations (must be in (0,1))
 * 
 * @return Negative log-likelihood value (scalar)
 * 
 * @details
 * The log-likelihood for n observations is:
 * \deqn{
 *   \ell(\theta) = -n\ln B(\gamma,\delta+1)
 *   + (\gamma-1)\sum\ln x_i + \delta\sum\ln(1-x_i)
 * }
 * 
 * Returns +Inf for invalid parameters or data outside (0,1).
 * 
 * @note Exported as .llbeta_cpp for internal package use
 */
// [[Rcpp::export(.llbeta_cpp, rng = false)]]
double llbeta(const Rcpp::NumericVector& par, const Rcpp::NumericVector& data) {
  // Validate parameter vector length
  if (par.size() < 2) {
    return R_PosInf;
  }
  
  // Extract parameters
  double gamma = par[0];
  double delta = par[1];
  
  // Validate parameters using consistent checker
  if (!check_beta_pars(gamma, delta)) {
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
  
  const size_t n = x.n_elem;
  
  // Constant term: -n * log(B(γ, δ+1))
  double logB = R::lbeta(gamma, delta + 1.0);
  double cst = -static_cast<double>(n) * logB;
  
  // Term 1: (γ-1) * Σlog(x) and Term 2: δ * Σlog1p(-x)
  double sum_lx = 0.0;
  double sum_l1mx = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (gamma != 1.0) sum_lx += std::log(x(i));
    if (delta != 0.0) sum_l1mx += std::log1p(-x(i));
  }
  double loglike = cst;
  if (gamma != 1.0) loglike += (gamma - 1.0) * sum_lx;
  if (delta != 0.0) loglike += delta * sum_l1mx;

  // Past GKW_LBETA_SADDLE the sum above rounds to n * eps * |logB|; sum the
  // saddle-point kernel of dbeta_() per observation instead
  if (std::fabs(logB) > GKW_LBETA_SADDLE) {
    loglike = 0.0;
    for (size_t i = 0; i < n; ++i) {
      loglike += gkw_log_beta_kernel(std::log(x(i)), std::log1p(-x(i)),
                                     gamma, delta + 1.0, logB);
    }
  }

  if (!std::isfinite(loglike)) {
    return R_PosInf;
  }
  
  return -loglike;
}


// ============================================================================
// GRADIENT OF NEGATIVE LOG-LIKELIHOOD
// ============================================================================

/**
 * @brief Gradient of Negative Log-Likelihood for Beta Distribution (GKw Parameterization)
 * 
 * Computes the gradient vector of the negative log-likelihood for
 * optimization-based parameter estimation.
 * 
 * @param par Parameter vector of length 2: (γ, δ)
 * @param data Vector of observations (must be in (0,1))
 * 
 * @return NumericVector of length 2 containing partial derivatives
 *         with respect to (γ, δ)
 * 
 * @details
 * The gradient components are:
 * - ∂ℓ/∂γ = -n[ψ(γ) - ψ(γ+δ+1)] + Σlog(x)
 * - ∂ℓ/∂δ = -n[ψ(δ+1) - ψ(γ+δ+1)] + Σlog(1-x)
 * 
 * For negative log-likelihood, we return the negation.
 * 
 * @note Exported as .grbeta_cpp for internal package use
 */
// [[Rcpp::export(.grbeta_cpp, rng = false)]]
Rcpp::NumericVector grbeta(const Rcpp::NumericVector& par, const Rcpp::NumericVector& data) {
  // Validate parameter vector length
  if (par.size() < 2) {
    gkw_warning("Parameter vector must have at least 2 elements for Beta");
    return Rcpp::NumericVector(2, R_NaN);
  }
  
  // Extract parameters
  double gamma = par[0];
  double delta = par[1];
  
  // Validate parameters using consistent checker
  if (!check_beta_pars(gamma, delta)) {
    gkw_warning("Invalid parameters in grbeta");
    return Rcpp::NumericVector(2, R_NaN);
  }
  
  // Convert and validate data
  arma::vec x = Rcpp::as<arma::vec>(data);
  if (x.n_elem < 1 || x.has_nan() || arma::any(x <= 0.0) || arma::any(x >= 1.0)) {
    gkw_warning("Data must be strictly in (0,1) and non-empty for grbeta");
    return Rcpp::NumericVector(2, R_NaN);
  }
  
  const size_t n = x.n_elem;
  const double nd = static_cast<double>(n);
  Rcpp::NumericVector grad(2, 0.0);
  
  // psi(g + d + 1) - psi(g) and psi(g + d + 1) - psi(d + 1), without the
  // cancellation of subtracting two digammas when one shape dominates
  double dpsi_g = gkw_digamma_diff(gamma, delta + 1.0);
  double dpsi_d = gkw_digamma_diff(delta + 1.0, gamma);
  
  // Sum of log terms without 1.0 - x cancellation near 0
  double sum_lx = 0.0;
  double sum_l1mx = 0.0;
  for (size_t i = 0; i < n; ++i) {
    sum_lx += std::log(x(i));
    sum_l1mx += std::log1p(-x(i));
  }
  
  // Gradient of log-likelihood
  double d_gamma = nd * dpsi_g + sum_lx;
  double d_delta = nd * dpsi_d + sum_l1mx;
  
  if (!std::isfinite(d_gamma) || !std::isfinite(d_delta)) {
    gkw_warning("Gradient calculation produced non-finite values in grbeta");
    return Rcpp::NumericVector(2, R_NaN);
  }
  
  // Return NEGATIVE gradient (for minimization of negative log-likelihood)
  grad[0] = -d_gamma;
  grad[1] = -d_delta;
  
  return grad;
}


// ============================================================================
// HESSIAN OF NEGATIVE LOG-LIKELIHOOD
// ============================================================================

/**
 * @brief Hessian Matrix of Negative Log-Likelihood for Beta Distribution (GKw Parameterization)
 * 
 * Computes the Hessian matrix (matrix of second partial derivatives) of
 * the negative log-likelihood for standard error estimation and
 * optimization algorithms.
 * 
 * @param par Parameter vector of length 2: (γ, δ)
 * @param data Vector of observations (must be in (0,1))
 * 
 * @return NumericMatrix of dimension 2×2 containing the Hessian
 * 
 * @details
 * Computes analytical second derivatives. The Hessian is symmetric.
 * Parameter ordering: (γ, δ) → indices (0, 1).
 * 
 * The Hessian components (of log-likelihood ℓ) are:
 * - H[γ,γ] = ∂²ℓ/∂γ² = -n[ψ₁(γ) - ψ₁(γ+δ+1)]
 * - H[δ,δ] = ∂²ℓ/∂δ² = -n[ψ₁(δ+1) - ψ₁(γ+δ+1)]
 * - H[γ,δ] = ∂²ℓ/∂γ∂δ = n*ψ₁(γ+δ+1)
 * 
 * For negative log-likelihood, we return the negation.
 * 
 * Returns NaN matrix for invalid inputs.
 * 
 * @note Exported as .hsbeta_cpp for internal package use
 */
// [[Rcpp::export(.hsbeta_cpp, rng = false)]]
Rcpp::NumericMatrix hsbeta(const Rcpp::NumericVector& par, const Rcpp::NumericVector& data) {
  // Initialize NaN matrix for error cases
  Rcpp::NumericMatrix nanHess(2, 2);
  nanHess.fill(R_NaN);
  
  // Validate parameter vector length
  if (par.size() < 2) {
    gkw_warning("Parameter vector must have at least 2 elements for Beta");
    return nanHess;
  }
  
  // Extract parameters
  double gamma = par[0];
  double delta = par[1];
  
  // Validate parameters using consistent checker
  if (!check_beta_pars(gamma, delta)) {
    gkw_warning("Invalid parameters in hsbeta");
    return nanHess;
  }
  
  // Convert and validate data
  arma::vec x = Rcpp::as<arma::vec>(data);
  if (x.n_elem < 1 || x.has_nan() || arma::any(x <= 0.0) || arma::any(x >= 1.0)) {
    gkw_warning("Data must be strictly in (0,1) and non-empty for hsbeta");
    return nanHess;
  }
  
  const double nd = static_cast<double>(x.n_elem);
  Rcpp::NumericMatrix hess(2, 2);
  
  // Hessian components of log-likelihood using cancellation-free trigamma differences
  double trig_gd = R::trigamma(gamma + delta + 1.0);
  double h_gamma_gamma = -nd * gkw_trigamma_diff(gamma, delta + 1.0);
  double h_delta_delta = -nd * gkw_trigamma_diff(delta + 1.0, gamma);
  double h_gamma_delta = nd * trig_gd;
  
  if (!std::isfinite(h_gamma_gamma) || !std::isfinite(h_delta_delta) || !std::isfinite(h_gamma_delta)) {
    gkw_warning("Hessian calculation produced non-finite values in hsbeta");
    return nanHess;
  }
  
  // Fill the Hessian matrix (symmetric) - NEGATE for negative log-likelihood
  hess(0, 0) = -h_gamma_gamma;
  hess(1, 1) = -h_delta_delta;
  hess(0, 1) = hess(1, 0) = -h_gamma_delta;
  
  return hess;
}
