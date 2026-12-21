/**
 * @file gkw.cpp
 * @brief Generalized Kumaraswamy (GKw) Distribution Functions
 * 
 * @details
 * This file implements the full suite of distribution functions for the
 * five-parameter Generalized Kumaraswamy (GKw) distribution, which serves
 * as the parent distribution for six sub-families in the gkwdist package.
 * 
 * The GKw distribution has probability density function:
 * \deqn{
 *   f(x; \alpha, \beta, \gamma, \delta, \lambda) = 
 *   \frac{\lambda \alpha \beta}{B(\gamma, \delta+1)} x^{\alpha-1} (1-x^\alpha)^{\beta-1}
 *   [1-(1-x^\alpha)^\beta]^{\gamma\lambda-1} \{1-[1-(1-x^\alpha)^\beta]^\lambda\}^\delta
 * }
 * for \eqn{x \in (0,1)}, where \eqn{B(\cdot,\cdot)} is the Beta function.
 * 
 * **Parameter Constraints:**
 * - \eqn{\alpha > 0} (shape parameter)
 * - \eqn{\beta > 0} (shape parameter)
 * - \eqn{\gamma > 0} (shape parameter)
 * - \eqn{\delta \geq 0} (shape parameter)
 * - \eqn{\lambda > 0} (shape parameter)
 * 
 * **Special Cases (Sub-families):**
 * | Distribution | Parameters | Relation to GKw |
 * |--------------|------------|-----------------|
 * | Beta-Kumaraswamy (BKw) | \eqn{\alpha, \beta, \gamma, \delta} | \eqn{\lambda = 1} |
 * | Kumaraswamy-Kumaraswamy (KKw) | \eqn{\alpha, \beta, \delta, \lambda} | \eqn{\gamma = 1} |
 * | Exponentiated Kumaraswamy (EKw) | \eqn{\alpha, \beta, \lambda} | \eqn{\gamma = 1, \delta = 0} |
 * | McDonald/Beta-Power (Mc/BP) | \eqn{\gamma, \delta, \lambda} | \eqn{\alpha = \beta = 1} |
 * | Kumaraswamy (Kw) | \eqn{\alpha, \beta} | \eqn{\gamma = 1, \delta = 0, \lambda = 1} |
 * | Beta | \eqn{\gamma, \delta} | \eqn{\alpha = \beta = \lambda = 1} |
 * 
 * **Numerical Stability:**
 * All computations use log-space arithmetic and numerically stable helper
 * functions from utils.h to prevent overflow/underflow across the full
 * parameter space. Key techniques include:
 * - gkw_log1mexp() for computing log(1 - exp(x)) stably
 * - safe_pow(), safe_exp(), safe_log() for protected arithmetic
 * - Vectorized operations via Armadillo with element-wise stability
 * 
 * **Implemented Functions:**
 * - dgkw(): Probability density function (PDF)
 * - pgkw(): Cumulative distribution function (CDF)
 * - qgkw(): Quantile function (inverse CDF)
 * - rgkw(): Random variate generation
 * - llgkw(): Negative log-likelihood for MLE
 * - grgkw(): Gradient of negative log-likelihood
 * - hsgkw(): Hessian of negative log-likelihood
 * 
 * @author Lopes, J. E.
 * @date 2025-01-07
 * 
 * @references
 * Carrasco, J. M. F., Ferrari, S. L. P., & Cordeiro, G. M. (2010). A new
 * generalized Kumaraswamy distribution. arXiv:1004.0911.
 *
 * Cordeiro, G. M., & de Castro, M. (2011). A new family of generalized
 * distributions. Journal of Statistical Computation and Simulation.
 * 
 * Kumaraswamy, P. (1980). A generalized probability density function for
 * double-bounded random processes. Journal of Hydrology, 46(1-2), 79-88.
 * 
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
// Shared log-space chain for the GKw likelihood family
// ----------------------------------------------------------------------------
//
// The GKw density nests three transformations,
//
//     v = 1 - x^alpha        w = 1 - v^beta        z = 1 - w^lambda
//
// and llgkw(), grgkw() and hsgkw() all need their logarithms. Two of the three
// have a regime where the linear quantity underflows to a boundary that
// gkw_log1mexp() cannot recover from, because its argument arrives as exactly 0
// and log(1 - exp(0)) is -Inf:
//
//   x -> 0 :  v -> 1, so log_v = log1p(-x^alpha) ~ -x^alpha, which underflows
//             to 0 once x^alpha < 5e-324. Then log1mexp(beta*log_v) is -Inf.
//             But w = 1 - v^beta -> beta * x^alpha, so
//             log_w = log(beta) + alpha*log(x).
//
//   x -> 1 :  w -> 1 by the same route one level down, and
//             z = 1 - w^lambda -> lambda * v^beta, so
//             log_z = log(lambda) + beta*log_v.
//
// Each substitution is the first-order limit and agrees with log1mexp() to the
// last bits wherever both are representable: at log_w = -1e-300 with lambda = 2
// the two forms give -690.09 and -690.09.
//
// This is what made llgkw() return NaN where the likelihood is finite:
// llgkw(c(1, 300, 1, 0, 1), c(.8,.85,.9,.95)) gave NaN for an exact 2609.84,
// because log_z came back -Inf and delta was 0, and 0 * -Inf is NaN.
//
// The bridge used to fire on `log_v == 0.0` and `log_w == 0.0` alone, which
// left a band where the linear quantity is subnormal rather than 0 and
// log1mexp() reads its few remaining bits as if they were exact. Each link now
// goes through gkw_log1mexp_pow() in utils.h, which bridges the whole band and
// is bit-identical to the direct form everywhere else.
static inline void gkw_log_chain(double log_x, double alpha, double beta,
                                 double lambda,
                                 double& log_x_alpha, double& log_v,
                                 double& log_v_beta, double& log_w,
                                 double& log_w_lambda, double& log_z) {
  log_x_alpha  = alpha * log_x;
  log_v        = gkw_log1mexp(log_x_alpha);
  log_v_beta   = beta * log_v;
  log_w        = gkw_log1mexp_pow(log_x_alpha, log_v, log_v_beta, beta);
  log_w_lambda = lambda * log_w;
  log_z        = gkw_log1mexp_pow(log_v_beta, log_w, log_w_lambda, lambda);
}

// gkw_mul_small_log() is now defined in src/utils.h so that both grgkw()/hsgkw()
// and src/fisher.cpp share the exact same log-space product bridge.


// ============================================================================
// PROBABILITY DENSITY FUNCTION
// ============================================================================

/**
 * @brief Probability Density Function (PDF) of the GKw Distribution
 * 
 * Computes the density (or log-density) for the Generalized Kumaraswamy
 * distribution at specified quantiles.
 * 
 * @param x Vector of quantiles (values in (0,1))
 * @param alpha Shape parameter vector (\eqn{\alpha > 0})
 * @param beta Shape parameter vector (\eqn{\beta > 0})
 * @param gamma Shape parameter vector (\eqn{\gamma > 0})
 * @param delta Shape parameter vector (\eqn{\delta \geq 0})
 * @param lambda Shape parameter vector (\eqn{\lambda > 0})
 * @param log_prob If TRUE, returns log-density; otherwise returns density
 * 
 * @return NumericVector of density values (or log-density if log_prob=TRUE)
 * 
 * @details
 * For x outside (0,1), returns 0 (or -Inf for log-density).
 * Uses log-space computation throughout to ensure numerical stability.
 * Parameters are recycled to match the longest input vector.
 * 
 * @note Exported as .dgkw_cpp for internal package use
 */
// [[Rcpp::export(.dgkw_cpp, rng = false)]]
Rcpp::NumericVector dgkw(
    const arma::vec& x,
    const Rcpp::NumericVector& alpha,
    const Rcpp::NumericVector& beta,
    const Rcpp::NumericVector& gamma,
    const Rcpp::NumericVector& delta,
    const Rcpp::NumericVector& lambda,
    bool log_prob = false
) {
  // Convert R vectors to Armadillo vectors for efficient computation
  arma::vec alpha_vec(alpha.begin(), alpha.size());
  arma::vec beta_vec(beta.begin(), beta.size());
  arma::vec gamma_vec(gamma.begin(), gamma.size());
  arma::vec delta_vec(delta.begin(), delta.size());
  arma::vec lambda_vec(lambda.begin(), lambda.size());
  
  // Determine output length (maximum of all input lengths for recycling)
  // Zero-length input: follow R's recycling convention and return an empty
  // vector, as dbeta(numeric(0), 1, 1) does. This also guards the
  // `i % vec.n_elem` recycling below against integer division by zero.
  if (x.n_elem == 0 || alpha_vec.n_elem == 0 || beta_vec.n_elem == 0 || gamma_vec.n_elem == 0 || delta_vec.n_elem == 0 || lambda_vec.n_elem == 0) {
    return Rcpp::NumericVector(0);
  }

  size_t n = std::max({x.n_elem, alpha_vec.n_elem, beta_vec.n_elem,
                      gamma_vec.n_elem, delta_vec.n_elem, lambda_vec.n_elem});
  
  // Initialize result vector with appropriate default values
  arma::vec result(n);

  // One warning per call, not one per element. Warning inside the loop cost 51x
  // on 50,000 values with half the parameters invalid, and under
  // options(warn = 2) each call longjmps out of the loop through C++ frames
  // holding live Armadillo objects. R's own convention is a single warning
  // per call.
  bool bad_par = false;

  result.fill(log_prob ? R_NegInf : 0.0);
  
  // Process each element with parameter recycling
  for (size_t i = 0; i < n; ++i) {
    // Extract recycled parameter values
    double a = alpha_vec[i % alpha_vec.n_elem];
    double b = beta_vec[i % beta_vec.n_elem];
    double g = gamma_vec[i % gamma_vec.n_elem];
    double d = delta_vec[i % delta_vec.n_elem];
    double l = lambda_vec[i % lambda_vec.n_elem];
    double xi = x[i % x.n_elem];
    
    // Validate parameters
    if (!check_pars(a, b, g, d, l)) {
      bad_par = true;
      continue;
    }
    
    // Missing and undefined input propagates, as base R does: dbeta(NA) is NA
    // and dbeta(NaN) is NaN. Both used to fall into the "outside the support"
    // branch below -- !R_finite() is true for a NaN -- and were silently
    // replaced by the fill value, 0 or -Inf in log. NA_REAL is itself a NaN
    // carrying a distinguishing payload, so R_IsNA() must be asked first.
    if (ISNAN(xi)) {
      result(i) = R_IsNA(xi) ? NA_REAL : R_NaN;
      continue;
    }
    
    // The closed boundaries carry the limiting density, as base R does:
    // dbeta(0, 0.5, 1) is Inf and dbeta(1, 2, 1) is 2, where this package
    // returned 0 at both ends. Anything strictly outside stays 0.
    if (xi == 0.0 || xi == 1.0) {
      result(i) = gkw_boundary_pdf(xi == 0.0, a, b, g, d, l, log_prob);
      continue;
    }
    
    // Check support: x must be in (0, 1)
    if (xi <= 0.0 || xi >= 1.0 || !R_finite(xi)) {
      continue;
    }
    
    // ---- Log-space computation of density ----
    
    // Normalization constant: log(λαβ / B(γ, δ+1))
    double log_beta_val = R::lbeta(g, d + 1.0);
    double log_const = std::log(l) + std::log(a) + std::log(b) - log_beta_val;
    double gamma_lambda = g * l;
    
    // Compute log(x^α) directly. Forming x^α in linear space and taking its
    // logarithm loses the digits that matter as x approaches 1: doubles are
    // spaced 2.2e-16 apart there, so log(x^α) carries a relative error of
    // 2.2e-16 / (1 - x^α), which reaches 4e-6 by 1 - x = 1e-12. The former
    // guard against x^α >= 1 - sqrt(eps) sidestepped that by returning a
    // density of zero, discarding up to 16.5% of the probability mass of some
    // parameterisations. gkw_log1mexp() below is built for exactly this regime.
    //
    // The chain is shared with llgkw(), grgkw() and hsgkw(), and bridges the
    // two points where the linear quantity underflows to a boundary that
    // log1mexp() cannot recover from. The guards that used to sit between these
    // steps -- one `continue` per intermediate -- dropped the observation
    // entirely and left the fill value, 0 or -Inf in log. That is what made
    // -sum(dgkw(c(1e-300, 0.5, 1-1e-15), 1, 70, 1.5, 2, 1, log = TRUE)) return
    // Inf where llbkw() gives the exact 7688.513058854.
    double log_x_alpha, log_v, log_v_beta, log_w, log_w_lambda, log_z;
    gkw_log_chain(std::log(xi), a, b, l,
                  log_x_alpha, log_v, log_v_beta, log_w, log_w_lambda, log_z);
    
    // Assemble log-density:
    // log(f) = log_const + (α-1)*log(x) + (β-1)*log(v) + (γλ-1)*log(w) + δ*log(z)
    //
    // A coefficient that is exactly zero contributes nothing even where its
    // log is -Inf at the boundary of the support; writing 0 * -Inf gives NaN.
    //
    // The Beta(gamma, delta+1) kernel at y = w^lambda,
    //   K = (gamma - 1) log(y) + delta log(1 - y) - lbeta(gamma, delta + 1),
    // subtracts lbeta from terms of the same size. Once |lbeta| passes
    // GKW_LBETA_SADDLE their rounding exceeds 2e-13, and K comes from the
    // saddle-point form instead; in terms of K the two sums below read
    //   K + lambda log(w) + [the remaining terms].
    double log_kernel = R_NaN;
    if (std::fabs(log_beta_val) > GKW_LBETA_SADDLE) {
      log_kernel = gkw_log_dbeta_saddle(log_w_lambda, log_z, g, d + 1.0);
    }
    const bool saddle = !ISNAN(log_kernel);
    double logdens;
    const double u = -log_x_alpha;
    if (u > 1.0 && gamma_lambda != 1.0) {
      // log(beta) + (alpha-1) log(x) + (gamma lambda - 1) log(w) holds terms of
      // size u that cancel; regrouped as -log(x) + gkw_ratio_term(). With
      // gamma*lambda = 1 nothing cancels and the direct form is kept.
      if (saddle) {
        logdens = std::log(l) + std::log(a) - std::log(xi) + log_w_lambda +
          gkw_ratio_term(u, std::log(b), log_v, log_w) + log_kernel;
        if (b != 1.0)         logdens += (b - 1.0) * log_v;
      } else {
        logdens = std::log(l) + std::log(a) - log_beta_val - std::log(xi) +
          gamma_lambda * log_w + gkw_ratio_term(u, std::log(b), log_v, log_w);
        if (b != 1.0)           logdens += (b - 1.0) * log_v;
        if (d != 0.0)           logdens += d * log_z;
      }
    } else if (saddle) {
      logdens = std::log(l) + std::log(a) + std::log(b) + log_kernel;
      if (a != 1.0)           logdens += (a - 1.0) * std::log(xi);
      if (b != 1.0)           logdens += (b - 1.0) * log_v;
      if (l != 1.0)           logdens += (l - 1.0) * log_w;
    } else {
      logdens = log_const;
      if (a != 1.0)           logdens += (a - 1.0) * std::log(xi);
      if (b != 1.0)           logdens += (b - 1.0) * log_v;
      if (gamma_lambda != 1.0) logdens += (gamma_lambda - 1.0) * log_w;
      if (d != 0.0)           logdens += d * log_z;
    }
    
    // A density that is still not finite here is a genuine boundary value:
    // -Inf in log, 0 on the natural scale, which is what the fill already holds.
    if (!R_finite(logdens)) {
      continue;
    }
    
    // Return appropriate scale
    result(i) = log_prob ? logdens : safe_exp(logdens);
  }
  
  if (bad_par) {
    // Deliberately does NOT say "NaNs produced". This path leaves the fill
    // value -- 0, or -Inf when log = TRUE -- and a warning that names a return
    // value the function does not produce is the very defect this release
    // fixed for q*(): the R wrappers promised NaN while the C++ saturated, so
    // defensive code testing is.nan() saw nothing. dgkw() returning 0 where
    // man/dgkw.Rd promises NaN is a real and separate inconsistency; it is
    // recorded rather than papered over with a message.
    gkw_warning("dgkw: invalid parameters");
  }

  return Rcpp::NumericVector(result.memptr(), result.memptr() + result.n_elem);
}


// ============================================================================
// CUMULATIVE DISTRIBUTION FUNCTION
// ============================================================================

/**
 * @brief Cumulative Distribution Function (CDF) of the GKw Distribution
 * 
 * Computes the cumulative probability for the Generalized Kumaraswamy
 * distribution at specified quantiles.
 * 
 * @param q Vector of quantiles
 * @param alpha Shape parameter vector (\eqn{\alpha > 0})
 * @param beta Shape parameter vector (\eqn{\beta > 0})
 * @param gamma Shape parameter vector (\eqn{\gamma > 0})
 * @param delta Shape parameter vector (\eqn{\delta \geq 0})
 * @param lambda Shape parameter vector (\eqn{\lambda > 0})
 * @param lower_tail If TRUE, returns P(X <= q); otherwise P(X > q)
 * @param log_p If TRUE, returns log-probability
 * 
 * @return NumericVector of cumulative probabilities
 * 
 * @details
 * The CDF is computed as:
 * \deqn{F(x) = I_{[1-(1-x^\alpha)^\beta]^\lambda}(\gamma, \delta+1)}
 * where \eqn{I_y(a,b)} is the regularized incomplete Beta function.
 * 
 * @note Exported as .pgkw_cpp for internal package use
 */
// [[Rcpp::export(.pgkw_cpp, rng = false)]]
Rcpp::NumericVector pgkw(
    const arma::vec& q,
    const Rcpp::NumericVector& alpha,
    const Rcpp::NumericVector& beta,
    const Rcpp::NumericVector& gamma,
    const Rcpp::NumericVector& delta,
    const Rcpp::NumericVector& lambda,
    bool lower_tail = true,
    bool log_p = false
) {
  // Convert R vectors to Armadillo vectors
  arma::vec alpha_vec(alpha.begin(), alpha.size());
  arma::vec beta_vec(beta.begin(), beta.size());
  arma::vec gamma_vec(gamma.begin(), gamma.size());
  arma::vec delta_vec(delta.begin(), delta.size());
  arma::vec lambda_vec(lambda.begin(), lambda.size());
  
  // Determine output length for recycling
  // Zero-length input: follow R's recycling convention and return an empty
  // vector, as dbeta(numeric(0), 1, 1) does. This also guards the
  // `i % vec.n_elem` recycling below against integer division by zero.
  if (q.n_elem == 0 || alpha_vec.n_elem == 0 || beta_vec.n_elem == 0 || gamma_vec.n_elem == 0 || delta_vec.n_elem == 0 || lambda_vec.n_elem == 0) {
    return Rcpp::NumericVector(0);
  }

  size_t n = std::max({q.n_elem, alpha_vec.n_elem, beta_vec.n_elem,
                      gamma_vec.n_elem, delta_vec.n_elem, lambda_vec.n_elem});
  
  arma::vec result(n);

  // One warning per call, not one per element. Warning inside the loop cost 51x
  // on 50,000 values with half the parameters invalid, and under
  // options(warn = 2) each call longjmps out of the loop through C++ frames
  // holding live Armadillo objects. R's own convention is a single warning
  // per call.
  bool bad_par = false;

  
  for (size_t i = 0; i < n; ++i) {
    // Extract recycled parameter values
    double a = alpha_vec[i % alpha_vec.n_elem];
    double b = beta_vec[i % beta_vec.n_elem];
    double g = gamma_vec[i % gamma_vec.n_elem];
    double d = delta_vec[i % delta_vec.n_elem];
    double l = lambda_vec[i % lambda_vec.n_elem];
    double qi = q[i % q.n_elem];
    
    // Validate parameters
    if (!check_pars(a, b, g, d, l)) {
      result(i) = NA_REAL;
      bad_par = true;
      continue;
    }
    
    // Missing and undefined input propagates, as in d*() above.
    if (ISNAN(qi)) {
      result(i) = R_IsNA(qi) ? NA_REAL : R_NaN;
      continue;
    }
    
    // Handle boundary cases: q <= 0
    if (qi <= 0.0) {
      result(i) = lower_tail ? (log_p ? R_NegInf : 0.0) : (log_p ? 0.0 : 1.0);
      continue;
    }
    
    // Handle boundary cases: q >= 1
    if (qi >= 1.0) {
      result(i) = lower_tail ? (log_p ? 0.0 : 1.0) : (log_p ? R_NegInf : 0.0);
      continue;
    }
    
    // ---- Cumulative probability ----
    // Every step is a log(1 - exp(u)); the former chain formed 1 - q^alpha and
    // 1 - (1 - q^alpha)^beta in linear space, which cost the whole lower tail
    // (pgkw at q = 1e-09 returned exactly 0 against a true 4.1e-21).
    // F = I_y(gamma, delta+1) with y = [1 - (1 - q^alpha)^beta]^lambda, and
    // lower_tail/log_p go straight to R::pbeta rather than being applied by
    // forming 1 - p or log(p) afterwards.
    //
    // The remaining loss was in the argument rather than the tail flag. Once y
    // passes 1/2 a double holds it no more finely than 1.1e-16, and the upper
    // tail is a function of 1 - y alone, so it was quantised to whatever that
    // left -- and once l*log_w fell below 1.1e-16, exp() returned exactly 1 and
    // R::pbeta(1, ., ., lower = FALSE) returned exactly 0. Against a 300-digit
    // incomplete beta, pgkw(x, 2, 3, 1.5, 2, 0.8, lower.tail = FALSE) was 1.9%
    // in error by x = 1 - 1e-05 and exactly 0 from 1 - 1e-06 on, where the true
    // value is 5.7e-52 and stays representable down to 1.5e-141.
    //
    // I_y(a,b) = 1 - I_{1-y}(b,a) is exact, and 1 - y is -expm1 of the same
    // exponent that produces y, at full relative accuracy. Reflecting sends the
    // small quantity into pbeta and the large one out of it. Below the crossover
    // the direct form already holds the small quantity and is used for both
    // tails. LOG1MEXP_CROSSOVER is -log(2), the same point gkw_log1mexp()
    // uses to decide which of y and 1 - y a double can hold.
    //
    // The same reflection serves the lower tail on the log scale: with y near 1
    // log F = log(1 - I_{1-y}(delta+1, gamma)) is a tiny negative number that
    // R::pbeta(y, ., ., log = TRUE) rounds to exactly 0 --
    // pgkw(1 - 1e-6, 2, 3, 1.5, 2, 0.8, log.p = TRUE) returned 0 for a true
    // -5.73e-52.
    //
    // The lower tail on the probability scale is reflected as well. Its value
    // depends on 1 - y, and a rounded y carries an absolute error of 1.1e-16
    // that the CDF multiplies by its slope in y, of order gamma: at
    // gamma = 7.3e54 the rounded y can be exactly 1 where the CDF is 0.0047.
    // TOMS 708 returns both tails of I_{1-y}(delta+1, gamma) to full relative
    // accuracy, so the reflected call loses neither.
    //
    // At the other end, log_w is the first link of the chain and underflowed as
    // the chain did: once a*log(q) < -745 it came back -Inf and F was exactly 0,
    // so pgkw(1e-09, 40, 2, 0.05, 0.5, 0.1) returned 0 for a true 0.0163855.
    // gkw_log1mexp_pow() keeps log_w, and gkw_pbeta_from_log() carries a y below
    // DBL_MIN through the leading term of the incomplete beta.
    //
    // The reflected branch needs 1 - y, and near x = 1 it is -expm1(l*log_w)
    // only while log_w is a normal double; past that 1 - y is taken through its
    // logarithm, bridged from log(v^beta) exactly as log_z is in the chain.
    // Without it pgkw(x, 2, 100, 1, 0, 1, lower.tail = FALSE, log.p = TRUE) was
    // -Inf at x = 0.99972, where pkw() gives -750.
    const double DBL_MIN_NORMAL = std::numeric_limits<double>::min();
    double log_q_alpha = a * std::log(qi);
    double log_v = gkw_log1mexp(log_q_alpha);
    double log_v_beta = b * log_v;
    double log_w = gkw_log1mexp_pow(log_q_alpha, log_v, log_v_beta, b);
    double log_y = l * log_w;
    if (log_y > LOG1MEXP_CROSSOVER) {
      if (log_w < -DBL_MIN_NORMAL && log_y < -DBL_MIN_NORMAL) {
        result(i) = gkw_pbeta(-std::expm1(log_y), d + 1.0, g, !lower_tail, log_p);
      } else {
        double log_1my = gkw_log1mexp_pow(log_v_beta, log_w, log_y, l);
        result(i) = gkw_pbeta_from_log(log_1my, d + 1.0, g, !lower_tail, log_p);
      }
    } else {
      result(i) = gkw_pbeta_from_log(log_y, g, d + 1.0, lower_tail, log_p);
    }
  }
  
  if (bad_par) {
    gkw_warning("pgkw: NAs produced");
  }

  return Rcpp::NumericVector(result.memptr(), result.memptr() + result.n_elem);
}


// ============================================================================
// QUANTILE FUNCTION
// ============================================================================

/**
 * @brief Quantile Function (Inverse CDF) of the GKw Distribution
 * 
 * Computes quantiles for the Generalized Kumaraswamy distribution
 * given probability values.
 * 
 * @param p Vector of probabilities (values in [0,1])
 * @param alpha Shape parameter vector (\eqn{\alpha > 0})
 * @param beta Shape parameter vector (\eqn{\beta > 0})
 * @param gamma Shape parameter vector (\eqn{\gamma > 0})
 * @param delta Shape parameter vector (\eqn{\delta \geq 0})
 * @param lambda Shape parameter vector (\eqn{\lambda > 0})
 * @param lower_tail If TRUE, probabilities are P(X <= x); otherwise P(X > x)
 * @param log_p If TRUE, probabilities are given as log(p)
 * 
 * @return NumericVector of quantiles
 * 
 * @details
 * The quantile function is computed by inverting the CDF:
 * \deqn{Q(p) = \{1 - [1 - y^{1/\lambda}]^{1/\beta}\}^{1/\alpha}}
 * where \eqn{y = Q_{Beta}(p; \gamma, \delta+1)}.
 * 
 * @note Exported as .qgkw_cpp for internal package use
 */
// [[Rcpp::export(.qgkw_cpp, rng = false)]]
Rcpp::NumericVector qgkw(
    const arma::vec& p,
    const Rcpp::NumericVector& alpha,
    const Rcpp::NumericVector& beta,
    const Rcpp::NumericVector& gamma,
    const Rcpp::NumericVector& delta,
    const Rcpp::NumericVector& lambda,
    bool lower_tail = true,
    bool log_p = false
) {
  // Convert R vectors to Armadillo vectors
  arma::vec alpha_vec(alpha.begin(), alpha.size());
  arma::vec beta_vec(beta.begin(), beta.size());
  arma::vec gamma_vec(gamma.begin(), gamma.size());
  arma::vec delta_vec(delta.begin(), delta.size());
  arma::vec lambda_vec(lambda.begin(), lambda.size());
  
  // Determine output length for recycling
  // Zero-length input: follow R's recycling convention and return an empty
  // vector, as dbeta(numeric(0), 1, 1) does. This also guards the
  // `i % vec.n_elem` recycling below against integer division by zero.
  if (p.n_elem == 0 || alpha_vec.n_elem == 0 || beta_vec.n_elem == 0 || gamma_vec.n_elem == 0 || delta_vec.n_elem == 0 || lambda_vec.n_elem == 0) {
    return Rcpp::NumericVector(0);
  }

  size_t n = std::max({p.n_elem, alpha_vec.n_elem, beta_vec.n_elem,
                      gamma_vec.n_elem, delta_vec.n_elem, lambda_vec.n_elem});
  
  arma::vec result(n);

  // One warning per call, not one per element. Warning inside the loop cost 51x
  // on 50,000 values with half the parameters invalid, and under
  // options(warn = 2) each call longjmps out of the loop through C++ frames
  // holding live Armadillo objects. R's own convention is a single warning
  // per call.
  bool bad_par = false;

  
  for (size_t i = 0; i < n; ++i) {
    // Extract recycled parameter values
    double a = alpha_vec[i % alpha_vec.n_elem];
    double b = beta_vec[i % beta_vec.n_elem];
    double g = gamma_vec[i % gamma_vec.n_elem];
    double d = delta_vec[i % delta_vec.n_elem];
    double l = lambda_vec[i % lambda_vec.n_elem];
    double pp = p[i % p.n_elem];
    
    // Validate parameters
    if (!check_pars(a, b, g, d, l)) {
      result(i) = NA_REAL;
      bad_par = true;
      continue;
    }
    
    // ---- Normalise the probability, without leaving log space ----
    // The former code did exp(log p) and then 1 - p in linear space. The first
    // flushed the deep tail to zero (qbeta_(-1000, 2, 3, log.p = TRUE) gave 0
    // against a true 2.25e-218); the second cost the upper tail.
    // Missing and undefined input propagates.
    if (ISNAN(pp)) {
      result(i) = R_IsNA(pp) ? NA_REAL : R_NaN;
      continue;
    }
    
    // A probability outside its range has no quantile. The wrappers have
    // always warned that such a value "will produce NaN"; the C++ saturated
    // at 0 or 1 instead, which are outside the open support and which
    // defensive code testing is.nan() could not detect.
    if (log_p ? (pp > 0.0) : (pp < 0.0 || pp > 1.0)) {
      result(i) = R_NaN;
      continue;
    }

    // y = I^-1_{gamma,delta+1}(u); w = y^(1/lambda); x = [1-(1-w)^(1/beta)]^(1/alpha).
    // lower_tail and log_p go straight to R::qbeta instead of being undone by
    // exp() and 1 - p first.
    //
    // log(y) and log(1 - y) come from gkw_log_qbeta(), which reflects above
    // y = 1/2 the way qbkw() always has and pgkw() does -- log(y) of a y rounded
    // to the double grid near 1 put qgkw(1e-26, 2, 3, 1.5, 0.5, 1.2,
    // lower.tail = FALSE) at exactly 1 -- and carries whichever of the two is
    // below DBL_MIN through its leading term. The chain is then inverted from
    // both ends: log(1 - w) is bridged from log(1 - y), so neither a tiny w nor
    // a w next to 1 is flushed.
    double log_y, log_1my;
    gkw_log_qbeta(pp, g, d + 1.0, lower_tail, log_p, log_y, log_1my);
    double log_w   = log_y / l;
    double log_1mw = gkw_log1mexp_pow(log_1my, log_y, log_w, 1.0 / l);
    result(i) = std::exp(gkw_log_inv_link_s(log_w, log_1mw, b) / a);
  }
  
  if (bad_par) {
    gkw_warning("qgkw: NAs produced");
  }

  return Rcpp::NumericVector(result.memptr(), result.memptr() + result.n_elem);
}


// ============================================================================
// RANDOM NUMBER GENERATION
// ============================================================================

/**
 * @brief Random Variate Generation for the GKw Distribution
 * 
 * Generates random samples from the Generalized Kumaraswamy distribution
 * using the inverse transform method.
 * 
 * @param n Number of random variates to generate
 * @param alpha Shape parameter vector (\eqn{\alpha > 0})
 * @param beta Shape parameter vector (\eqn{\beta > 0})
 * @param gamma Shape parameter vector (\eqn{\gamma > 0})
 * @param delta Shape parameter vector (\eqn{\delta \geq 0})
 * @param lambda Shape parameter vector (\eqn{\lambda > 0})
 * 
 * @return NumericVector of n random variates from GKw distribution
 * 
 * @details
 * Uses the representation: if V ~ Beta(γ, δ+1), then
 * \deqn{X = \{1 - [1 - V^{1/\lambda}]^{1/\beta}\}^{1/\alpha} \sim GKw}
 * 
 * @note Exported as .rgkw_cpp for internal package use
 */
// [[Rcpp::export(.rgkw_cpp)]]
Rcpp::NumericVector rgkw(
    int n,
    const Rcpp::NumericVector& alpha,
    const Rcpp::NumericVector& beta,
    const Rcpp::NumericVector& gamma,
    const Rcpp::NumericVector& delta,
    const Rcpp::NumericVector& lambda
) {
  // A negative n (NA_integer_ included) must not reach the allocations below
  if (n < 0) {
    Rcpp::stop("rgkw: n must be non-negative");
  }
  if (n == 0) {
    return Rcpp::NumericVector(0);
  }

  // Convert R vectors to Armadillo vectors
  arma::vec alpha_vec(alpha.begin(), alpha.size());
  arma::vec beta_vec(beta.begin(), beta.size());
  arma::vec gamma_vec(gamma.begin(), gamma.size());
  arma::vec delta_vec(delta.begin(), delta.size());
  arma::vec lambda_vec(lambda.begin(), lambda.size());

  // A zero-length parameter cannot be recycled. Match R's convention
  // (rbeta(3, numeric(0), 1) is NA NA NA with a warning) instead of
  // reaching the `i % vec.n_elem` recycling with a zero divisor.
  if (alpha_vec.n_elem == 0 || beta_vec.n_elem == 0 || gamma_vec.n_elem == 0 ||
      delta_vec.n_elem == 0 || lambda_vec.n_elem == 0) {
    gkw_warning("rgkw: NAs produced");
    return Rcpp::NumericVector(n, NA_REAL);
  }

  arma::vec result(n);

  // One warning per call, not one per element. Warning inside the loop cost 51x
  // on 50,000 values with half the parameters invalid, and under
  // options(warn = 2) each call longjmps out of the loop through C++ frames
  // holding live Armadillo objects. R's own convention is a single warning
  // per call.
  bool bad_par = false;


  for (int i = 0; i < n; ++i) {
    // Extract recycled parameter values
    double a = alpha_vec[i % alpha_vec.n_elem];
    double b = beta_vec[i % beta_vec.n_elem];
    double g = gamma_vec[i % gamma_vec.n_elem];
    double d = delta_vec[i % delta_vec.n_elem];
    double l = lambda_vec[i % lambda_vec.n_elem];
    
    // Validate parameters
    if (!check_pars(a, b, g, d, l)) {
      result(i) = NA_REAL;
      bad_par = true;
      continue;
    }
    
    // V ~ Beta(gamma, delta+1) as log(V) and log(1 - V); for small gamma the
    // draw is made in log space, since V itself underflows, and for gamma far
    // above delta + 1, since 1 - V is lost in V.
    double vi, log_v, log_1mv;
    gkw_rbeta_log(g, d + 1.0, vi, log_v, log_1mv);

    // vi is y = [1 - (1 - x^alpha)^beta]^lambda; invert in log space through
    // the bridged links, which stay exact when log(vi)/lambda is far below -745.
    double log_w   = log_v / l;
    double log_1mw = gkw_log1mexp_pow(log_1mv, log_v, log_w, 1.0 / l);
    result(i) = std::exp(gkw_log_inv_link_s(log_w, log_1mw, b) / a);
  }
  
  if (bad_par) {
    gkw_warning("rgkw: NAs produced");
  }

  return Rcpp::NumericVector(result.memptr(), result.memptr() + result.n_elem);
}


// ============================================================================
// NEGATIVE LOG-LIKELIHOOD FUNCTION
// ============================================================================

/**
 * @brief Negative Log-Likelihood for GKw Distribution
 * 
 * Computes the negative log-likelihood function for parameter estimation
 * via maximum likelihood.
 * 
 * @param par Parameter vector of length 5: (α, β, γ, δ, λ)
 * @param data Vector of observations (must be in (0,1))
 * 
 * @return Negative log-likelihood value (scalar)
 * 
 * @details
 * The log-likelihood for n observations is:
 * \deqn{\ell(\theta) = n[\ln\lambda + \ln\alpha + \ln\beta - \ln B(\gamma,\delta+1)]
 *       + (\alpha-1)\sum\ln x_i + (\beta-1)\sum\ln(1-x_i^\alpha)
 *       + (\gamma\lambda-1)\sum\ln w_i + \delta\sum\ln z_i}
 * where \eqn{w_i = 1-(1-x_i^\alpha)^\beta} and \eqn{z_i = 1-w_i^\lambda}.
 * 
 * Returns +Inf for invalid parameters or data outside (0,1).
 * 
 * @note Exported as .llgkw_cpp for internal package use
 */
// [[Rcpp::export(.llgkw_cpp, rng = false)]]
double llgkw(const Rcpp::NumericVector& par, const Rcpp::NumericVector& data) {
  if (par.size() < 5) {
    return R_PosInf;
  }

  // Extract parameters
  double alpha = par[0];
  double beta = par[1];
  double gamma = par[2];
  double delta = par[3];
  double lambda = par[4];
  
  // Validate parameters
  if (!check_pars(alpha, beta, gamma, delta, lambda)) {
    return R_PosInf;
  }
  
  // Convert data to Armadillo vector
  arma::vec x = Rcpp::as<arma::vec>(data);
  
  if (x.n_elem < 1 || x.has_nan() || arma::any(x <= 0) || arma::any(x >= 1)) {
    return R_PosInf;
  }
  
  const size_t n = x.n_elem;
  const double nd = static_cast<double>(n);
  
  // ---- Compute log-likelihood terms ----
  
  double log_beta_term = R::lbeta(gamma, delta + 1);
  const double log_beta = std::log(beta);
  
  const double c1 = alpha - 1.0;
  const double c2 = beta - 1.0;
  const double gamma_lambda = gamma * lambda;
  const double c3 = gamma_lambda - 1.0;
  const double c4 = delta;
  
  double term1 = 0.0, term2 = 0.0, term3 = 0.0, term4 = 0.0;
  // Observations with u = -alpha*log(x) > 1 use the regrouped form of
  // log(beta) + (alpha-1) log(x) + log(w), free of terms of size u
  double term5 = 0.0;
  size_t n_large = 0;
  
  for (size_t i = 0; i < n; i++) {
    double log_xi = std::log(x(i));
    double log_x_alpha, log_v, log_v_beta, log_w, log_w_lambda, log_z;
    gkw_log_chain(log_xi, alpha, beta, lambda,
                  log_x_alpha, log_v, log_v_beta, log_w, log_w_lambda, log_z);
    
    if (-log_x_alpha > 1.0 && c3 != 0.0) {
      term5 += -log_xi + gamma_lambda * log_w +
        gkw_ratio_term(-log_x_alpha, log_beta, log_v, log_w);
      ++n_large;
    } else {
      if (c1 != 0.0) term1 += c1 * log_xi;
      if (c3 != 0.0) term3 += c3 * log_w;
    }
    if (c2 != 0.0) term2 += c2 * log_v;
    if (c4 != 0.0) term4 += c4 * log_z;
  }
  
  // Constant term: n * log(λαβ / B(γ, δ+1)); log(β) only for the observations
  // that do not carry it in term5
  const double n_small = static_cast<double>(n - n_large);
  double constant_term =
    (n_large == 0)
    ? nd * (std::log(lambda) + std::log(alpha) + log_beta - log_beta_term)
    : n_small * log_beta +
      nd * (std::log(lambda) + std::log(alpha) - log_beta_term);
  
  double loglike = constant_term + term1 + term2 + term3 + term4 + term5;

  // Past GKW_LBETA_SADDLE the sums round to n * eps * |lbeta|; sum the
  // per-observation form of dgkw() with the saddle-point Beta kernel instead
  if (std::fabs(log_beta_term) > GKW_LBETA_SADDLE) {
    loglike = 0.0;
    for (size_t i = 0; i < n; i++) {
      double log_xi = std::log(x(i));
      double log_x_alpha, log_v, log_v_beta, log_w, log_w_lambda, log_z;
      gkw_log_chain(log_xi, alpha, beta, lambda,
                    log_x_alpha, log_v, log_v_beta, log_w, log_w_lambda, log_z);
      const double K = gkw_log_beta_kernel(log_w_lambda, log_z, gamma,
                                           delta + 1.0, log_beta_term);
      const double u = -log_x_alpha;
      double lf;
      if (u > 1.0 && gamma_lambda != 1.0) {
        lf = std::log(lambda) + std::log(alpha) - log_xi + log_w_lambda +
          gkw_ratio_term(u, log_beta, log_v, log_w) + K;
        if (c2 != 0.0) lf += c2 * log_v;
      } else {
        lf = std::log(lambda) + std::log(alpha) + log_beta + K;
        if (c1 != 0.0)     lf += c1 * log_xi;
        if (c2 != 0.0)     lf += c2 * log_v;
        if (lambda != 1.0) lf += (lambda - 1.0) * log_w;
      }
      loglike += lf;
    }
  }

  if (!std::isfinite(loglike)) {
    return R_PosInf;
  }
  
  // Return negative log-likelihood
  return -loglike;
}


// ============================================================================
// GRADIENT OF NEGATIVE LOG-LIKELIHOOD
// ============================================================================

/**
 * @brief Gradient of Negative Log-Likelihood for GKw Distribution
 * 
 * Computes the gradient vector of the negative log-likelihood for
 * optimization-based parameter estimation.
 * 
 * @param par Parameter vector of length 5: (α, β, γ, δ, λ)
 * @param data Vector of observations (must be in (0,1))
 * 
 * @return NumericVector of length 5 containing partial derivatives
 *         with respect to (α, β, γ, δ, λ)
 * 
 * @details
 * Computes analytical gradients using chain rule and log-space arithmetic
 * for numerical stability. Returns NaN vector for invalid inputs.
 * 
 * @note Exported as .grgkw_cpp for internal package use
 */
// [[Rcpp::export(.grgkw_cpp, rng = false)]]
Rcpp::NumericVector grgkw(const Rcpp::NumericVector& par, const Rcpp::NumericVector& data) {
  if (par.size() < 5) {
    gkw_warning("Parameter vector must have at least 5 elements for GKw");
    return Rcpp::NumericVector(5, R_NaN);
  }

  // Extract parameters
  double alpha = par[0];
  double beta = par[1];
  double gamma = par[2];
  double delta = par[3];
  double lambda = par[4];
  
  // Validate parameters
  if (!check_pars(alpha, beta, gamma, delta, lambda)) {
    gkw_warning("Invalid parameters in grgkw");
    return Rcpp::NumericVector(5, R_NaN);
  }
  
  // Convert and validate data
  arma::vec x = Rcpp::as<arma::vec>(data);

  if (x.n_elem < 1 || x.has_nan() || arma::any(x <= 0) || arma::any(x >= 1)) {
    gkw_warning("Data must be strictly in (0,1) and non-empty for grgkw");
    return Rcpp::NumericVector(5, R_NaN);
  }
  
  const size_t n = x.n_elem;
  const double nd = static_cast<double>(n);
  Rcpp::NumericVector grad(5, 0.0);
  
  // ---- Compute gradient components ----
  //
  // Every ratio below is written as a single exp() of a difference of logs.
  // The former code built the reciprocals separately -- vec_safe_exp(-log_v),
  // vec_safe_exp(-log_w), vec_safe_exp(-log_z) -- and each of those overflowed
  // to +Inf on its own, long before the product it belonged to was large. The
  // whole gradient then came back NaN where llgkw() was finite and correct:
  //
  //   par = (1, 70, 1.5, 2, 1), x = c(.10,.25,.40,.72,.99)
  //     llgkw           1386.78983044      (finite, correct)
  //     grgkw           NaN NaN NaN NaN NaN
  //     numDeriv::grad  -662.27 20.27 -6.76 472.41 -15.00
  //
  // Correcting LOG_DBL_MAX moved that boundary out by a factor of 2.3 but did
  // not remove it: beta = 70 recovered, beta = 200 still broke. Keeping the
  // quotient inside one exponential removes it entirely, since only the
  // difference of the logs has to be representable, not the reciprocal.
  //
  // As in llgkw(), a coefficient that is exactly zero never multiplies a log,
  // so a -Inf at the boundary of the support cannot become NaN.
  double d_alpha  = nd / alpha;
  double d_beta   = nd / beta;
  double d_lambda = nd / lambda;
  double sum_log_w = 0.0, sum_log_z = 0.0;
  
  const double ca2 = (gamma * lambda - 1.0) * beta;   // alpha, w term
  const double ca3 = delta * lambda * beta;           // alpha, z term
  const double cb1 = gamma * lambda - 1.0;            // beta,  w term
  const double cb2 = delta * lambda;                  // beta,  z term
  
  const double log_alpha = std::log(alpha);
  const double log_beta = std::log(beta);
  const double log_lambda = std::log(lambda);
  double sum_log_w_lambda = 0.0;  // log(w) of the observations with u <= 1
  // Sums of the log-scale scores where u = -alpha*log(x) > 1, and their count
  double G[3] = {0.0, 0.0, 0.0};
  size_t n_large = 0;
  
  for (size_t i = 0; i < n; i++) {
    double log_xi = std::log(x(i));
    double log_x_alpha, log_v, log_v_beta, log_w, log_w_lambda, log_z;
    gkw_log_chain(log_xi, alpha, beta, lambda,
                  log_x_alpha, log_v, log_v_beta, log_w, log_w_lambda, log_z);
    
    sum_log_w += log_w;
    sum_log_z += log_z;
    
    const double u = -log_x_alpha;
    if (u > 1.0) {
      // Log-scale score through the recursion, converted after the loop
      const GkwLargeU s(u, log_alpha, log_xi, beta, log_beta, lambda,
                        log_lambda, log_v, log_v_beta, log_w, gamma, delta,
                        false);
      G[0] += s.g_a;
      G[1] += s.g_b;
      G[2] += s.g_l;
      ++n_large;
      continue;
    }
    sum_log_w_lambda += log_w;
    
    double log_v_beta_m1  = (beta - 1.0) * log_v;
    double log_w_lambda_m1 = (lambda - 1.0) * log_w;
    
    // dl/dalpha = n/alpha + sum log(x)
    //             - sum x^a log(x) [ (b-1)/v - (gl-1) b v^(b-1)/w
    //                                        + d l b v^(b-1) w^(l-1)/z ]
    d_alpha += log_xi;
    double a_acc = 0.0;
    if (beta != 1.0) a_acc += (beta - 1.0) * std::exp(log_x_alpha - log_v);
    if (ca2 != 0.0)  a_acc -= ca2 * std::exp(log_x_alpha + log_v_beta_m1 - log_w);
    if (ca3 != 0.0) {
      // ca3 joins the exponent once exp() alone overflows (z near 0, tiny lambda)
      const double e3 = log_x_alpha + log_v_beta_m1 + log_w_lambda_m1 - log_z;
      a_acc += (e3 < 700.0) ? ca3 * std::exp(e3) : std::exp(std::log(ca3) + e3);
    }
    d_alpha -= log_xi * a_acc;
    
    // dl/dbeta = n/beta + sum log(v)
    //            - sum v^b log(v) [ (gl-1)/w - d l w^(l-1)/z ]
    d_beta += log_v;
    if (cb1 != 0.0)
      d_beta -= cb1 * gkw_mul_small_log(log_v, log_x_alpha, log_v_beta - log_w);
    if (cb2 != 0.0)
      d_beta += cb2 * gkw_mul_small_log(log_v, log_x_alpha,
                                        log_v_beta + log_w_lambda_m1 - log_z);
    
    // dl/dlambda = n/lambda + gamma sum log(w) - delta sum w^l log(w) / z
    if (delta != 0.0) {
      d_lambda -= delta * gkw_mul_small_log(log_w, log_v_beta,
                                            log_w_lambda - log_z);
    }
  }
  
  // dl/dgamma = -n[psi(g) - psi(g+d+1)] + lambda sum log(w); the psi differences
  // come from gkw_digamma_diff(), which does not cancel when gamma >> delta + 1
  double d_gamma = nd * gkw_digamma_diff(gamma, delta + 1.0) +
    lambda * sum_log_w;
  
  // dl/ddelta = -n[psi(d+1) - psi(g+d+1)] + sum log(z)
  double d_delta = nd * gkw_digamma_diff(delta + 1.0, gamma) +
    sum_log_z;
  
  d_lambda += gamma * sum_log_w_lambda;

  // Those observations contribute g/theta in place of their 1/theta in
  // n/theta; when all of them do, n/theta cancels exactly
  if (n_large > 0) {
    const double nl = static_cast<double>(n_large);
    d_alpha  = (d_alpha  - nl / alpha)  + G[0] / alpha;
    d_beta   = (d_beta   - nl / beta)   + G[1] / beta;
    d_lambda = (d_lambda - nl / lambda) + G[2] / lambda;
  }
  
  // Validate gradient components. A component that is still not finite here is
  // a genuine boundary, not a lost quotient, so say so rather than returning a
  // silent NaN vector.
  if (!R_finite(d_alpha) || !R_finite(d_beta) || !R_finite(d_gamma) || 
      !R_finite(d_delta) || !R_finite(d_lambda)) {
      gkw_warning("grgkw: the log-space chain reached the boundary of the "
                  "support for at least one observation; returning NaN");
      return Rcpp::NumericVector(5, R_NaN);
  }
  
  // Return NEGATIVE gradient (for minimization of negative log-likelihood)
  grad[0] = -d_alpha;
  grad[1] = -d_beta;
  grad[2] = -d_gamma;
  grad[3] = -d_delta;
  grad[4] = -d_lambda;
  
  return grad;
}


// ============================================================================
// HESSIAN OF NEGATIVE LOG-LIKELIHOOD
// ============================================================================

/**
 * @brief Hessian Matrix of Negative Log-Likelihood for GKw Distribution
 * 
 * Computes the Hessian matrix (matrix of second partial derivatives) of
 * the negative log-likelihood for standard error estimation and
 * optimization algorithms.
 * 
 * @param par Parameter vector of length 5: (α, β, γ, δ, λ)
 * @param data Vector of observations (must be in (0,1))
 * 
 * @return NumericMatrix of dimension 5×5 containing the Hessian
 * 
 * @details
 * Computes analytical second derivatives. The Hessian is symmetric,
 * so only unique elements are computed. Returns NaN matrix for invalid inputs.
 * 
 * Parameter ordering in matrix: (α, β, γ, δ, λ) corresponding to
 * indices (0, 1, 2, 3, 4).
 * 
 * @note Exported as .hsgkw_cpp for internal package use
 */
// [[Rcpp::export(.hsgkw_cpp, rng = false)]]
Rcpp::NumericMatrix hsgkw(const Rcpp::NumericVector& par, const Rcpp::NumericVector& data) {
  if (par.size() < 5) {
    gkw_warning("Parameter vector must have at least 5 elements for GKw");
    Rcpp::NumericMatrix nanH(5, 5);
    nanH.fill(R_NaN);
    return nanH;
  }

  // Extract parameters
  double alpha  = par[0];
  double beta   = par[1];
  double gamma  = par[2];
  double delta  = par[3];
  double lambda = par[4];
  
  // Validate parameters
  if (!check_pars(alpha, beta, gamma, delta, lambda)) {
    gkw_warning("Invalid parameters in hsgkw");
    Rcpp::NumericMatrix nanH(5, 5);
    nanH.fill(R_NaN);
    return nanH;
  }
  
  // Convert and validate data
  arma::vec x = Rcpp::as<arma::vec>(data);
  if (x.n_elem < 1 || x.has_nan() || arma::any(x <= 0) || arma::any(x >= 1)) {
    gkw_warning("Data must be strictly in (0,1) and non-empty for hsgkw");
    Rcpp::NumericMatrix nanH(5, 5);
    nanH.fill(R_NaN);
    return nanH;
  }
  
  const size_t n = x.n_elem;
  const double nd = static_cast<double>(n);
  arma::mat H(5, 5, arma::fill::zeros);
  
  // ---- Constant terms (independent of observations) ----
  H(4, 4) += -nd / (lambda * lambda);
  H(0, 0) += -nd / (alpha * alpha);
  H(1, 1) += -nd / (beta * beta);
  H(2, 2) += -nd * gkw_trigamma_diff(gamma, delta + 1.0);
  H(3, 3) += -nd * gkw_trigamma_diff(delta + 1.0, gamma);
  H(2, 3) += nd * R::trigamma(gamma + delta + 1.0);
  H(3, 2) = H(2, 3);
  
  const double c_w = gamma * lambda - 1.0;
  const double log_alpha = std::log(alpha);
  const double log_beta = std::log(beta);
  const double log_lambda = std::log(lambda);
  // Sums of the log-scale terms where u = -alpha*log(x) > 1, and their count
  double S[12] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  size_t n_large = 0;

  for (size_t i = 0; i < n; i++) {
    double log_xi = std::log(x(i));

    double log_x_alpha, log_v, log_v_beta, log_w, log_w_lambda, log_z;
    gkw_log_chain(log_xi, alpha, beta, lambda,
                  log_x_alpha, log_v, log_v_beta, log_w, log_w_lambda, log_z);

    const double u = -log_x_alpha;
    if (u > 1.0) {
      // Log-scale second derivatives, converted after the loop
      const GkwLargeU s(u, log_alpha, log_xi, beta, log_beta, lambda,
                        log_lambda, log_v, log_v_beta, log_w, gamma, delta,
                        true);
      S[0] += s.n_aa;
      S[1] += s.h_ab;
      S[2] += s.h_al;
      S[3] += s.n_bb;
      S[4] += s.h_bl;
      S[5] += s.n_ll;
      S[6] -= s.W * s.c_a;       // gamma crosses: -gamma W c
      S[7] -= s.W * s.c_b;
      S[8] += s.q_W * s.c_a;     // delta crosses: delta q(W) c
      S[9] += s.q_W * s.c_b;
      S[10] += s.q_W;
      H(2, 4) += log_w;
      ++n_large;
      continue;
    }

    double log_v_beta_m1   = (beta - 1.0) * log_v;
    double log_w_lambda_m1 = (lambda - 1.0) * log_w;

    double P   = -log_xi * std::exp(log_x_alpha - log_v);
    double PS  =  log_xi * std::exp(log_x_alpha + log_v_beta_m1 - log_w);
    double Q   =  beta * PS;
    double R   = -gkw_mul_small_log(log_v, log_x_alpha, log_v_beta - log_w);
    double TPS =  log_xi * std::exp(log_x_alpha + log_v_beta_m1 +
                                    log_w_lambda_m1 - log_z);
    double TQ  =  beta * TPS;
    double TR  = -gkw_mul_small_log(log_v, log_x_alpha,
                                    log_v_beta + log_w_lambda_m1 - log_z);
    double U   = -lambda * TQ;
    double V   = -lambda * TR;
    double W   = -gkw_mul_small_log(log_w, log_v_beta, log_w_lambda - log_z);

    double phi1 = gkw_phi_1m_cu_over_1m1muc(log_x_alpha, beta, log_w);
    double A1   = gkw_one_plus_t_over_1mexp(log_v_beta);

    if (beta != 1.0) {
      double dP_dalpha = P * (log_xi - P);
      H(0, 0) += (beta - 1.0) * dP_dalpha;
    }
    if (c_w != 0.0) {
      double dQ_dalpha = (phi1 == 0.0) ? 0.0
          : (beta * std::exp(log_x_alpha + 2.0 * std::log(-log_xi) +
                             (beta - 2.0) * log_v - log_w) * phi1);
      double dQ_dbeta = PS * A1;
      double dR_dbeta = R * (log_v - R);
      H(0, 0) += c_w * dQ_dalpha;
      H(0, 1) += c_w * dQ_dbeta;
      H(1, 1) += c_w * dR_dbeta;
    }
    if (delta != 0.0) {
      double phi2 = gkw_phi_1m_cu_over_1m1muc(log_v_beta, lambda, log_z);
      double A2   = gkw_one_plus_t_over_1mexp(log_w_lambda);

      double u_a_bracket = (log_v_beta < LOG1MEXP_CROSSOVER)
          ? (1.0 - std::exp(std::log(beta) + log_x_alpha - log_w) * phi2)
          : (phi1 + std::exp(std::log(beta) + log_x_alpha - log_w +
                             std::log(lambda) + log_v_beta - log_z));
      double dU_dalpha = -lambda * beta *
          std::exp(log_x_alpha + 2.0 * std::log(-log_xi) +
                   (beta - 2.0) * log_v + log_w_lambda_m1 - log_z) *
          u_a_bracket;

      double dU_dbeta = (log_v_beta < LOG1MEXP_CROSSOVER)
          ? (-lambda * TPS * (1.0 + (log_v_beta * std::exp(-log_w)) * phi2))
          : (-lambda * (TQ * (lambda * R - V) + TPS * A1));

      double dU_dlambda = -TQ * A2;

      double dV_dbeta = (phi2 == 0.0) ? 0.0
          : (lambda * std::exp(2.0 * gkw_log_neg_log1mexp(log_x_alpha, log_v) +
                               log_v_beta + (lambda - 2.0) * log_w - log_z) *
             phi2);

      double dV_dlambda = -TR * A2;
      double dW_dlambda = W * (log_w - W);

      H(0, 0) += delta * dU_dalpha;
      H(0, 1) += delta * dU_dbeta;
      H(0, 4) += delta * dU_dlambda;
      H(1, 1) += delta * dV_dbeta;
      H(1, 4) += delta * dV_dlambda;
      H(4, 4) += delta * dW_dlambda;
    }

    // Mixed derivatives that carry no vanishing factor
    H(0, 1) += P;
    H(0, 2) += lambda * Q;
    H(0, 3) += U;
    H(0, 4) += gamma * Q;

    H(1, 2) += lambda * R;
    H(1, 3) += V;
    H(1, 4) += gamma * R;

    H(2, 4) += log_w;
    H(3, 4) += W;
  }

  // Natural scale: (h_ij - [i == j] g_i) / (theta_i theta_j); the diagonals
  // hold h_ii - g_i, so the -1/theta^2 already in H is taken back out
  if (n_large > 0) {
    const double nl = static_cast<double>(n_large);
    const double aa = alpha * alpha, bb = beta * beta, l2 = lambda * lambda;
    H(0, 0) = (H(0, 0) + nl / aa) + S[0] / aa;
    H(0, 1) += S[1] / (alpha * beta);
    H(0, 4) += S[2] / (alpha * lambda);
    H(1, 1) = (H(1, 1) + nl / bb) + S[3] / bb;
    H(1, 4) += S[4] / (beta * lambda);
    H(4, 4) = (H(4, 4) + nl / l2) + S[5] / l2;
    H(0, 2) += S[6] / alpha;
    H(1, 2) += S[7] / beta;
    H(0, 3) += S[8] / alpha;
    H(1, 3) += S[9] / beta;
    H(3, 4) += S[10] / lambda;
  }

  // Only the upper triangle is accumulated above; mirror it
  H = arma::symmatu(H);

  // An entry that is still not finite here is a genuine boundary, and the whole
  // matrix goes with it, as in the other six families.
  if (!H.is_finite()) {
    gkw_warning("Hessian calculation produced non-finite values in hsgkw");
    Rcpp::NumericMatrix nanH(5, 5);
    nanH.fill(R_NaN);
    return nanH;
  }

  // Return NEGATIVE Hessian (for minimization of negative log-likelihood)
  return Rcpp::wrap(-H);
}

