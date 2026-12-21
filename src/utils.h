// utils.h
// Utility functions for Generalized Kumaraswamy distributions package
// Author: Lopes, J. E.
// Date: 2025-10-07
//
// This header provides numerically stable functions and parameter validators
// for various Kumaraswamy-based distributions implemented in the package.

#ifndef GKWDIST_UTILS_H
#define GKWDIST_UTILS_H

// [[Rcpp::plugins(cpp11)]]
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <cmath>
#include <limits>
#include <algorithm>
#include <string>
#include <functional>
#include <vector>
#include <random>

/*
 * ===========================================================================
 * COMPILE-TIME MATHEMATICAL CONSTANTS
 * ===========================================================================
 * All constants are computed at compile-time (constexpr) to eliminate
 * runtime initialization overhead. Values are provided with maximum
 * precision available in IEEE 754 double precision (53-bit mantissa).
 */

namespace {  // Anonymous namespace prevents ODR violations across translation units

// Machine precision constants
constexpr double EPSILON      = std::numeric_limits<double>::epsilon();        // ~2.220446e-16
  constexpr double DBL_MIN_SAFE = std::numeric_limits<double>::min() * 10.0;   // ~2.225074e-307
  constexpr double DBL_MAX_SAFE = std::numeric_limits<double>::max() / 10.0;   // ~1.797693e+307
  
  // Logarithmic bounds (pre-calculated for performance). Each name states which
  // quantity it is the natural logarithm of; they are not interchangeable.
  // LOG_DBL_MIN is log(DBL_MIN) and LOG_DBL_MIN_SAFE is log(DBL_MIN_SAFE); the two
  // differ by log(10), so safe_exp() and safe_log() must each use their own.
  constexpr double LOG_DBL_MIN      = -708.3964185322641;  // log(std::numeric_limits<double>::min())
  constexpr double LOG_DBL_MIN_SAFE = -706.09383343927004; // log(DBL_MIN_SAFE)
  constexpr double LOG_DBL_MAX      = 707.48012780038994;  // log(DBL_MAX_SAFE)
  // log(std::numeric_limits<double>::max()). The overflow tests in safe_exp()
  // and safe_pow() used LOG_DBL_MAX above, which is log(DBL_MAX / 10), and so
  // returned +Inf for every result in (1.8e307, 1.8e308] that a double holds:
  // dkw(5e-324, 0.045, 1) is 2.57e307 and came back Inf.
  constexpr double LOG_DBL_MAX_EXACT = 709.78271289338397; // log(DBL_MAX)

  // Mathematical constants (maximum precision)
  constexpr double LN2          = 0.6931471805599453094172321214581766;  // log(2)
  constexpr double SQRT_EPSILON = 1.4901161193847656e-08;  // sqrt(EPSILON) for double
  
  // Optimized thresholds for numerical stability (based on Mächler 2012)
  constexpr double LOG1MEXP_CROSSOVER = -0.6931471805599453;  // -log(2)
  // |lbeta(gamma, delta + 1)| above which a Beta kernel is taken in
  // saddle-point form (gkw_log_dbeta_saddle): below it the direct sum
  // rounds to less than 2.2e-13
  constexpr double GKW_LBETA_SADDLE = 1.0e3;
  constexpr double LOG1MEXP_TINY      = -1.0e-14;  // Threshold for Taylor expansion
  constexpr double LOG_LOG1MEXP_TINY  = -32.236191301916641;  // log(1e-14) = log(-LOG1MEXP_TINY)
  constexpr double LOG1PEXP_LOWER     = -37.0;     // Below: exp(x) alone suffices
  constexpr double LOG1PEXP_MEDIUM    = 18.0;      // Transition to log1p formulation
  constexpr double LOG1PEXP_UPPER     = 33.3;      // Transition to x + exp(-x)
  constexpr double LOG1PEXP_LARGE     = 700.0;     // Above: x alone suffices
  
  // Parameter validation bounds (strict mode)
  constexpr double STRICT_MIN_PARAM   = 1.0e-8;    // Minimum parameter value (strict)
  constexpr double STRICT_MAX_PARAM   = 1.0e8;     // Maximum parameter value (strict)
  
  // Exponent limits for safe_pow overflow detection
  constexpr double EXTREME_EXPONENT   = 1.0e10;    // Threshold for special exponent handling
  
  // Tolerance for integer detection in negative base powers
  constexpr double INTEGER_TOLERANCE  = 1.0e-12;   // Tolerance for y ≈ round(y)
  
} // namespace

/*
 * ===========================================================================
 * CORE NUMERICAL STABILITY FUNCTIONS
 * ===========================================================================
 * These functions implement numerically stable computations for logarithmic
 * operations that are prone to catastrophic cancellation or overflow.
 * Implementations follow best practices from:
 * - Mächler, M. (2012). "Accurately Computing log(1-exp(-|a|))"
 * - R Core Team. R Mathlib implementation
 */

/**
 * gkw_boundary_pdf: limiting density at the closed boundaries x = 0 and x = 1
 *
 * The GKw support is the open interval, but base R's density functions return
 * the LIMIT at the closed boundary rather than 0 -- dbeta(0, 0.5, 1) is Inf,
 * dbeta(1, 2, 1) is 2 -- and any code that plots a density across [0,1] depends
 * on it. This package returned 0 at both ends for every family.
 *
 * Substituting the same first-order forms the log chain already uses,
 *
 *   x -> 0:  log_v -> 0,  log_w -> log(beta) + alpha*log(x),  log_z -> 0
 *   x -> 1:  log_x -> 0,  log_w -> 0,  log_z -> log(lambda) + beta*log_v
 *
 * the log-density collapses to a constant plus a single power of the vanishing
 * quantity:
 *
 *   at 0:  log_const + (gamma*lambda - 1) log(beta) + (alpha*gamma*lambda - 1) log(x)
 *   at 1:  log_const + delta log(lambda)            + (beta*(delta + 1) - 1) log(v)
 *
 * so the exponent alone decides the answer: positive gives 0, negative gives
 * +Inf, and zero leaves the constant. Every nested family reaches this through
 * its own fixed parameters, and the whole rule was checked against stats::dbeta
 * at each of the ten combinations the Beta parameterisation can express.
 *
 * @param at_zero  true for the x = 0 boundary, false for x = 1
 * @param a,b,g,d,l  the five GKw parameters of the calling family
 * @param log_prob   return the log-density instead of the density
 */
inline double gkw_boundary_pdf(bool at_zero, double a, double b, double g,
                               double d, double l, bool log_prob) {
  double exponent = at_zero ? (a * g * l - 1.0) : (b * (d + 1.0) - 1.0);
  if (exponent > 0.0) return log_prob ? R_NegInf : 0.0;
  if (exponent < 0.0) return R_PosInf;

  double log_const = std::log(l) + std::log(a) + std::log(b) - R::lbeta(g, d + 1.0);
  double lp = at_zero ? (log_const + (g * l - 1.0) * std::log(b))
                      : (log_const + d * std::log(l));
  return log_prob ? lp : std::exp(lp);
}

/**
 * log1mexp: Compute log(1 - exp(u)) with enhanced numerical stability
 * 
 * For u <= 0, computes log(1 - exp(u)) using different approximations
 * depending on the magnitude of u to avoid catastrophic cancellation.
 * 
 * Method selection (Mächler 2012):
 *   u > -1e-14        : Taylor expansion log(-u) + corrections
 *   -log(2) < u <= 0  : log(-expm1(u))
 *   u <= -log(2)      : log1p(-exp(u))
 * 
 * @param u Non-positive value (u <= 0)
 * @return log(1 - exp(u)), or NaN if u > 0
 * 
 * @note Time complexity: O(1)
 * @note Relative error: < 2*EPSILON for all u <= 0
 */
inline double gkw_log1mexp(double u) {
  // Input validation: u must be non-positive
  if (u > 0.0) {
    return R_NaN;
  }
  
  // Region 1: Very small |u| - use Taylor series with correction
  //
  //   1 - exp(u) = -(u + u²/2 + u³/6 + ...) = -u * (1 + u/2 + u²/6 + ...)
  //
  // so log(1 - exp(u)) = log(-u) + log(1 + u/2 + ...) ≈ log(-u) + u/2.
  //
  // The correction is +u/2, not -u/2: the previous line of this derivation
  // read "log(1 + u/2) ≈ -u/2", which drops a sign. Since u < 0 here the two
  // differ by |u|, so the returned value was displaced by up to 1e-14 -- about
  // 1.4 ulp at this magnitude, but in the wrong direction, and it put a step at
  // the boundary with region 2 where the function should be smooth. That also
  // broke the "< 2*EPSILON" guarantee documented above.
  if (u > LOG1MEXP_TINY) {
    double neg_u = -u;
    return std::log(neg_u) + 0.5 * u;
  }
  
  // Region 2: -log(2) < u <= -1e-14 - use expm1 formulation
  // expm1(u) = exp(u) - 1, so -expm1(u) = 1 - exp(u)
  if (u > LOG1MEXP_CROSSOVER) {
    return std::log(-std::expm1(u));
  }
  
  // Region 3: u <= -log(2) - use log1p formulation
  // Most numerically stable for large |u|
  return std::log1p(-std::exp(u));
}

/*
 * ===========================================================================
 * ONE LINK OF THE LOG-SPACE CHAIN
 * ===========================================================================
 * Every family walks some part of the chain
 *
 *     v = 1 - x^alpha        w = 1 - v^beta        z = 1 - w^lambda
 *
 * and each link has the same shape: given t = log(p) and s = log(1 - p) =
 * gkw_log1mexp(t), it needs log(1 - (1 - p)^c) = log(1 - exp(c*s)). The quantile
 * and random-number routines walk the same link backwards, with c = 1/beta.
 *
 * The direct answer gkw_log1mexp(c*s) is exact while s and c*s are normal
 * doubles, and it was always used. It fails in two ways once p is tiny, where
 * s ~ -p. When p < 5e-324, s is exactly 0 and log1mexp(0) = -Inf; the former
 * chains bridged that case alone, on `s == 0.0`. But for p in [5e-324, 2.2e-308)
 * s is a subnormal with only a few significant bits, and log1mexp() takes it at
 * face value. With x = c(.01,.3,.6,.9), llbkw(c(161.8, 2, 1.5, 1), x) came back
 * 1522.8725 against a true 1523.2107 -- 0.34 nats -- and the error jumped about
 * as alpha moved, so an optimiser walking that ridge saw a jagged objective and
 * a gradient 16% off.
 *
 * Both failures have the same cure. -c*s is a product of positive numbers, so
 * its logarithm, log(c) + log(-s), is exact in log space however small the
 * product is, and log1mexp() of a tiny argument is only its logarithm:
 * log(1 - exp(u)) = log(-u) + u/2 for u > -1e-14. log(-s) itself is exact from
 * t: -log(1 - p) = p (1 + p/2 + ...), so log(-s) = t + p/2 + ..., and once s is
 * subnormal p/2 is below the last bit of t.
 *
 * The branch fires only where the direct form had lost its digits, so ordinary
 * data is bit-identical.
 */

/**
 * gkw_log_neg_log1mexp: log(-s) for s = gkw_log1mexp(t), exact even where s
 * itself is subnormal or has underflowed to 0.
 */
inline double gkw_log_neg_log1mexp(double t, double s) {
  const double DBL_MIN_NORMAL = std::numeric_limits<double>::min();
  return (s < -DBL_MIN_NORMAL) ? std::log(-s) : t;
}

/**
 * gkw_log1mexp_pow: log(1 - exp(cs)), where cs = c*s and s = gkw_log1mexp(t).
 *
 * The caller passes cs as it computed it (beta * log_v forwards, log_v / beta
 * backwards) so that the direct branch is bit-identical to the code it
 * replaces. log(c) is formed only on the bridged branch.
 */
inline double gkw_log1mexp_pow(double t, double s, double cs, double c) {
  const double DBL_MIN_NORMAL = std::numeric_limits<double>::min();
  if (s < -DBL_MIN_NORMAL && cs < -DBL_MIN_NORMAL) return gkw_log1mexp(cs);
  if (ISNAN(s) || ISNAN(cs)) return s + cs;

  // m = log(-cs), exact in log space; then the same three regions as
  // gkw_log1mexp(), reached through m instead of through cs.
  const double m = std::log(c) + gkw_log_neg_log1mexp(t, s);
  if (m < LOG_LOG1MEXP_TINY) return m - 0.5 * std::exp(m);
  return gkw_log1mexp(-std::exp(m));
}

/**
 * gkw_log_inv_link: the chain walked backwards,
 *   log(x^alpha) = log(1 - (1 - w)^(1/beta))   given log(w),
 * which is what the quantile and random-number routines of GKw, KKw and EKw
 * invert through. The former form, gkw_log1mexp(gkw_log1mexp(log_w) / beta),
 * lost the whole lower tail once w < 5e-324: qgkw(0.01, 40, 2, .05, .5, .1)
 * returned exactly 0, and rgkw(1e5, 40, 2, .05, .5, .1) drew 2,579 exact zeros
 * -- values outside the open support that llgkw() then rejects, so the
 * sampler's own output could not be fitted.
 */
inline double gkw_log_inv_link_s(double log_w, double log_1mw, double beta) {
  return gkw_log1mexp_pow(log_w, log_1mw, log_1mw / beta, 1.0 / beta);
}

// The same link when only log(w) is known. Callers that also hold log(1 - w)
// more accurately -- the upper tail, where w is near 1 and log(w) is a
// subnormal or 0 -- pass it to gkw_log_inv_link_s() instead: forming it here as
// gkw_log1mexp(log_w) would flush that tail to x = 1.
inline double gkw_log_inv_link(double log_w, double beta) {
  return gkw_log_inv_link_s(log_w, gkw_log1mexp(log_w), beta);  // log(1 - w) = beta * log(v)
}

/**
 * gkw_rbeta_log: one draw V ~ Beta(a, b) returned as V, log(V) and log(1 - V).
 *
 * R::rbeta returns V itself, and log V ~ log(U) / a for small a, so V
 * underflows with probability about (DBL_MIN * b)^a. Where that probability
 * exceeds 1e-30 (a below about 0.0975 for b = 1) the draw is built in log space
 * as V = G_a / (G_a + G_b) from Gamma variates, with
 * log G_a = log G_{a+1} + log(U) / a. The same route is taken when b < a / 2^20:
 * V then sits within about b / a of 1, where a double holds 1 - V only to
 * 1.1e-16 absolute (relative 2^-32 or worse at the mean), and R::rbeta itself
 * returns V = 1 for every draw once b / a is near 1e-16. Elsewhere it is
 * R::rbeta. Returns true when the log-space route was taken.
 */
inline bool gkw_rbeta_log(double a, double b,
                          double& V, double& log_v, double& log_1mv) {
  // log P(V < DBL_MIN) <= a * (log(DBL_MIN) + log(b)); cutoff at log(1e-30).
  // The first test skips the log for ordinary shapes: it implies the second.
  const bool v_near_one = b < a * 9.5367431640625e-07;  // b / a < 2^-20
  if (!v_near_one &&
      ((a >= 0.25 && b <= 1e150) ||
       a * (LOG_DBL_MIN + std::log(b)) < -69.07755278982137)) {
    V = R::rbeta(a, b);
    log_v = std::log(V);
    log_1mv = std::log1p(-V);
    return false;
  }

  // log G_a and log G_b; unif_rand() is in (0, 1), so log(U) is finite
  const double lga = std::log(R::rgamma(a + 1.0, 1.0)) + std::log(unif_rand()) / a;
  const double lgb = std::log(R::rgamma(b, 1.0));

  // log V = lga - log(G_a + G_b) and log(1 - V) = lgb - log(G_a + G_b), with
  // the log-sum-exp anchored on the larger term so both stay accurate.
  if (lga <= lgb) {
    const double l1p = std::log1p(std::exp(lga - lgb));
    log_v = (lga - lgb) - l1p;
    log_1mv = -l1p;
  } else {
    const double l1p = std::log1p(std::exp(lgb - lga));
    log_v = -l1p;
    log_1mv = (lgb - lga) - l1p;
  }
  V = std::exp(log_v);
  return true;
}

/**
 * gkw_log_ibeta_cf: log I_x(a, b) by the continued fraction of the incomplete
 * Beta function (modified Lentz), given log(x) and log(1 - x).
 *
 * I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) * cf(x; a, b), and the fraction
 * converges quickly for x < (a + 1) / (a + b + 2). Everything but the fraction
 * is formed on the log scale, so the result stays finite far below DBL_MIN.
 *
 * @param x Argument in (0, (a + 1) / (a + b + 2))
 * @param a,b Shape parameters (> 0)
 * @param log_prefix a log(x) + b log(1 - x) - log(a) - lbeta(a, b)
 * @return log I_x(a, b), or NaN if the fraction did not converge
 */
inline double gkw_log_ibeta_cf(double x, double a, double b, double log_prefix) {
  const double TINY = 1.0e-300;   // floor that keeps Lentz denominators nonzero
  const int MAX_ITER = 400;
  const double qab = a + b, qap = a + 1.0, qam = a - 1.0;

  double c = 1.0;
  double d = ((a - b) * x + a * ((1.0 - x) - x) + 1.0) / qap;
  if (std::fabs(d) < TINY) d = TINY;
  d = 1.0 / d;
  double h = d;

  for (int m = 1; m <= MAX_ITER; ++m) {
    const double m2 = 2.0 * m;

    // Even step of the fraction (divide before multiplying to avoid overflow for huge a, b)
    double aa = (m / (qam + m2)) * ((b - m) / (a + m2)) * x;
    d = 1.0 + aa * d;
    if (std::fabs(d) < TINY) d = TINY;
    c = 1.0 + aa / c;
    if (std::fabs(c) < TINY) c = TINY;
    d = 1.0 / d;
    h *= d * c;

    // Odd step of the fraction
    aa = -((a + m) / (a + m2)) * ((qab + m) / (qap + m2)) * x;
    d = 1.0 + aa * d;
    if (std::fabs(d) < TINY) d = TINY;
    c = 1.0 + aa / c;
    if (std::fabs(c) < TINY) c = TINY;
    d = 1.0 / d;
    const double del = d * c;
    h *= del;

    if (std::fabs(del - 1.0) < 1.0e-15) {
      // The fraction is positive in the region of convergence
      return (h > 0.0) ? log_prefix + std::log(h) : R_NaN;
    }
  }
  return R_NaN;
}

/**
 * gkw_pbeta_core: R::pbeta(x, a, b, lower_tail, log_p) with the deep tail of
 * the log scale computed by continued fraction.
 *
 * R::pbeta(log_p = TRUE) loses the result for large a and moderate b once
 * log I_x(a, b) falls below about -500: pbeta(0.92, 1e4, 31, log.p = TRUE) is
 * -651.27 against -707.854458, and at x = 0.90 it is -Inf against -920.957.
 * Below LOG_TAIL_CF the requested tail is taken from gkw_log_ibeta_cf(). With
 * one shape below 100 and the other at least 1e10, both scales use the scaled
 * Gamma limit. The log of a tail next to 1 whose complement is below DBL_MIN
 * is -exp() of that complement, where R::pbeta warns. Every other result is
 * R::pbeta unchanged.
 */
inline double gkw_pbeta_core(double x, double a, double b, bool lower_tail, bool log_p,
                             bool reflect = true) {
  // One shape below 100 and the other >= 1e10: Beta(a, b) -> Gamma(a) / b.
  // R::pbeta forms 1 - x there and loses the small side. The scaled limit
  // s = -(b + (a - 1)/2) log(1 - x) keeps the error within about 1.5e-13 (the
  // rounding of s near 1e3) for s <= 1e-7 b.
  if (x > 0.0 && x < 1.0 && std::isfinite(a) && std::isfinite(b)) {
    const double GAMMA_LIMIT_SHAPE = 1.0e10;
    if (x <= 0.5 && a < 100.0 && b >= GAMMA_LIMIT_SHAPE) {
      const double s = -(b + 0.5 * (a - 1.0)) * std::log1p(-x);
      if (std::max(a, s) <= 1.0e-7 * b) return R::pgamma(s, a, 1.0, lower_tail, log_p);
    } else if (x > 0.5 && b < 100.0 && a >= GAMMA_LIMIT_SHAPE) {
      const double s = -(a + 0.5 * (b - 1.0)) * std::log(x);
      if (std::max(b, s) <= 1.0e-7 * a) return R::pgamma(s, b, 1.0, !lower_tail, log_p);
    }
  }
  if (!log_p || !(x > 0.0 && x < 1.0) || !(a > 0.0) || !(b > 0.0) ||
      !std::isfinite(a) || !std::isfinite(b)) {
    return R::pbeta(x, a, b, lower_tail, log_p);
  }

  const double LOG_TAIL_CF = -450.0;   // results above this are left to R::pbeta
  const double LOG_PREFIX_SKIP = -400.0;

  // The upper tail of (x, a, b) is the lower tail of (1 - x, b, a)
  const double xx = lower_tail ? x : 1.0 - x;
  const double aa = lower_tail ? a : b;
  const double bb = lower_tail ? b : a;

  // TOMS-708's basym evaluates min(aa, bb) >= 100 directly in log space to full
  // double precision without underflow; R::pbeta only loses deep log tails in
  // bpser/bgrat when min(aa, bb) < 100, or when xx is subnormal.
  const double DBL_MIN_NORMAL = std::numeric_limits<double>::min();
  if (aa >= 100.0 && bb >= 100.0 && xx >= DBL_MIN_NORMAL) {
    return R::pbeta(x, a, b, lower_tail, log_p);
  }

  if (xx > 0.0 && xx < (aa + 1.0) / (aa + bb + 2.0)) {
    // Cheap screen for ordinary arguments. log(t) >= 1 - 1/t bounds
    // aa log(xx) + bb log(1 - xx) from below, and for bb >= 1 the prefix is at
    // least that sum because aa B(aa, bb) <= 1.
    const double one_m = lower_tail ? 1.0 - x : x;
    if (bb >= 1.0 && -aa * one_m / xx - bb * xx / one_m > LOG_PREFIX_SKIP) {
      return R::pbeta(x, a, b, lower_tail, log_p);
    }

    // log(xx) and log(1 - xx), each taken from x itself.
    // For large aa + bb, use R::dbeta(..., give_log = 1) (Loader's saddle-point
    // deviance bd0) so symmetric large parameters do not lose digits by
    // subtracting aa*log(xx) + bb*log(1 - xx) from lbeta(aa, bb). For moderate
    // aa + bb the direct sum avoids an extra rounding step and stays bit-exact.
    // The density is taken at (x, a, b), equal to (1 - x, b, a), so the upper
    // tail never sees a rounded 1 - x.
    const double log_xx = lower_tail ? std::log(x) : std::log1p(-x);
    const double log_1m = lower_tail ? std::log1p(-x) : std::log(x);
    double log_prefix;
    if (aa + bb > 1000.0 && xx >= DBL_MIN_NORMAL) {
      const double log_d = R::dbeta(x, a, b, /*give_log=*/1);
      log_prefix = std::isfinite(log_d)
          ? (log_xx + log_1m - std::log(aa) + log_d)
          : (aa * log_xx + bb * log_1m - std::log(aa) - R::lbeta(aa, bb));
    } else {
      log_prefix = aa * log_xx + bb * log_1m - std::log(aa) - R::lbeta(aa, bb);
    }

    // The fraction is 2F1(aa + bb, 1; aa + 1; xx) >= 1 (all terms positive),
    // so a prefix above the skip level cannot be deep tail
    if (log_prefix < LOG_PREFIX_SKIP) {
      const double log_F = gkw_log_ibeta_cf(xx, aa, bb, log_prefix);
      if (std::isfinite(log_F) && log_F < LOG_TAIL_CF) return log_F;
    }
  } else if (reflect && xx > (aa + 1.0) / (aa + bb + 2.0)) {
    // The requested tail is the large one: log(1 - S) = -S for a small tail S
    // below DBL_MIN, which R::pbeta flushes to -Inf with a warning on the way
    const double ls = gkw_pbeta_core(x, a, b, !lower_tail, true, false);
    if (ls < LOG_DBL_MIN) return -std::exp(ls);
  }
  return R::pbeta(x, a, b, lower_tail, log_p);
}

/**
 * gkw_pbeta: gkw_pbeta_core() with a NaN from R::pbeta for valid arguments
 * (bgrat fails for one shape near 1e300 and the other at most 1) rebuilt from
 * the log of the small tail, which the continued fraction still delivers.
 */
inline double gkw_pbeta(double x, double a, double b, bool lower_tail, bool log_p) {
  const double v = gkw_pbeta_core(x, a, b, lower_tail, log_p);
  if (!std::isnan(v) || !(x > 0.0 && x < 1.0) || !(a > 0.0) || !(b > 0.0) ||
      !std::isfinite(a) || !std::isfinite(b)) {
    return v;
  }
  if (!std::isfinite(a + b)) {
    // a + b overflows: a point mass at m = a / (a + b), spread ~1e-154
    const double m = 1.0 / (1.0 + b / a);
    if (x == m) return log_p ? -M_LN2 : 0.5;
    const bool below = x < m;   // the lower tail is then the empty one
    const bool empty = (lower_tail == below);
    if (log_p) return empty ? R_NegInf : 0.0;
    return empty ? 0.0 : 1.0;
  }
  for (int k = 0; k < 2; ++k) {
    const bool tail = (k == 0);   // lower first, then upper
    const double ls = gkw_pbeta_core(x, a, b, tail, true);
    if (!(ls <= -M_LN2)) continue;   // not the small tail, or NaN
    if (tail == lower_tail) return log_p ? ls : std::exp(ls);
    return log_p ? gkw_log1mexp(ls) : -std::expm1(ls);
  }
  return v;
}

/**
 * gkw_log_a_beta: log(a) + lbeta(a, b) = lgamma(a + 1) + lgamma(b) - lgamma(a + b)
 * without cancellation as a -> 0+.
 */
inline double gkw_log_a_beta(double a, double b) {
  if (a < 1.0e-5 * std::min(1.0, b)) {
    const double d1 = R::digamma(1.0) - R::digamma(b);
    const double d2 = R::trigamma(1.0) - R::trigamma(b);
    const double d3 = R::psigamma(1.0, 2) - R::psigamma(b, 2);
    return a * (d1 + a * (0.5 * d2 + (a / 6.0) * d3));
  }
  if (a < 1.0e-2 && b < 100.0) {
    return std::lgamma(a + 1.0) + std::lgamma(b) - std::lgamma(a + b);
  }
  return std::log(a) + R::lbeta(a, b);
}

/**
 * gkw_pbeta_from_log: R::pbeta(y, a, b, lower_tail, log_p) for a y known only
 * through its logarithm.
 *
 * Where y is a normal double this is R::pbeta(exp(log_y), ...) exactly. Below
 * DBL_MIN, exp(log_y) is subnormal or 0 and pbeta returns 0 -- but I_y(a, b) is
 * not small there when a is: I_y(a, b) = y^a / (a B(a, b)) (1 + O(y)), and at
 * y < 2.2e-308 the O(y) term is below the last bit. pgkw(1e-09, 40, 2, 0.05,
 * 0.5, 0.1) returned 0 against a true 0.0163855.
 */
inline double gkw_pbeta_from_log(double log_y, double a, double b,
                                 bool lower_tail, bool log_p) {
  if (!(log_y < LOG_DBL_MIN)) {
    return gkw_pbeta(std::exp(log_y), a, b, lower_tail, log_p);
  }
  // a + b overflows: a point mass at a / (a + b) >= 1/3, far above y
  if (!std::isfinite(a + b) && std::isfinite(a) && std::isfinite(b)) {
    if (lower_tail) return log_p ? R_NegInf : 0.0;
    return log_p ? 0.0 : 1.0;
  }
  // b y not negligible (b >~ 1e290): the factor (1 - y)^b matters, and the
  // Gamma limit of gkw_pbeta() holds with s = (b + (a - 1)/2) y
  if (b >= 1.0e10 && std::isfinite(b)) {
    const double s = std::exp(log_y + std::log(b + 0.5 * (a - 1.0)));
    if (s >= 1e-20 && std::max(a, s) <= 1.0e-7 * b) {
      return R::pgamma(s, a, 1.0, lower_tail, log_p);
    }
  }
  double log_F = a * log_y - gkw_log_a_beta(a, b);
  if (log_F > 0.0) log_F = 0.0;
  if (lower_tail) return log_p ? log_F : std::exp(log_F);
  return log_p ? gkw_log1mexp(log_F) : -std::expm1(log_F);
}

/**
 * gkw_log_qbeta_tiny: log(I^-1(p; a, b)) for a quantile R::qbeta() cannot hold.
 *
 * The inverse of the expansion above, log(y) = [log(F) + log(a) + log B(a,b)]/a,
 * with F the lower-tail probability recovered without subtraction. It is meant
 * for the case where R::qbeta() returned a y below DBL_MIN, including 0: with a
 * small a the quantile y = (F a B)^(1/a) underflows while the x it maps to is
 * perfectly ordinary.
 */
inline double gkw_log_qbeta_tiny(double pp, double a, double b,
                                 bool lower_tail, bool log_p) {
  double log_F;
  if (lower_tail) log_F = log_p ? pp : std::log(pp);
  else            log_F = log_p ? gkw_log1mexp(pp) : std::log1p(-pp);
  return (log_F + gkw_log_a_beta(a, b)) / a;
}

// Both shapes at least this large: Beta quantiles come from gkw_qbeta_huge_log()
const double GKW_QBETA_HUGE = 1.0e18;

/**
 * gkw_qbeta_huge_log: w = log(y / mu), mu = a / (a + b), for the root y of
 * I_y(a, b) = p when min(a, b) >= GKW_QBETA_HUGE.
 *
 * There R::pbeta returns NaN or values off by percent and R::qbeta warns or
 * returns roots off by up to 1.5%. The leading term of Temme's uniform
 * expansion, I_y(a, b) = Phi(z) with sign(z) = sign(w) and, for e = y / mu - 1,
 *   F(w) = -log1pmx(e) - (b / a) log1pmx(-(a / b) e) = z^2 / (2 a),
 * has a relative error O(1 / min(a, b)) in y, below 1e-18. F is convex on each
 * side of 0, so Newton steps on w are kept inside a bracket, with bisection.
 */
inline double gkw_qbeta_huge_log(double pp, double a, double b,
                                 bool lower_tail, bool log_p) {
  const double z = R::qnorm(pp, 0.0, 1.0, lower_tail, log_p);
  if (ISNAN(z)) return R_NaN;
  if (z == 0.0) return 0.0;
  const double r = a / b;
  const double w_max = std::log1p(b / a);            // y = 1
  if (z == R_PosInf) return w_max;
  if (z == R_NegInf) return R_NegInf;                 // y = 0
  const double c = 0.5 * (z * z) / a;
  auto F = [&](double w) {
    const double e = std::expm1(w);
    return -R::log1pmx(e) - R::log1pmx(-r * e) / r;
  };
  // F(w) >= -1 - w below 0, so w = -(c + 2) brackets the lower root
  double lo = (z < 0.0) ? -(c + 2.0) : 0.0;
  double hi = (z < 0.0) ? 0.0 : w_max;
  // Start from the two-term series e = z sqrt((1 - mu) / a) + z^2 (1 - 2 mu) / (3 a)
  const double mu = 1.0 / (1.0 + b / a), one_m_mu = 1.0 / (1.0 + r);
  double w = std::log1p(z * std::sqrt(one_m_mu / a) + (z * z) * (one_m_mu - mu) / (3.0 * a));
  for (int k = 0; k < 200; ++k) {
    if (!(w > lo && w < hi)) w = 0.5 * (lo + hi);
    const double f = F(w) - c;
    if (f == 0.0 || ISNAN(f)) break;
    // F grows away from 0 on both sides
    if ((f > 0.0) == (z > 0.0)) hi = w; else lo = w;
    const double e = std::expm1(w);
    const double dF = e * (1.0 + r) / (1.0 - r * e);  // dF/dw
    double w_new = w - f / dF;
    // Converged steps end here: w is a bracket end, so the clamp would reject it
    if (std::fabs(w_new - w) <= 4.0 * EPSILON * std::fabs(w)) { w = w_new; break; }
    if (!(w_new > lo && w_new < hi)) w_new = 0.5 * (lo + hi);
    w = w_new;
  }
  return w;
}

/**
 * gkw_qbeta_upper_half: whether the root y of I_y(a, b) = p lies above 1/2.
 *
 * Settling the side first keeps R::qbeta on the orientation whose root is at
 * most 1/2. Asked for a root next to 1 -- for a large first shape it lies
 * within about b/a of 1 -- R::qbeta(p, a, b) returns 0, NaN or an interior
 * value once a passes about 1e15.
 *
 * y > 1/2 exactly when F(y) > F(1/2), or S(y) < S(1/2) for the upper tail S.
 * Only the smaller of the two tails at 1/2 is evaluated -- the lower one when
 * a >= b, where the median is at least 1/2 -- on the log scale through
 * gkw_pbeta(): R::pbeta warns while forming the logarithm of a tail next to 1,
 * and flushes a deep one to -Inf. p is carried to that tail on the log scale.
 * At equality y = 1/2 and the lower side is reported.
 */
inline bool gkw_qbeta_upper_half(double pp, double a, double b,
                                 bool lower_tail, bool log_p) {
  if (std::min(a, b) >= GKW_QBETA_HUGE && std::isfinite(a) && std::isfinite(b)) {
    const double w = gkw_qbeta_huge_log(pp, a, b, lower_tail, log_p);
    return (1.0 / (1.0 + b / a)) * std::exp(w) > 0.5;
  }
  const bool use_lower = a >= b;                       // the smaller tail at 1/2
  const double log_half = gkw_pbeta(0.5, a, b, use_lower, true);
  // log of the requested probability, carried to the tail of log_half
  double lq;
  if (lower_tail == use_lower) lq = log_p ? pp : std::log(pp);
  else                         lq = log_p ? gkw_log1mexp(pp) : std::log1p(-pp);
  return use_lower ? (lq > log_half) : (lq < log_half);
}

/**
 * gkw_qbeta_small_root: the root r <= 1/2 of P(r) = p, P the lower or upper
 * tail of Beta(a, b), with its logarithm.
 *
 * r is R::qbeta itself. Below DBL_MIN, where R::qbeta saturates, log(r) comes
 * from the leading term (gkw_log_qbeta_tiny) and r is returned as computed.
 * The root is then checked against p on the log scale, because R::qbeta has
 * failures in both orientations: NaN for qbeta(1e-300, 1, 5.4e5,
 * lower.tail = FALSE), 7.9e-306 for a true root of 0.3 of Beta(1e5, 5) at
 * log p = -1.2e5, and in deep log tails roots that do not move with p. A root
 * whose log P misses log(p) by more than 1e-9 relative is replaced by Newton
 * steps on t = log(r), where log P(e^t) changes with slope r f(r) / P(r), up
 * for the lower tail and down for the upper; each step is kept inside a
 * bracket of the root, with bisection when it would leave it.
 */
inline double gkw_qbeta_small_root(double pp, double a, double b,
                                   bool lower_tail, bool log_p, double& log_r) {
  const double DBL_MIN_NORMAL = std::numeric_limits<double>::min();
  // Both shapes huge: R::pbeta and R::qbeta fail, and the root is closed-form
  if (std::min(a, b) >= GKW_QBETA_HUGE && std::isfinite(a) && std::isfinite(b)) {
    const double w = gkw_qbeta_huge_log(pp, a, b, lower_tail, log_p);
    const double mu = 1.0 / (1.0 + b / a);
    log_r = std::log(mu) + w;
    const double r_huge = mu * std::exp(w);
    return (r_huge >= DBL_MIN_NORMAL || ISNAN(r_huge)) ? r_huge : std::exp(log_r);
  }
  // In gkw_pbeta()'s Gamma-limit range, invert that limit instead of R::qbeta
  double r = R_NaN;
  log_r = R_NaN;
  bool from_limit = false;
  if (a < 100.0 && b >= 1.0e10 && std::isfinite(b)) {
    const double s = R::qgamma(pp, a, 1.0, lower_tail, log_p);
    if (std::max(a, s) <= 1.0e-7 * b) {
      // exact inverse of s = -(b + (a - 1)/2) log(1 - r)
      const double bb = b + 0.5 * (a - 1.0);
      r = -std::expm1(-s / bb);
      from_limit = true;
      if (r < DBL_MIN_NORMAL && s > 0.0) log_r = std::log(s) - std::log(bb);
    }
  }
  // Upper tail between e^-450 and e^-50 with a < 100 and b >= 1e4: R::qbeta's
  // probes of R::pbeta warn there (bpser does not converge), so the Newton
  // steps below solve against gkw_pbeta() instead. Deeper tails stay with
  // R::qbeta, which is the more accurate of the two there.
  const double lp_tail = log_p ? pp : std::log(pp);
  const bool skip_qbeta = !from_limit && !lower_tail && a < 100.0 && b >= 1.0e4 &&
                          lp_tail < -50.0 && lp_tail > -450.0;
  if (!(r >= 0.0) && !skip_qbeta) r = R::qbeta(pp, a, b, lower_tail, log_p);
  if (std::isnan(log_r)) {
    log_r = (r >= DBL_MIN_NORMAL) ? std::log(r)
                                  : gkw_log_qbeta_tiny(pp, a, b, lower_tail, log_p);
  }
  // p = 0 has the boundary root R::qbeta returns
  const double lp = log_p ? pp : std::log(pp);
  if (!std::isfinite(lp)) return r;

  // g(t) = +/-(log P(e^t) - log p) increases with t = log(r)
  const double sgn = lower_tail ? 1.0 : -1.0;
  auto log_P = [&](double t) { return gkw_pbeta_from_log(t, a, b, lower_tail, true); };
  // A subnormal r from R::qbeta is kept when log(r) fits p at least as well as
  // the expansion: exp() of a logarithm near -708 costs about 700 ulps
  // A subnormal r from the Gamma limit is already exact
  bool keep_r = r >= DBL_MIN_NORMAL || (from_limit && r > 0.0);
  if (!keep_r && r > 0.0 && r < DBL_MIN_NORMAL) {
    const double log_rr = std::log(r);
    if (!(std::fabs(log_P(log_rr) - lp) > std::fabs(log_P(log_r) - lp))) {
      log_r = log_rr;
      keep_r = true;
    }
  }
  // Without R::qbeta, log_r is only the leading-term estimate: always refine it
  if (!skip_qbeta && log_r <= 0.0 && std::fabs(log_P(log_r) - lp) <= 1e-9 * std::fabs(lp)) {
    return keep_r ? r : std::exp(log_r);
  }

  // Bracket [t_lo, t_hi] with g(t_lo) <= 0 <= g(t_hi)
  double t_hi = -M_LN2;
  const double g_hi = sgn * (log_P(t_hi) - lp);
  if (ISNAN(g_hi)) { log_r = R_NaN; return R_NaN; }   // no side can be told
  if (!(g_hi >= 0.0)) { log_r = t_hi; return 0.5; }
  double t = (log_r < t_hi) ? log_r : t_hi;
  // Leading-term estimate: reaches roots far beyond doubling (log r ~ -1e284
  // for a = 1e-300)
  const double t_est = gkw_log_qbeta_tiny(lp, a, b, lower_tail, true);
  // t_est is the root to within eps |t| when the next series term, (1 - b) r /
  // (a + 1) in t, is negligible: below DBL_MIN it is then the exact inverse of
  // gkw_pbeta_from_log(), and above it as well if its numerator does not cancel.
  // Newton there only adds noise (the slope can be ~1e-4).
  bool use_est = false;
  if (std::isfinite(t_est) && t_est < 0.0 &&
      std::log(std::fabs(b - 1.0)) + t_est - std::log(a + 1.0) <=
          std::log(EPSILON * std::fabs(t_est))) {
    const double lF = lower_tail ? lp : gkw_log1mexp(lp);
    const double lab = gkw_log_a_beta(a, b);
    use_est = t_est < LOG_DBL_MIN ||
              std::fabs(lF) + std::fabs(lab) <= 2.0 * std::fabs(lF + lab);
  }
  if (use_est) {
    log_r = t_est;
    return std::exp(t_est);
  }
  if (!std::isfinite(t)) t = std::min(t_est, t_hi);
  if (!std::isfinite(t)) t = t_hi;
  double t_lo = (std::isfinite(t_est) && t_est < t) ? t_est : t;
  for (int k = 0; k < 200 && sgn * (log_P(t_lo) - lp) > 0.0; ++k) {
    t_lo -= std::max(1.0, std::fabs(t_lo));
  }
  if (!(sgn * (log_P(t_lo) - lp) <= 0.0)) { log_r = R_NaN; return R_NaN; }
  if (std::isfinite(t_est) && t_est > t_lo && t_est < t_hi &&
      std::fabs(log_P(t_est) - lp) < std::fabs(log_P(t) - lp)) {
    t = t_est;
  }

  const double lbeta_ab = R::lbeta(a, b);
  // log of r f(r); below DBL_MIN, log f(r) = (a - 1) t - (b - 1) r - lbeta
  auto log_rf = [&](double u) {
    const double er = std::exp(u);
    if (er >= DBL_MIN_NORMAL) return u + R::dbeta(er, a, b, 1);
    const double b_r = (b > 1.0) ? std::exp(u + std::log(b - 1.0)) : 0.0;
    return u + (a - 1.0) * u - b_r - lbeta_ab;
  };
  for (int k = 0; k < 200; ++k) {
    const double lP = log_P(t);
    const double g = sgn * (lP - lp);
    if (g == 0.0) break;
    // A NaN tail cannot place the root: the bracket is never moved on it
    if (ISNAN(g)) { log_r = R_NaN; return R_NaN; }
    if (g < 0.0) t_lo = t; else t_hi = t;
    // dg/dt = r f(r) / P(r)
    double t_new = t - g / std::exp(log_rf(t) - lP);
    if (!(t_new > t_lo && t_new < t_hi)) t_new = 0.5 * (t_lo + t_hi);
    const bool done = std::fabs(t_new - t) <= 4.0 * EPSILON * std::fabs(t);
    t = t_new;
    if (done) break;
  }

  // t holds the root to eps |t|, that is |t| ulps of r. Without R::qbeta,
  // finish with Newton steps on r itself, kept only while they improve the fit.
  double r_out = std::exp(t);
  if (skip_qbeta && r_out >= DBL_MIN_NORMAL && r_out <= 0.5) {
    double lP = gkw_pbeta(r_out, a, b, lower_tail, true);
    for (int k = 0; k < 4 && std::isfinite(lP) && lP != lp; ++k) {
      // d log P / dr = +/- f(r) / P(r)
      const double dr = (lP - lp) * std::exp(lP - R::dbeta(r_out, a, b, 1));
      const double r_new = lower_tail ? r_out - dr : r_out + dr;
      if (!(r_new > 0.0 && r_new < 1.0)) break;
      const double lP_new = gkw_pbeta(r_new, a, b, lower_tail, true);
      if (!(std::fabs(lP_new - lp) < std::fabs(lP - lp))) break;
      r_out = r_new;
      lP = lP_new;
    }
    log_r = std::log(r_out);
    return r_out;
  }
  log_r = t;
  return r_out;
}

inline void gkw_log_qbeta_upper(double pp, double a, double b,
                                bool lower_tail, bool log_p,
                                double& log_y, double& log_1my) {
  // Upper side of 1/2: 1 - y is the root of the reflected Beta(b, a) quantile
  const double DBL_MIN_NORMAL = std::numeric_limits<double>::min();
  const double omy = gkw_qbeta_small_root(pp, b, a, !lower_tail, log_p, log_1my);
  log_y = (omy >= DBL_MIN_NORMAL) ? std::log1p(-omy) : gkw_log1mexp(log_1my);
}

/**
 * gkw_log_qbeta: log(y) and log(1 - y) for y = I^-1(p; a, b), accurate in both
 * tails.
 *
 * Above 1/2 a double holds y no more finely than 1.1e-16, so 1 - y is taken
 * straight from R::qbeta through the symmetry I_y(a, b) = 1 - I_{1-y}(b, a),
 * exactly as qbkw() already did. Without it
 * qgkw(1e-26, 2, 3, 1.5, 0.5, 1.2, lower.tail = FALSE) returned exactly 1, where
 * the true 1 - x is 6.98e-07. Whichever of y and 1 - y is small, R::qbeta
 * saturates it at about 1.1e-308, so below DBL_MIN its logarithm comes from the
 * expansion above -- on the reflected side too, where the saturated value put
 * qgkw(-750, 2, 100, 1, 0, 1, lower.tail = FALSE, log.p = TRUE) on a plateau at
 * 1 - x = 4.16e-04 against a true 2.77e-04.
 *
 * The side of 1/2 is settled by gkw_qbeta_upper_half() before any quantile is
 * computed, and either side is solved by gkw_qbeta_small_root() in the
 * orientation whose root is at most 1/2.
 */
inline void gkw_log_qbeta(double pp, double a, double b,
                          bool lower_tail, bool log_p,
                          double& log_y, double& log_1my) {
  const double DBL_MIN_NORMAL = std::numeric_limits<double>::min();
  if (gkw_qbeta_upper_half(pp, a, b, lower_tail, log_p)) {
    gkw_log_qbeta_upper(pp, a, b, lower_tail, log_p, log_y, log_1my);
  } else {
    const double y = gkw_qbeta_small_root(pp, a, b, lower_tail, log_p, log_y);
    log_1my = (y >= DBL_MIN_NORMAL) ? std::log1p(-y) : gkw_log1mexp(log_y);
  }
}

/**
 * gkw_stirlerr: the Stirling remainder lgamma(z) - [(z - 1/2) log(z) - z +
 * log(2 pi)/2], for z > 0.
 *
 * Above 15 the asymptotic series, truncated where its next term is below
 * 1e-17 (the cut-offs of R's own stirlerr); below, the defining difference,
 * whose terms are then at most about 40.
 */
inline double gkw_stirlerr(double z) {
  const double S0 = 1.0 / 12.0, S1 = 1.0 / 360.0, S2 = 1.0 / 1260.0,
               S3 = 1.0 / 1680.0, S4 = 1.0 / 1188.0;
  if (z > 15.0) {
    const double zz = z * z;
    if (z > 500.0) return (S0 - S1 / zz) / z;
    if (z > 80.0)  return (S0 - (S1 - S2 / zz) / zz) / z;
    if (z > 35.0)  return (S0 - (S1 - (S2 - S3 / zz) / zz) / zz) / z;
    return (S0 - (S1 - (S2 - (S3 - S4 / zz) / zz) / zz) / zz) / z;
  }
  return std::lgamma(z) - (z - 0.5) * std::log(z) + z - M_LN_SQRT_2PI;
}

/**
 * gkw_bd0: Loader's deviance term x log(x / M) + M - x, for x > 0 and M >= 0,
 * given log(M) and the difference x - M formed by the caller.
 *
 * Near x = M the term is of order (x - M)^2 / M and the defining sum cancels;
 * with e = (x - M) / M it is M [e log1p(e) + log1pmx(e)], where nothing does.
 * Taking x - M from the caller lets it be formed from the side of a sum that
 * holds it exactly.
 */
inline double gkw_bd0(double x, double M, double log_M, double x_minus_M) {
  if (std::fabs(x_minus_M) < 0.5 * M) {
    const double e = x_minus_M / M;
    return M * (e * std::log1p(e) + R::log1pmx(e));
  }
  return x * (std::log(x) - log_M) - x_minus_M;
}

/**
 * gkw_log_dbeta_saddle: log density of Beta(g, c) at y, from log(y) and
 * log(1 - y), in Loader's saddle-point form.
 *
 * The direct form (g - 1) log(y) + (c - 1) log(1 - y) - lbeta(g, c) adds terms
 * of size about c log(g / c) that cancel near the mode: 1.4e6 at g = 7.3e54,
 * c = 1.1e4, where their rounding alone is 3e-10. With n = g + c, M1 = n y and
 * M2 = n (1 - y), the same quantity is
 *
 *   -bd0(g, M1) - bd0(c, M2) + log(g c / n) / 2 - log(y) - log(1 - y)
 *   - log(2 pi) / 2 + stirlerr(n) - stirlerr(g) - stirlerr(c),
 *
 * whose terms stay small. g - M1 = M2 - c, and both differences are formed on
 * the side of 1/2 where y or 1 - y is the smaller quantity, so neither shape is
 * ever absorbed into n. The smaller of y and 1 - y is taken from expm1 of the
 * other's logarithm, at full relative accuracy, whenever that is a normal
 * double.
 *
 * @return the log density, or NaN where the form does not apply (n overflows,
 *         or y is 0 or 1); the caller then keeps the direct form.
 */
inline double gkw_log_dbeta_saddle(double log_y, double log_1my, double g, double c) {
  const double DBL_MIN_NORMAL = std::numeric_limits<double>::min();
  const double n = g + c;
  if (!std::isfinite(n) || !std::isfinite(log_y) || !std::isfinite(log_1my)) {
    return R_NaN;
  }
  const double log_n = std::log(n);
  double M1, M2, D;                       // D = c - M2 = M1 - g
  if (log_y > LOG1MEXP_CROSSOVER) {
    // 1 - y is the smaller quantity
    const double s = (log_y < -DBL_MIN_NORMAL) ? -std::expm1(log_y) : std::exp(log_1my);
    M2 = n * s;
    M1 = n - M2;
    D  = c - M2;
  } else {
    const double y = (log_1my < -DBL_MIN_NORMAL) ? -std::expm1(log_1my) : std::exp(log_y);
    M1 = n * y;
    M2 = n - M1;
    D  = M1 - g;
  }
  return -gkw_bd0(g, M1, log_n + log_y, -D) - gkw_bd0(c, M2, log_n + log_1my, D)
         + 0.5 * (std::log(g) + std::log(c) - log_n) - log_y - log_1my
         - M_LN_SQRT_2PI + gkw_stirlerr(n) - gkw_stirlerr(g) - gkw_stirlerr(c);
}

/**
 * gkw_log_beta_kernel: the Beta(g, c) log density at y,
 *   (g - 1) log(y) + (c - 1) log(1 - y) - lbeta(g, c),
 * from log(y), log(1 - y) and lbeta(g, c). Once |lbeta| > GKW_LBETA_SADDLE the
 * direct sum rounds to eps * |lbeta|, and the saddle-point form is used; the
 * direct sum is kept below that and wherever the saddle-point form does not apply.
 */
inline double gkw_log_beta_kernel(double log_y, double log_1my, double g, double c,
                                  double lbeta_gc) {
  if (std::fabs(lbeta_gc) > GKW_LBETA_SADDLE) {
    const double k = gkw_log_dbeta_saddle(log_y, log_1my, g, c);
    if (!ISNAN(k)) return k;
  }
  // A zero coefficient never multiplies a log that is -Inf at the boundary
  double k = -lbeta_gc;
  if (g != 1.0) k += (g - 1.0) * log_y;
  if (c != 1.0) k += (c - 1.0) * log_1my;
  return k;
}

/**
 * gkw_one_plus_t_over_1mexp: 1 + t / (1 - exp(t)) for t <= 0 without
 * cancellation near t = 0.
 *
 * Used in analytical Hessians for 1 + beta*(log_v - R) = 1 + t / (1 - exp(t))
 * with t = beta*log_v, and 1 + lambda*(log_w - W) with t = lambda*log_w.
 */
inline double gkw_one_plus_t_over_1mexp(double t) {
  if (t >= -0.25) {
    const double t2 = t * t;
    return t * (0.5 + t * (-1.0 / 12.0 + t2 * (1.0 / 720.0 + t2 * (
             -1.0 / 30240.0 + t2 * (1.0 / 1209600.0 - t2 / 47900160.0)))));
  }
  return 1.0 + t / (-std::expm1(t));
}

/**
 * gkw_phi_1m_cu_over_1m1muc: Phi(u, c) = 1 - c*u / (1 - (1 - u)^c) for
 * u = exp(log_u) in (0, 1) and c > 0, without cancellation as u -> 0 or c -> 1.
 *
 * Appears in analytical Hessians as:
 *   log(x) - P + beta*P - Q      = (log(x) / v) * Phi(x^alpha, beta)
 *   lambda*R - V + log(v) - R    = (log(v) / w) * Phi(v^beta, lambda)
 *   lambda*Q - U + (log(x) - P + beta*P - Q)
 *                                = (log(x) / v) * (1 - (beta*x^alpha / w) * Phi(v^beta, lambda))
 */
inline double gkw_phi_1m_cu_over_1m1muc(double log_u, double c, double log_1mc) {
  if (c == 1.0) return 0.0;
  const double DBL_MIN_NORMAL = std::numeric_limits<double>::min();
  // log_u == 0 or subnormal: u = 1 to double precision, but (1 - u)^c is not
  // negligible for small c, so the denominator still comes from log_1mc.
  if (log_u >= -DBL_MIN_NORMAL) return 1.0 - c / std::exp(log_1mc);

  const double u = std::exp(log_u);
  const double log_cu = std::log(c) + log_u;
  const double cu = std::exp(log_cu);

  // Small u and small c*u: exact binomial ratio S / (1 + S), where
  // 1 - (1 - u)^c = c*u*(1 + S) and a_m = a_{m-1} * (-(c - m) * u / (m + 1)).
  // Use (c - m) * u directly whenever u is normal and c is moderate to avoid
  // cu - m*u cancellation when c is close to 1 or a small integer.
  if (u < 0.1 && cu < 0.1) {
    const bool use_direct = (u >= DBL_MIN_NORMAL && c < 1.0e100);
    double term = use_direct ? (-0.5 * (c - 1.0) * u) : (-0.5 * (cu - u));
    double sum = term;
    for (int m = 2; m <= 32; ++m) {
      term *= use_direct ? (-(c - m) * u / (m + 1.0)) : (-(cu - m * u) / (m + 1.0));
      sum += term;
      if (std::fabs(term) <= 1.0e-17 * std::fabs(sum)) break;
    }
    return sum / (1.0 + sum);
  }

  // c near 1 (with u >= ~0.095): factor out eps = c - 1 to avoid cancellation.
  if (std::fabs(c - 1.0) < 0.05) {
    const double eps = c - 1.0;
    const double log_v = gkw_log1mexp(log_u);
    const double v = std::exp(log_v);
    const double z = eps * log_v;
    double expm1_minus_z;
    if (std::fabs(z) < 0.1) {
      expm1_minus_z = z * z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 +
                        z * (1.0 / 120.0 + z * (1.0 / 720.0 + z * (1.0 / 5040.0 +
                        z * (1.0 / 40320.0 + z / 362880.0)))))));
    } else {
      expm1_minus_z = std::expm1(z) - z;
    }
    const double num = -eps * (v * log_v + u) - v * expm1_minus_z;
    return num / std::exp(log_1mc);
  }

  return 1.0 - std::exp(log_cu - log_1mc);
}

/**
 * gkw_trigamma_diff: R::trigamma(a) - R::trigamma(a + s) for a > 0, s >= 0,
 * without catastrophic cancellation when a >> s.
 */
inline double gkw_trigamma_diff(double a, double s) {
  if (s == 0.0) return 0.0;
  if (s >= 1.0 && s <= 20.0 && s == std::round(s)) {
    const int k = static_cast<int>(s);
    double sum = 0.0;
    for (int j = 0; j < k; ++j) {
      const double inv = 1.0 / (a + j);
      sum += inv * inv;
    }
    return sum;
  }
  if (a >= 100.0) {
    // Factored Bernoulli asymptotic series of psi_1(a) - psi_1(a + s):
    // u^m - v^m = (u - v) * sum_{j=0}^{m-1} u^{m-1-j} v^j with zero subtraction.
    const double u = 1.0 / a;
    const double v = 1.0 / (a + s);
    // Avoid premature u * v underflow (and a + s overflow) for a, s >= 1e155
    const double ratio = (s > a) ? (1.0 / (1.0 + a / s)) : ((s / a) / (1.0 + s / a));
    const double d1 = u * ratio;
    const double u2 = u * u, uv = u * v, v2 = v * v;
    const double d2 = d1 * (u + v);
    const double d3 = d1 * (u2 + uv + v2);
    const double u4 = u2 * u2, v4 = v2 * v2;
    const double d5 = d1 * (u4 + u2 * uv + u2 * v2 + uv * v2 + v4);
    const double u6 = u4 * u2, v6 = v4 * v2;
    const double d7 = d1 * (u6 + u4 * uv + u4 * v2 + u2 * uv * v2 + u2 * v4 + uv * v4 + v6);
    const double u8 = u4 * u4, v8 = v4 * v4;
    const double d9 = d1 * (u8 + u6 * uv + u6 * v2 + u4 * uv * v2 + u4 * v4 +
                            u2 * uv * v4 + u2 * v6 + uv * v6 + v8);
    return d1 + 0.5 * d2 + (1.0 / 6.0) * d3 - (1.0 / 30.0) * d5 +
           (1.0 / 42.0) * d7 - (1.0 / 30.0) * d9;
  }
  if (a >= 1.0e-40 && s < 1.0e-4 * a) {
    const double p2 = R::psigamma(a, 2);
    const double p3 = R::psigamma(a, 3);
    const double p4 = R::psigamma(a, 4);
    const double p5 = R::psigamma(a, 5);
    return -s * (p2 + s * (0.5 * p3 + s * ((1.0 / 6.0) * p4 + (1.0 / 24.0) * s * p5)));
  }
  return R::trigamma(a) - R::trigamma(a + s);
}

/**
 * gkw_digamma_diff: R::digamma(a + s) - R::digamma(a) for a > 0, s >= 0,
 * without catastrophic cancellation when a >> s.
 */
inline double gkw_digamma_diff(double a, double s) {
  if (s == 0.0) return 0.0;
  if (s >= 1.0 && s <= 20.0 && s == std::round(s)) {
    const int k = static_cast<int>(s);
    double sum = 0.0;
    for (int j = 0; j < k; ++j) {
      sum += 1.0 / (a + j);
    }
    return sum;
  }
  if (a >= 100.0) {
    const double u = 1.0 / a;
    const double v = 1.0 / (a + s);
    const double ratio = (s > a) ? (1.0 / (1.0 + a / s)) : ((s / a) / (1.0 + s / a));
    const double d1 = u * ratio;
    const double u2 = u * u, v2 = v * v;
    const double d2 = d1 * (u + v);
    const double d4 = d2 * (u2 + v2);
    const double u4 = u2 * u2, v4 = v2 * v2;
    const double d6 = d2 * (u4 + u2 * v2 + v4);
    const double d8 = d4 * (u4 + v4);
    const double log_term = (s > a)
        ? ((std::log(s) - std::log(a)) + std::log1p(a / s))
        : std::log1p(s / a);
    return log_term + 0.5 * d1 + (1.0 / 12.0) * d2 - (1.0 / 120.0) * d4 +
           (1.0 / 252.0) * d6 - (1.0 / 240.0) * d8;
  }
  if (a >= 1.0e-40 && s < 1.0e-4 * a) {
    const double p1 = R::trigamma(a);
    const double p2 = R::psigamma(a, 2);
    const double p3 = R::psigamma(a, 3);
    const double p4 = R::psigamma(a, 4);
    return s * (p1 + s * (0.5 * p2 + s * ((1.0 / 6.0) * p3 + (1.0 / 24.0) * s * p4)));
  }
  return R::digamma(a + s) - R::digamma(a);
}

/**
 * gkw_mul_small_log: compute log_small * exp(E) without 0 * Inf = NaN
 * when log_small (a logarithm of a quantity in (0, 1]) is subnormal or 0
 * while exp(E) overflows by the reciprocal amount.
 */
inline double gkw_mul_small_log(double log_small, double log_magnitude, double E) {
  const double DBL_MIN_NORMAL = std::numeric_limits<double>::min();
  if (log_small < -DBL_MIN_NORMAL && E < 700.0) return log_small * std::exp(E);
  return -std::exp(gkw_log_neg_log1mexp(log_magnitude, log_small) + E);
}

// Below this log(w), w < 5e-18 and log(1 - w) = -w to double precision.
const double LOG_W_DEEP = -40.0;

/**
 * gkw_log_xa_over_w: log(x^alpha / w) for x^alpha = 1 - (1 - w)^c, c = 1/beta.
 *
 * The plain difference log(x^alpha) - log(w) loses |log(w)| * eps, which the
 * scores then multiply by log(x^alpha). For w below exp(LOG_W_DEEP) the ratio is
 * c * (1 - exp(-y)) / y with y = c * w, so neither large logarithm enters.
 */
inline double gkw_log_xa_over_w(double log_w, double log_x_a, double c) {
  if (log_w >= LOG_W_DEEP) return log_x_a - log_w;
  const double log_c = std::log(c);
  const double y = std::exp(log_c + log_w);
  if (y < 1.0e-8) return log_c - 0.5 * y;
  return log_c + std::log(-std::expm1(-y) / y);
}

/**
 * gkw_warning: raise an R warning without leaking the caller's C++ state.
 *
 * Rcpp::warning() is a bare Rf_warning(). When the warning is turned into an
 * error (options(warn = 2)) or caught by tryCatch(warning = ), R leaves through
 * a longjmp, which skips every C++ destructor on the way out: the Armadillo copy
 * of the data and the Rcpp handles protecting the inputs were never released.
 * Twenty calls of grbkw() on 2e6 observations under
 * tryCatch(warning = function(w) NULL) grew the process by 308 MB.
 *
 * Calling base::warning() through Rcpp::Function evaluates it under
 * R_UnwindProtect: a longjmp is caught, rethrown as a C++ exception that unwinds
 * the stack normally, and resumed by the generated wrapper once every frame has
 * been cleaned up. The message and the call it names -- the exported R function
 * -- are unchanged.
 */
template <typename... Args>
inline void gkw_warning(const char* fmt, Args&&... args) {
  const std::string msg = tfm::format(fmt, std::forward<Args>(args)...);
  Rcpp::Function warning_fn = Rcpp::Environment::base_env()["warning"];
  warning_fn(msg);
}

/**
 * log1pexp: Compute log(1 + exp(x)) with protection against overflow
 * 
 * Handles various regimes of x with appropriate approximations to maintain
 * numerical stability across the entire real line.
 * 
 * Method selection:
 *   x > 700     : x (overflow protection)
 *   x > 33.3    : x + exp(-x) (asymptotic expansion)
 *   x > 18      : x + log1p(exp(-x)) (better for moderate x)
 *   x > -37     : log1p(exp(x)) (standard range)
 *   x > -700    : exp(x) (exp(x) << 1)
 *   x <= -700   : 0 (complete underflow)
 * 
 * @param x Input value (unrestricted)
 * @return log(1 + exp(x)) calculated with numerical stability
 * 
 * @note Time complexity: O(1)
 * @note Relative error: < 2*EPSILON for all x
 */
inline double gkw_log1pexp(double x) {
  // Region 1: Very large x - asymptotic to x
  if (x > LOG1PEXP_LARGE) {
    return x;
  }
  
  // Region 2: Large x - first-order correction
  if (x > LOG1PEXP_UPPER) {
    return x + std::exp(-x);
  }
  
  // Region 3: Moderately large x - use log1p with negative exponent
  if (x > LOG1PEXP_MEDIUM) {
    return x + std::log1p(std::exp(-x));
  }
  
  // Region 4: Standard range - direct log1p
  if (x > LOG1PEXP_LOWER) {
    return std::log1p(std::exp(x));
  }
  
  // Region 5: Large negative x - exp(x) dominates
  if (x > -LOG1PEXP_LARGE) {
    return std::exp(x);
  }
  
  // Region 6: Extreme negative x - complete underflow
  return 0.0;
}

/**
 * safe_log: Compute log(x) with comprehensive error handling
 * 
 * @param x Input value
 * @return log(x), -Inf for x=0, NaN for x<0, or scaled result for tiny x
 * 
 * @note Handles underflow gracefully for very small positive x
 * @note Time complexity: O(1)
 */
inline double safe_log(double x) {
  // Handle invalid inputs
  if (x < 0.0) {
    return R_NaN;
  }
  
  if (x == 0.0) {
    return R_NegInf;
  }
  
  // Handle potential underflow with scaled computation.
  // For x = ε * DBL_MIN_SAFE with ε small,
  // log(x) = log(ε) + log(DBL_MIN_SAFE) = log(ε) + LOG_DBL_MIN_SAFE.
  // The scaling constant must be the logarithm of the divisor used just below.
  if (x < DBL_MIN_SAFE) {
    return LOG_DBL_MIN_SAFE + std::log(x / DBL_MIN_SAFE);
  }
  
  return std::log(x);
}

/**
 * safe_exp: Compute exp(x) with protection against overflow/underflow
 * 
 * @param x Input value
 * @return exp(x), +Inf for overflow, 0 below the smallest subnormal
 *
 * @note Results below DBL_MIN are returned as subnormals (gradual underflow)
 * @note Time complexity: O(1)
 */
inline double safe_exp(double x) {
  // Handle overflow
  if (x > LOG_DBL_MAX_EXACT) {
    return R_PosInf;
  }

  // Below log(4.94e-324 / 2) = -745.13 the result rounds to exactly 0
  if (x < -745.2) {
    return 0.0;
  }

  // std::exp underflows gradually, so [4.94e-324, DBL_MIN) comes out subnormal
  return std::exp(x);
}

/**
 * safe_pow: Compute x^y with robust error handling and numerical stability
 * 
 * Handles special cases comprehensively:
 * - x = 0: Returns 0 (y>0), 1 (y=0), +Inf (y<0)
 * - x = 1 or y = 0: Returns 1
 * - y = 1: Returns x
 * - x < 0: Requires y to be effectively integer; handles sign correctly
 * - Extreme exponents: Prevents overflow/underflow with early detection
 * 
 * For positive x, uses logarithmic transformation: x^y = exp(y * log(x)).
 * This is what allows the overflow and underflow of an extreme exponent to be
 * detected before it happens, which is the reason the routine exists.
 *
 * It is NOT more accurate than std::pow, and this note used to claim it was.
 * exp(y*log(x)) carries a relative error of roughly |y*log(x)| * EPSILON, while
 * std::pow on a conforming libm is very nearly correctly rounded. Measured
 * against a 60-digit reference:
 *
 *     x     y      exp(y*log x)     std::pow
 *     10    100    1.11e-14         0
 *     10    300    9.00e-14         0
 *     2     1000   6.85e-14         0
 *
 * Callers that do not need the overflow interception should prefer std::pow.
 * 
 * @param x Base value
 * @param y Exponent value
 * @return x^y calculated with numerical stability and comprehensive edge case handling
 * 
 * @note Time complexity: O(1)
 * @note For x < 0, y must satisfy |y - round(y)| < INTEGER_TOLERANCE
 */
inline double safe_pow(double x, double y) {
  // Handle NaN propagation
  if (std::isnan(x) || std::isnan(y)) {
    return R_NaN;
  }
  
  // ===== Handle x = 0 cases =====
  if (x == 0.0) {
    if (y > 0.0)  return 0.0;        // 0^positive = 0
    if (y == 0.0) return 1.0;        // 0^0 = 1 (standard convention in probability)
    return R_PosInf;                  // 0^negative = +Inf
  }
  
  // ===== Trivial cases =====
  if (x == 1.0 || y == 0.0) return 1.0;  // 1^y = 1, x^0 = 1
  if (y == 1.0) return x;                // x^1 = x
  
  // ===== Handle negative base =====
  if (x < 0.0) {
    // Check if y is effectively an integer
    double y_rounded = std::round(y);
    if (std::abs(y - y_rounded) > INTEGER_TOLERANCE) {
      return R_NaN;  // Non-integer power of negative number is undefined in reals
    }
    
    // y is integer - compute |x|^|y| then apply sign.
    //
    // Parity comes from fmod rather than a cast to int. static_cast<int> is
    // undefined behaviour once |y_rounded| exceeds INT_MAX, which UBSan flags,
    // and clamping to int would also answer the parity question wrongly: an odd
    // integer between INT_MAX and 2^53 is exactly representable as a double.
    // fmod is correct at every magnitude -- above 2^53 every double is even,
    // and fmod says so.
    bool y_is_odd = (std::fmod(std::abs(y_rounded), 2.0) == 1.0);
    double abs_x = -x;  // x is negative, so -x is positive
    
    // Compute |x|^y directly using signed y so overflow/underflow checks
    // apply to the actual exponent rather than |y|.
    double log_abs_x = std::log(abs_x);
    double log_result = y * log_abs_x;
    
    // Check for overflow/underflow
    if (log_result > LOG_DBL_MAX_EXACT) {
      return y_is_odd ? R_NegInf : R_PosInf;
    }
    double abs_result = safe_exp(log_result);
    
    return y_is_odd ? -abs_result : abs_result;
  }
  
  // ===== Positive base: use logarithmic transformation =====
  
  // For extreme exponents, check bounds before computation
  if (std::abs(y) > EXTREME_EXPONENT) {
    double log_x = std::log(x);
    double log_result = y * log_x;
    
    // Early overflow/underflow detection
    if (log_result > LOG_DBL_MAX_EXACT) {
      return R_PosInf;
    }
    if (log_result < LOG_DBL_MIN) {
      return 0.0;
    }
    
    return std::exp(log_result);
  }
  
  // Standard case: compute via logarithm for better stability
  double log_x = std::log(x);
  double log_result = y * log_x;
  
  // Use safe_exp for final result
  return safe_exp(log_result);
}

/*
 * ===========================================================================
 * VECTORIZED NUMERICAL STABILITY FUNCTIONS
 * ===========================================================================
 * Element-wise operations on Armadillo vectors with optimized implementation.
 * These functions maintain numerical stability while leveraging SIMD when possible.
 */

/**
 * vec_log1mexp: Vectorized log(1 - exp(u)) computation
 * 
 * @param u Vector of non-positive values
 * @return Vector of log(1 - exp(u)) values
 * 
 * @note Time complexity: O(n)
 * @note Memory complexity: O(n)
 */
inline arma::vec vec_log1mexp(const arma::vec& u) {
  const size_t n = u.n_elem;
  arma::vec result(n);
  
  // Element-wise processing for maximum numerical reliability
  // Each element may fall in different numerical regime
  for (size_t i = 0; i < n; ++i) {
    result(i) = gkw_log1mexp(u(i));
  }
  
  return result;
}

/**
 * vec_log1pexp: Vectorized log(1 + exp(x)) computation
 * 
 * @param x Vector of input values
 * @return Vector of log(1 + exp(x)) values
 * 
 * @note Time complexity: O(n)
 * @note Memory complexity: O(n)
 */
inline arma::vec vec_log1pexp(const arma::vec& x) {
  const size_t n = x.n_elem;
  arma::vec result(n);
  
  for (size_t i = 0; i < n; ++i) {
    result(i) = gkw_log1pexp(x(i));
  }
  
  return result;
}

/**
 * vec_safe_log: Vectorized safe logarithm computation
 * 
 * @param x Vector of input values
 * @return Vector of safe_log(x) values
 * 
 * @note Time complexity: O(n)
 * @note Memory complexity: O(n)
 */
inline arma::vec vec_safe_log(const arma::vec& x) {
  const size_t n = x.n_elem;
  arma::vec result(n);
  
  for (size_t i = 0; i < n; ++i) {
    result(i) = safe_log(x(i));
  }
  
  return result;
}

/**
 * vec_safe_exp: Vectorized safe exponential computation
 * 
 * @param x Vector of input values
 * @return Vector of safe_exp(x) values
 * 
 * @note Time complexity: O(n)
 * @note Memory complexity: O(n)
 */
inline arma::vec vec_safe_exp(const arma::vec& x) {
  const size_t n = x.n_elem;
  arma::vec result(n);
  
  for (size_t i = 0; i < n; ++i) {
    result(i) = safe_exp(x(i));
  }
  
  return result;
}

/**
 * vec_safe_pow: Vectorized safe power computation (scalar exponent)
 * 
 * @param x Vector of base values
 * @param y Scalar exponent value
 * @return Vector of x[i]^y values
 * 
 * @note Time complexity: O(n)
 * @note Memory complexity: O(n)
 * @note Optimized for case where y is constant across all elements
 */
inline arma::vec vec_safe_pow(const arma::vec& x, double y) {
  const size_t n = x.n_elem;
  arma::vec result(n);
  
  // Optimize for common trivial cases (vectorizable)
  if (y == 0.0) {
    result.ones();
    return result;
  }
  
  if (y == 1.0) {
    return x;
  }

  if (n == 0) {
    return result;
  }

  // Fast SIMD path: y > 0, all x positive — typical distribution case (data in (0,1)).
  // arma::exp(y*arma::log(x)) is fully auto-vectorizable; the branch-heavy scalar loop below is not.
  if (y > 0.0 && y < EXTREME_EXPONENT && x.min() > 0.0) {
    return arma::exp(y * arma::log(x));
  }

  // Check if y is effectively an integer (for negative base handling)
  double y_rounded = std::round(y);
  bool y_is_integer = (std::abs(y - y_rounded) <= INTEGER_TOLERANCE);
  // Parity from fmod, matching safe_pow above. The former guard avoided the
  // undefined cast but answered the parity question wrongly in the process: it
  // reported "even" for every |y| above INT_MAX, and an odd integer between
  // INT_MAX and 2^53 is exactly representable as a double.
  bool y_is_odd = y_is_integer && (std::fmod(std::abs(y_rounded), 2.0) == 1.0);
  
  // Element-wise computation with shared exponent logic
  for (size_t i = 0; i < n; ++i) {
    double xi = x(i);
    
    // Handle NaN
    if (std::isnan(xi)) {
      result(i) = R_NaN;
      continue;
    }
    
    // Handle xi = 0
    if (xi == 0.0) {
      if (y > 0.0) {
        result(i) = 0.0;
      } else if (y == 0.0) {
        result(i) = 1.0;
      } else {
        result(i) = R_PosInf;
      }
      continue;
    }
    
    // Handle xi = 1
    if (xi == 1.0) {
      result(i) = 1.0;
      continue;
    }
    
    // Handle negative base
    if (xi < 0.0) {
      if (!y_is_integer) {
        result(i) = R_NaN;
      } else {
        double abs_xi = -xi;
        double log_abs_xi = std::log(abs_xi);
        double log_result = y * log_abs_xi;
        
        if (log_result > LOG_DBL_MAX_EXACT) {
          result(i) = y_is_odd ? R_NegInf : R_PosInf;
        } else {
          double abs_result = safe_exp(log_result);
          result(i) = y_is_odd ? -abs_result : abs_result;
        }
      }
      continue;
    }
    
    // Positive base: logarithmic computation
    double log_xi = std::log(xi);
    double log_result = y * log_xi;
    result(i) = safe_exp(log_result);
  }
  
  return result;
}

/**
 * vec_safe_pow: Vectorized safe power computation (vector exponents)
 * 
 * @param x Vector of base values
 * @param y Vector of exponent values (must match size of x)
 * @return Vector of x[i]^y[i] values
 * 
 * @note Time complexity: O(n)
 * @note Memory complexity: O(n)
 */
inline arma::vec vec_safe_pow(const arma::vec& x, const arma::vec& y) {
  const size_t n = x.n_elem;
  
  // Input validation
  if (y.n_elem != n) {
    Rcpp::stop("vec_safe_pow: vectors must have same length (x: %d, y: %d)", n, y.n_elem);
  }
  
  arma::vec result(n);
  
  // Element-wise computation
  for (size_t i = 0; i < n; ++i) {
    result(i) = safe_pow(x(i), y(i));
  }
  
  return result;
}

/*
 * ===========================================================================
 * PARAMETER VALIDATION FUNCTIONS
 * ===========================================================================
 * These functions verify that distribution parameters satisfy required
 * constraints. Each distribution family has specific requirements.
 * 
 * The 'strict' parameter enables additional bounds checking to prevent
 * numerical instabilities that can arise from extreme parameter values.
 */

/**
 * check_pars: Validate parameters for Generalized Kumaraswamy (GKw) distribution
 * 
 * Parameter constraints:
 *   alpha > 0   (shape parameter)
 *   beta > 0    (shape parameter)
 *   gamma > 0   (shape parameter)
 *   delta >= 0  (shape parameter, allows zero)
 *   lambda > 0  (shape parameter)
 * 
 * Strict mode additionally enforces:
 *   All parameters in [1e-8, 1e8] to prevent numerical issues
 * 
 * @param alpha Shape parameter (must be > 0)
 * @param beta Shape parameter (must be > 0)
 * @param gamma Shape parameter (must be > 0)
 * @param delta Shape parameter (must be >= 0)
 * @param lambda Shape parameter (must be > 0)
 * @param strict Enable strict bounds checking
 * @return true if parameters are valid, false otherwise
 */
inline bool check_pars(double alpha,
                       double beta,
                       double gamma,
                       double delta,
                       double lambda,
                       bool strict = false) {
  // Check for NaN values
  if (std::isnan(alpha) || std::isnan(beta) || std::isnan(gamma) ||
      std::isnan(delta) || std::isnan(lambda)) {
    return false;
  }
  
  // Check for Inf values
  if (std::isinf(alpha) || std::isinf(beta) || std::isinf(gamma) ||
      std::isinf(delta) || std::isinf(lambda)) {
    return false;
  }
  
  // Basic parameter constraints
  if (alpha <= 0.0 || beta <= 0.0 || gamma <= 0.0 || delta < 0.0 || lambda <= 0.0) {
    return false;
  }
  
  // Strict bounds for numerical stability
  if (strict) {
    if (alpha < STRICT_MIN_PARAM || beta < STRICT_MIN_PARAM || 
        gamma < STRICT_MIN_PARAM || lambda < STRICT_MIN_PARAM) {
      return false;
    }
    
    if (alpha > STRICT_MAX_PARAM || beta > STRICT_MAX_PARAM || 
        gamma > STRICT_MAX_PARAM || delta > STRICT_MAX_PARAM || 
        lambda > STRICT_MAX_PARAM) {
      return false;
    }
    
    // Delta can be zero, but if non-zero must satisfy bounds
    if (delta > 0.0 && delta < STRICT_MIN_PARAM) {
      return false;
    }
  }
  
  return true;
}

/**
 * check_pars_vec: Vectorized parameter validation for GKw distribution
 * 
 * Validates all combinations of parameter values using R-style recycling.
 * If vectors have different lengths, shorter ones are recycled.
 * 
 * @param alpha Vector of alpha values
 * @param beta Vector of beta values
 * @param gamma Vector of gamma values
 * @param delta Vector of delta values
 * @param lambda Vector of lambda values
 * @param strict Enable strict bounds checking
 * @return Vector of boolean values (0/1) indicating parameter validity
 * 
 * @note Return type is arma::uvec for compatibility with Armadillo indexing
 */
inline arma::uvec check_pars_vec(const arma::vec& alpha,
                                 const arma::vec& beta,
                                 const arma::vec& gamma,
                                 const arma::vec& delta,
                                 const arma::vec& lambda,
                                 bool strict = false) {
  if (alpha.n_elem == 0 || beta.n_elem == 0 || gamma.n_elem == 0 ||
      delta.n_elem == 0 || lambda.n_elem == 0) {
    return arma::uvec();
  }

  // Find maximum length for recycling
  size_t n = std::max({alpha.n_elem, beta.n_elem, gamma.n_elem,
                      delta.n_elem, lambda.n_elem});
  
  arma::uvec valid(n);
  
  // Check each combination with proper recycling
  for (size_t i = 0; i < n; ++i) {
    double a = alpha(i % alpha.n_elem);
    double b = beta(i % beta.n_elem);
    double g = gamma(i % gamma.n_elem);
    double d = delta(i % delta.n_elem);
    double l = lambda(i % lambda.n_elem);
    
    valid(i) = check_pars(a, b, g, d, l, strict) ? 1 : 0;
  }
  
  return valid;
}

/**
 * check_kkw_pars: Validate parameters for Kw-Kumaraswamy (kkw) distribution
 * 
 * kkw is GKw with gamma = 1: kkw(α, β, δ, λ) = GKw(α, β, 1, δ, λ)
 * 
 * Parameter constraints:
 *   alpha > 0
 *   beta > 0
 *   delta >= 0
 *   lambda > 0
 * 
 * @param alpha Shape parameter (must be > 0)
 * @param beta Shape parameter (must be > 0)
 * @param delta Shape parameter (must be >= 0)
 * @param lambda Shape parameter (must be > 0)
 * @param strict Enable strict bounds checking
 * @return true if parameters are valid, false otherwise
 */
inline bool check_kkw_pars(double alpha,
                           double beta,
                           double delta,
                           double lambda,
                           bool strict = false) {
  // Check for NaN/Inf
  if (std::isnan(alpha) || std::isnan(beta) || std::isnan(delta) || std::isnan(lambda)) {
    return false;
  }
  if (std::isinf(alpha) || std::isinf(beta) || std::isinf(delta) || std::isinf(lambda)) {
    return false;
  }
  
  // Basic constraints
  if (alpha <= 0.0 || beta <= 0.0 || delta < 0.0 || lambda <= 0.0) {
    return false;
  }
  
  // Strict bounds
  if (strict) {
    if (alpha < STRICT_MIN_PARAM || beta < STRICT_MIN_PARAM || lambda < STRICT_MIN_PARAM) {
      return false;
    }
    if (alpha > STRICT_MAX_PARAM || beta > STRICT_MAX_PARAM || 
        delta > STRICT_MAX_PARAM || lambda > STRICT_MAX_PARAM) {
      return false;
    }
    if (delta > 0.0 && delta < STRICT_MIN_PARAM) {
      return false;
    }
  }
  
  return true;
}

/**
 * check_bkw_pars: Validate parameters for Beta-Kumaraswamy (BKw) distribution
 * 
 * BKw is GKw with lambda = 1: BKw(α, β, γ, δ) = GKw(α, β, γ, δ, 1)
 * 
 * Parameter constraints:
 *   alpha > 0
 *   beta > 0
 *   gamma > 0
 *   delta >= 0
 * 
 * @param alpha Shape parameter (must be > 0)
 * @param beta Shape parameter (must be > 0)
 * @param gamma Shape parameter (must be > 0)
 * @param delta Shape parameter (must be >= 0)
 * @param strict Enable strict bounds checking
 * @return true if parameters are valid, false otherwise
 */
inline bool check_bkw_pars(double alpha,
                           double beta,
                           double gamma,
                           double delta,
                           bool strict = false) {
  // Check for NaN/Inf
  if (std::isnan(alpha) || std::isnan(beta) || std::isnan(gamma) || std::isnan(delta)) {
    return false;
  }
  if (std::isinf(alpha) || std::isinf(beta) || std::isinf(gamma) || std::isinf(delta)) {
    return false;
  }
  
  // Basic constraints
  if (alpha <= 0.0 || beta <= 0.0 || gamma <= 0.0 || delta < 0.0) {
    return false;
  }
  
  // Strict bounds
  if (strict) {
    if (alpha < STRICT_MIN_PARAM || beta < STRICT_MIN_PARAM || gamma < STRICT_MIN_PARAM) {
      return false;
    }
    if (alpha > STRICT_MAX_PARAM || beta > STRICT_MAX_PARAM || 
        gamma > STRICT_MAX_PARAM || delta > STRICT_MAX_PARAM) {
      return false;
    }
    if (delta > 0.0 && delta < STRICT_MIN_PARAM) {
      return false;
    }
  }
  
  return true;
}

/**
 * check_ekw_pars: Validate parameters for Exponentiated-Kumaraswamy (EKw) distribution
 * 
 * EKw is GKw with gamma = 1, delta = 0: EKw(α, β, λ) = GKw(α, β, 1, 0, λ)
 * 
 * Parameter constraints:
 *   alpha > 0
 *   beta > 0
 *   lambda > 0
 * 
 * @param alpha Shape parameter (must be > 0)
 * @param beta Shape parameter (must be > 0)
 * @param lambda Shape parameter (must be > 0)
 * @param strict Enable strict bounds checking
 * @return true if parameters are valid, false otherwise
 */
inline bool check_ekw_pars(double alpha, double beta, double lambda, bool strict = false) {
  // Check for NaN/Inf
  if (std::isnan(alpha) || std::isnan(beta) || std::isnan(lambda)) {
    return false;
  }
  if (std::isinf(alpha) || std::isinf(beta) || std::isinf(lambda)) {
    return false;
  }
  
  // Basic constraints
  if (alpha <= 0.0 || beta <= 0.0 || lambda <= 0.0) {
    return false;
  }
  
  // Strict bounds
  if (strict) {
    if (alpha < STRICT_MIN_PARAM || beta < STRICT_MIN_PARAM || lambda < STRICT_MIN_PARAM) {
      return false;
    }
    if (alpha > STRICT_MAX_PARAM || beta > STRICT_MAX_PARAM || lambda > STRICT_MAX_PARAM) {
      return false;
    }
  }
  
  return true;
}

/**
 * check_bp_pars: Validate parameters for Beta-Power (BP) distribution
 * 
 * BP is GKw with alpha = beta = 1: BP(γ, δ, λ) = GKw(1, 1, γ, δ, λ)
 * 
 * Parameter constraints:
 *   gamma > 0
 *   delta >= 0
 *   lambda > 0
 * 
 * @param gamma Shape parameter (must be > 0)
 * @param delta Shape parameter (must be >= 0)
 * @param lambda Shape parameter (must be > 0)
 * @param strict Enable strict bounds checking
 * @return true if parameters are valid, false otherwise
 */
inline bool check_bp_pars(double gamma, double delta, double lambda, bool strict = false) {
  // Check for NaN/Inf
  if (std::isnan(gamma) || std::isnan(delta) || std::isnan(lambda)) {
    return false;
  }
  if (std::isinf(gamma) || std::isinf(delta) || std::isinf(lambda)) {
    return false;
  }
  
  // Basic constraints
  if (gamma <= 0.0 || delta < 0.0 || lambda <= 0.0) {
    return false;
  }
  
  // Strict bounds
  if (strict) {
    if (gamma < STRICT_MIN_PARAM || lambda < STRICT_MIN_PARAM) {
      return false;
    }
    if (gamma > STRICT_MAX_PARAM || delta > STRICT_MAX_PARAM || lambda > STRICT_MAX_PARAM) {
      return false;
    }
    if (delta > 0.0 && delta < STRICT_MIN_PARAM) {
      return false;
    }
  }
  
  return true;
}

/**
 * check_kw_pars: Validate parameters for Kumaraswamy (Kw) distribution
 * 
 * Kw is GKw with gamma = 1, delta = 0, lambda = 1: Kw(α, β) = GKw(α, β, 1, 0, 1)
 * 
 * Parameter constraints:
 *   alpha > 0
 *   beta > 0
 * 
 * @param alpha Shape parameter (must be > 0)
 * @param beta Shape parameter (must be > 0)
 * @param strict Enable strict bounds checking
 * @return true if parameters are valid, false otherwise
 */
inline bool check_kw_pars(double alpha, double beta, bool strict = false) {
  // Check for NaN/Inf
  if (std::isnan(alpha) || std::isnan(beta)) {
    return false;
  }
  if (std::isinf(alpha) || std::isinf(beta)) {
    return false;
  }
  
  // Basic constraints
  if (alpha <= 0.0 || beta <= 0.0) {
    return false;
  }
  
  // Strict bounds
  if (strict) {
    if (alpha < STRICT_MIN_PARAM || beta < STRICT_MIN_PARAM) {
      return false;
    }
    if (alpha > STRICT_MAX_PARAM || beta > STRICT_MAX_PARAM) {
      return false;
    }
  }
  
  return true;
}

/**
 * check_beta_pars: Validate parameters for Beta distribution
 * 
 * Parameter constraints:
 *   gamma > 0  (shape1)
 *   delta >= 0 (shape2 is delta + 1, consistent with GKw)
 * 
 * @param gamma Shape parameter 1 (must be > 0)
 * @param delta Shape parameter 2 minus 1 (must be >= 0)
 * @param strict Enable strict bounds checking
 * @return true if parameters are valid, false otherwise
 */
inline bool check_beta_pars(double gamma, double delta, bool strict = false) {
  // Check for NaN/Inf
  if (std::isnan(gamma) || std::isnan(delta)) {
    return false;
  }
  if (std::isinf(gamma) || std::isinf(delta)) {
    return false;
  }
  
  // The Beta sub-family is Beta(gamma, delta + 1), so the second shape
  // parameter is delta + 1 and delta = 0 is the legitimate Beta(gamma, 1)
  // boundary, not an invalid value. This matches every other validator in
  // this file and the delta >= 0 support of the GKw family itself.
  if (gamma <= 0.0 || delta < 0.0) {
    return false;
  }
  
  // Strict bounds
  if (strict) {
    // delta = 0 stays valid in strict mode; only a tiny positive delta is out
    if (gamma < STRICT_MIN_PARAM || (delta > 0.0 && delta < STRICT_MIN_PARAM)) {
      return false;
    }
    if (gamma > STRICT_MAX_PARAM || delta > STRICT_MAX_PARAM) {
      return false;
    }
  }
  
  return true;
}


/*
 * ===========================================================================
 * LARGE u = -alpha*log(x): CANCELLATION-FREE LOG-DENSITY AND DERIVATIVES
 * ===========================================================================
 * With phi(u) = -log(1 - exp(-u)), A = phi(u), B = beta*A, V = phi(B) =
 * -log(w), W = lambda*V and Z = phi(W), the log-density holds
 * log(beta) - u + V, which is O(1) but is a sum of terms of size u. It equals
 * h(log B) - c(u), with c(u) = log(A) + u and h(t) = t - log(1 - exp(-e^t)).
 * The scores and Hessian in log(alpha), log(beta), log(lambda) follow the
 * recursion lambda -> beta -> alpha over the stages u and B.
 */

// e^z / 2 for z < -37, the first term of the series of c and h below; 0 once
// it underflows (skipping the slow subnormal range of exp())
inline double gkw_half_exp(double z) { return z > -700.0 ? 0.5 * std::exp(z) : 0.0; }

// log(beta) - u + V for u > 1, from log(v) = -A and log(w) = -V of the chain;
// c(u) and h(log B) are O(1) and switch to their series below e^-37
inline double gkw_ratio_term(double u, double log_beta, double log_v,
                             double log_w) {
  const double c = u > 37.0 ? gkw_half_exp(-u) : std::log(-log_v) + u;
  const double t = log_beta - u + c;           // log(B)
  const double h = t < -37.0 ? gkw_half_exp(t) : t - log_w;
  return h - c;
}

// Arguments outside this range are handled through their logarithm
inline bool gkw_in_range(double u) { return u > 1e-290 && u < 650.0; }

/*
 * Derivative factors of one application of phi at u, on the log scale
 * (u d/du):  q = u / (e^u - 1),  s = u + q - 1,  rho = q / phi(u),
 * e = rho - s,  d = (1 + s)(1 - q),  m = d - rho*e.
 * The differences e and m cancel for large u and use their expansions.
 */
struct GkwPhi {
  double value, log_value;     // phi(u); its logarithm where computed
  double q, s, rho, e, d, m;

  // u and log(u); the logarithm is used when u is out of range
  GkwPhi(double u, double log_u) : log_value(NA_REAL) {
    if (gkw_in_range(u)) {
      double small = std::exp(-u), complement;  // e^-u, 1 - e^-u
      if (u > M_LN2) {
        complement = 1.0 - small;
        value = -std::log1p(-small);
      } else {
        complement = -std::expm1(-u);
        small = 1.0 - complement;
        value = -std::log(complement);
      }
      finish(u, small, complement);
    } else if (log_u < 0.0) {                   // u -> 0: phi = -log(u)
      value = -log_u + 0.5 * u;
      q = 1.0 - 0.5 * u;
      s = d = 0.5 * u;
      rho = e = q / value;
      m = d - rho * e;
    } else {                                    // u -> Inf: phi = e^-u
      value = std::exp(-u);
      q = u < 1e300 ? u * value : 0.0;
      s = u - 1.0 + q;
      rho = d = u;
      e = 1.0;
      m = 0.0;
      log_value = -u;
    }
  }

  // In-range u with e^-u, 1 - e^-u and phi(u) already known
  GkwPhi(double u, double small, double complement, double phi)
    : value(phi), log_value(NA_REAL) {
    finish(u, small, complement);
  }

private:
  void finish(double u, double small, double complement) {
    q = u * small / complement;
    double one_q;                               // 1 - q
    if (u < 0.3) {
      // Series of s = u/2 + u^2/12 - ..., where u + q - 1 cancels
      const double z = u * u;
      s = u * (0.5 + u * (1.0 / 12.0 - z * (1.0 / 720.0 - z * (1.0 / 30240.0 -
        z * (1.0 / 1209600.0 - z / 47900160.0)))));
      one_q = u - s;
    } else {
      one_q = 1.0 - q;
      s = u - one_q;
    }
    rho = q / value;
    d = (1.0 + s) * one_q;
    if (u > 36.0) {
      // rho and s are both close to u here
      e = one_q + 0.5 * u * small;
      m = 0.5 * u * small * (1.0 - u);
      log_value = -u + 0.5 * small;
    } else {
      e = rho - s;
      m = d - rho * e;
    }
  }
};

/*
 * Factors of the stages u = -alpha*log(x) and B = beta*phi(u):
 *   g_alpha = e(u) - rho(u) g_beta,  g_beta = rho(B) L - s(B),
 * with c_a = d log V / d log(alpha) = rho(u) rho(B). In the far case
 * (B < e^-800) only V = u - log(beta) is resolved: rho_x then holds the
 * product rho(u) rho(B) = u / V, and g_alpha = 1 - rho_x L.
 */
struct GkwStages {
  bool far, linear;             // far case; e^-B, w, B known (lambda = 1 use)
  double rho_x, e_x, m_x;       // stage u
  double rho_B, s_B, e_B, d_B;  // stage B
  double c_a;                   // d log V / d log(alpha)
  double q_B = 1.0;             // q(B); 1 in the far case
  double r = 0.0, w = 0.0, B = 0.0;  // e^-B = v^beta, w = 1 - e^-B, B

  // Any u > 1, from log(u) (read only when u >= 650) and log(beta)
  GkwStages(double u, double log_u, double log_beta)
    : far(false), linear(false), m_x(0.0), s_B(0.0), d_B(0.0) {
    if (u > 1e4 && log_beta < u - 800.0) {
      // B < e^-800: V = -log(B) = u - log(beta), also when u overflows
      far = true;
      rho_x = 1.0 / (1.0 - log_beta / u);       // rho(u) rho(B) = u / V
      rho_B = e_B = 1.0 / (u - log_beta);
      e_x = 1.0;
      c_a = rho_x;
      return;
    }
    GkwPhi first(u, log_u);
    const double A = first.value;
    double B_ = std::exp(log_beta) * A, log_B = 0.0;
    if (!gkw_in_range(A) || !gkw_in_range(B_)) {
      log_B = log_beta + (ISNAN(first.log_value) ? std::log(A) : first.log_value);
      B_ = std::exp(log_B);
    }
    GkwPhi second(B_, log_B);
    set(first, second);
  }

  // 1 < u < 700 and B = -log_v_beta in (1e-300, 700): the stages reuse
  // log(v), log(v^beta) and log(w) of the chain (see gkw_chain_usable())
  GkwStages(double u, double log_v, double log_v_beta, double log_w)
    : far(false), linear(true) {
    const double p = std::exp(-u);
    B = -log_v_beta;
    if (B > M_LN2) {
      r = std::exp(log_v_beta);
      w = 1.0 - r;
    } else {
      w = -std::expm1(log_v_beta);
      r = 1.0 - w;
    }
    set(GkwPhi(u, p, 1.0 - p, -log_v), GkwPhi(B, r, w, -log_w));
  }

private:
  void set(const GkwPhi& first, const GkwPhi& second) {
    rho_x = first.rho;
    e_x = first.e;
    m_x = first.m;
    rho_B = second.rho;
    s_B = second.s;
    e_B = second.e;
    d_B = second.d;
    c_a = rho_x * rho_B;
    q_B = second.q;
  }
};

// The chain-based GkwStages applies: every linear quantity is a normal double
inline bool gkw_chain_usable(double u, double log_v_beta) {
  return u < 700.0 && log_v_beta < -1e-300 && log_v_beta > -700.0;
}

/*
 * Score and Hessian of one log-density for u = -alpha*log(x) > 1, in
 * (alpha, beta, lambda) on the log scale, with
 *   L = gamma W - delta q(W),  k = -gamma W - delta q(W) s(W),  kL = k + L,
 *   g_lambda = 1 - L,  c = (c_a, c_b, 1) = d log W / d log(alpha, beta, lambda).
 * The diagonals are returned as h_ii - g_i (theta_i^2 times the natural-scale
 * second derivative) in forms where terms of size W do not cancel.
 * Cross terms: d2 / dlog(gamma) dlog(theta) = -gamma W c,
 *              d2 / dlog(delta) dlog(theta) = delta q(W) c.
 */
struct GkwLargeU {
  double g_a, g_b, g_l;                       // theta * d log f / d theta
  double h_ab = 0.0, h_al = 0.0, h_bl = 0.0;  // off-diagonals, log scale
  double n_aa = 0.0, n_bb = 0.0, n_ll = 0.0;  // h_ii - g_i
  double c_a, c_b;                            // d log W / d log(alpha, beta)
  double W, q_W = 0.0;                        // W and q(W)

  // log(alpha) and log(x) give log(u) only when u >= 650; q(W) is formed when
  // delta != 0 or for the Hessian (delta cross terms)
  GkwLargeU(double u, double log_alpha, double log_x, double beta,
            double log_beta, double lambda, double log_lambda, double log_v,
            double log_v_beta, double log_w, double gamma, double delta,
            bool hessian) {
    const GkwStages st = gkw_chain_usable(u, log_v_beta)
      ? GkwStages(u, log_v, log_v_beta, log_w)
      : GkwStages(u, gkw_in_range(u) ? 0.0 : log_alpha + std::log(-log_x),
                  log_beta);

    // W = lambda V with V = -log(w), through log(V) when w rounds to 1
    const double DBL_MIN_NORMAL = std::numeric_limits<double>::min();
    const bool direct = log_w < -DBL_MIN_NORMAL;
    W = direct ? -lambda * log_w :
      std::exp(log_lambda + gkw_log_neg_log1mexp(log_v_beta, log_w));

    double dq = 0.0, dqs = 0.0;
    if (delta != 0.0 || hessian) {
      double s_W;
      if (lambda == 1.0 && st.linear) {
        const GkwPhi outer(W, st.w, st.r, st.B);  // e^-V = w, phi(V) = B
        q_W = outer.q;
        s_W = outer.s;
      } else {
        const GkwPhi outer(W, gkw_in_range(W) ? 0.0 : log_lambda +
                           gkw_log_neg_log1mexp(log_v_beta, log_w));
        q_W = outer.q;
        s_W = outer.s;
      }
      dq = delta * q_W;
      dqs = dq == 0.0 ? 0.0 : dq * s_W;
    }
    const double gW = gamma * W;
    const double L = gW - dq;

    c_a = st.c_a;
    c_b = -st.rho_B;
    g_l = 1.0 - L;
    g_b = st.rho_B * L - st.s_B;
    g_a = st.far ? 1.0 - c_a * L : st.e_x - st.rho_x * g_b;
    if (!hessian) return;

    const double k_l = -gW - dqs;
    const double kL = -dq - dqs;                // k_l + L, free of W
    // k_l rho_B^2 + rho_B e_B L - d_B with s_B = rho_B - e_B: nonpositive
    // terms, accurate also when exponentially small
    const double h_bb = -gW * st.rho_B * st.s_B -
      st.rho_B * (st.rho_B * dqs + st.e_B * dq) - st.d_B;
    h_al = k_l * c_a;
    h_bl = k_l * c_b;
    // h_bb - g_b without its B-sized terms: s - d = q(1 + s) - 1, which keeps
    // its accuracy for large B; s - d itself is the better form for small B
    const double s_m_d = st.q_B > 0.5 ? st.s_B - st.d_B :
      st.q_B * (1.0 + st.s_B) - 1.0;
    n_bb = -gW * st.rho_B * (1.0 + st.s_B) - st.rho_B * (st.rho_B * dqs) +
      st.rho_B * dq * (1.0 - st.e_B) + s_m_d;
    n_ll = kL - 1.0;
    if (st.far) {
      h_ab = -c_a * st.rho_B * kL;
      n_aa = c_a * c_a * kL - 1.0;
      return;
    }
    h_ab = -st.rho_x * h_bb;
    // The factor of L in h_aa - g_a is 1 - e_x - rho_x s_B, zero at beta = 1;
    // it equals u Phi(e^-u, beta) / (1 - e^-u), which has no cancellation
    const double C = u / -std::expm1(-u) *
      gkw_phi_1m_cu_over_1m1muc(-u, beta, log_w);
    // c_a (L C + c_a kL) with C + c_a = 1 - e_x + rho_x e_B, so that the
    // B-sized parts of delta q(W) (C + c_a) do not cancel
    n_aa = -(st.m_x + st.e_x) - st.rho_x * st.s_B * (1.0 - st.e_x) -
      st.rho_x * st.rho_x * st.d_B +
      c_a * ((gW == 0.0 ? 0.0 : gW * C) -
             dq * (1.0 - st.e_x + st.rho_x * st.e_B) -
             (dqs == 0.0 ? 0.0 : c_a * dqs));
  }
};

#endif // GKWDIST_UTILS_H
