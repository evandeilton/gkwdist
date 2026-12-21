// fisher.cpp
// Expected Fisher Information matrices for the Generalized Kumaraswamy (GKw)
// distribution family and all six nested sub-families.
// Author: Lopes, J. E.
//
// Exact O(1) closed forms for Beta, Kw, and Mc across their entire valid
// parameter spaces (including beta in (0, 2] for Kw and delta in [0, 1] for Mc).
// Quantile-space log-chain score outer-product quadrature
//   I_1(theta) = integral_0^1 s(theta; Q(u)) s(theta; Q(u))^T du
// using progressive nested tanh-sinh quadrature with a heapless adaptive GK15
// fallback for EKw, BKw, KKw, and GKw (exact symmetry and PSD by construction).

// [[Rcpp::plugins(cpp11)]]
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <cmath>
#include <algorithm>
#include <limits>
#include "utils.h"

namespace {

// ---------------------------------------------------------------------------
// High-precision zeta(k) - 1 constants for k = 2..14 (17-digit IEEE-754)
// Used for removable-singularity series in fikw() at beta = 1, beta = 2,
// and beta -> 0+.
// ---------------------------------------------------------------------------
constexpr double ZETA_M1[13] = {
  0.644934066848226436,   // zeta(2)  - 1
  0.202056903159594285,   // zeta(3)  - 1
  0.082323233711138192,   // zeta(4)  - 1
  0.036927755143369926,   // zeta(5)  - 1
  0.017343061984449140,   // zeta(6)  - 1
  0.008349277381922827,   // zeta(7)  - 1
  0.004077356197944340,   // zeta(8)  - 1
  0.002008392826082214,   // zeta(9)  - 1
  0.000994575127818085,   // zeta(10) - 1
  0.000494188604119465,   // zeta(11) - 1
  0.000246086553308048,   // zeta(12) - 1
  0.000122713347578489,   // zeta(13) - 1
  0.000061248135058705    // zeta(14) - 1
};

// ---------------------------------------------------------------------------
// Gauss-Kronrod 7-15 abscissae and weights on [-1, 1] (symmetric: 0 and +x_k)
// All 15 Kronrod weights are strictly positive, preserving PSD under outer
// product accumulation.
// ---------------------------------------------------------------------------
constexpr double GK15_X[8] = {
  0.000000000000000000000000000000000e+00,
  0.207784955007898467600689403773245e+00,
  0.405845151377397166906606412076961e+00,
  0.586087235467691130294144838258730e+00,
  0.741531185599394439863864773280788e+00,
  0.864864423359769072789712788640926e+00,
  0.949107912342758524526189684047851e+00,
  0.991455371120812639206854697526329e+00
};

constexpr double GK15_WK[8] = {
  0.209482141084727828012999174891714e+00,
  0.204432940075298892414161999234649e+00,
  0.190350578064785409913256402421014e+00,
  0.169004726639267902826583426598550e+00,
  0.140653259715525918745189590510238e+00,
  0.104790010322250183839876322541518e+00,
  0.063092092629978553290700663189204e+00,
  0.022935322010529224963732008058970e+00
};

// Gauss 7-point weights correspond to even indices (0, 2, 4, 6) of GK15_X
constexpr double GK15_WG[4] = {
  0.417959183673469387755102040816327e+00,
  0.381830050505118944950369775488975e+00,
  0.279705391489276667901467771423780e+00,
  0.129484966168869693270611432679082e+00
};

// Build a p x p NaN matrix for invalid inputs
inline Rcpp::NumericMatrix nan_matrix(int p) {
  Rcpp::NumericMatrix M(p, p);
  std::fill(M.begin(), M.end(), R_NaN);
  return M;
}

// Validate sample size n (positive finite scalar)
inline bool valid_n(double n) {
  return std::isfinite(n) && n > 0.0;
}

// Fill a symmetric Rcpp::NumericMatrix from a packed upper-triangle array
// (row-major: index(i, j) for 0 <= i <= j < P) scaled by n.
template <int P>
inline Rcpp::NumericMatrix pack_to_matrix(const double (&U)[P * (P + 1) / 2],
                                          double n,
                                          const char* fn_name) {
  Rcpp::NumericMatrix M(P, P);
  int idx = 0;
  for (int i = 0; i < P; ++i) {
    for (int j = i; j < P; ++j, ++idx) {
      const double val = n * U[idx];
      if (!std::isfinite(val)) {
        gkw_warning("Non-finite entries in %s", fn_name);
        return nan_matrix(P);
      }
      M(i, j) = val;
      M(j, i) = val;
    }
  }
  return M;
}

// Map t in [-T_MAX, T_MAX] to (log_u, log_1mu, weight_base = du/dt)
// under the double-exponential (tanh-sinh) transform:
//   psi = (pi/2) * sinh(t),  u = 1 / (1 + exp(-2*psi))
// Both log(u) and log(1 - u) are evaluated directly without 1 - u cancellation.
inline void tanh_sinh_map(double t, double& log_u, double& log_1mu,
                          double& w_base) {
  constexpr double HALF_PI = 1.57079632679489661923;
  constexpr double PI_VAL  = 3.14159265358979323846;
  const double psi = HALF_PI * std::sinh(t);
  const double two_psi = 2.0 * psi;
  log_u   = -gkw_log1pexp(-two_psi);
  log_1mu = -gkw_log1pexp(two_psi);
  const double ap = std::fabs(psi);
  const double log_2ch = ap + (ap < 37.0 ? std::log1p(std::exp(-2.0 * ap)) : 0.0);
  w_base = std::exp(std::log(PI_VAL * std::cosh(t)) - 2.0 * log_2ch);
}

// Evaluate score_fn(log_u, log_1mu, t <= 0, s) at t and accumulate
// wt * s * s^T into the packed upper-triangle accumulator acc.
template <int P, typename ScoreFn>
inline bool eval_and_accum(const ScoreFn& score_fn, double t, double scale_w,
                           double (&acc)[P * (P + 1) / 2]) {
  double log_u, log_1mu, w_base;
  tanh_sinh_map(t, log_u, log_1mu, w_base);
  const double wt = scale_w * w_base;
  if (wt == 0.0) return true;

  double s[P];
  if (!score_fn(log_u, log_1mu, t <= 0.0, s)) {
    return false;
  }
  int idx = 0;
  for (int i = 0; i < P; ++i) {
    const double wsi = wt * s[i];
    for (int j = i; j < P; ++j, ++idx) {
      acc[idx] += wsi * s[j];
    }
  }
  return true;
}

// Compute diagonal index in packed upper triangle of P x P matrix
template <int P>
inline int diag_idx(int i) {
  return i * P - (i * (i - 1)) / 2;
}

// Normalized max relative difference between two packed Fisher matrices
template <int P>
inline double fisher_rel_diff(const double (&A)[P * (P + 1) / 2],
                              const double (&B)[P * (P + 1) / 2],
                              const double (&ref)[P * (P + 1) / 2]) {
  double max_err = 0.0;
  int idx = 0;
  for (int i = 0; i < P; ++i) {
    const double rii = ref[diag_idx<P>(i)];
    for (int j = i; j < P; ++j, ++idx) {
      const double rjj = ref[diag_idx<P>(j)];
      const double scale = std::sqrt(std::max(0.0, rii * rjj));
      const double diff = std::fabs(A[idx] - B[idx]);
      const double rel = (scale > 0.0) ? (diff / scale) : diff;
      if (rel > max_err) max_err = rel;
    }
  }
  return max_err;
}

// Heapless adaptive Gauss-Kronrod 7-15 fallback in t-space on [-T_MAX, T_MAX].
// Triggered only when progressive tanh-sinh (level 6) has not met rtol.
template <int P, typename ScoreFn>
inline bool gk15_fallback(const ScoreFn& score_fn, double t_max, double rtol,
                          double (&out)[P * (P + 1) / 2]) {
  constexpr int M = P * (P + 1) / 2;
  constexpr int MAX_STACK = 128;
  constexpr int MAX_EVALS = 4095;

  struct Interval {
    double a;
    double b;
    double K[M];
    double err;
  };

  auto eval_interval = [&](double a, double b, double (&K)[M],
                           double (&G)[M]) -> bool {
    std::fill(K, K + M, 0.0);
    std::fill(G, G + M, 0.0);
    const double mid = 0.5 * (a + b);
    const double half = 0.5 * (b - a);

    // Center node (index 0, present in both Kronrod and Gauss)
    {
      double log_u, log_1mu, w_base;
      tanh_sinh_map(mid, log_u, log_1mu, w_base);
      double s[P];
      if (!score_fn(log_u, log_1mu, mid <= 0.0, s)) return false;
      const double wk = half * GK15_WK[0] * w_base;
      const double wg = half * GK15_WG[0] * w_base;
      int idx = 0;
      for (int i = 0; i < P; ++i) {
        for (int j = i; j < P; ++j, ++idx) {
          const double prod = s[i] * s[j];
          K[idx] += wk * prod;
          G[idx] += wg * prod;
        }
      }
    }

    // Symmetric pairs k = 1..7
    for (int k = 1; k < 8; ++k) {
      const double dx = half * GK15_X[k];
      const double ts[2] = {mid - dx, mid + dx};
      const bool in_gauss = (k % 2 == 0);
      const double wk_base = half * GK15_WK[k];
      const double wg_base = in_gauss ? (half * GK15_WG[k / 2]) : 0.0;
      for (int side = 0; side < 2; ++side) {
        double log_u, log_1mu, w_base;
        tanh_sinh_map(ts[side], log_u, log_1mu, w_base);
        double s[P];
        if (!score_fn(log_u, log_1mu, ts[side] <= 0.0, s)) return false;
        const double wk = wk_base * w_base;
        const double wg = wg_base * w_base;
        int idx = 0;
        for (int i = 0; i < P; ++i) {
          for (int j = i; j < P; ++j, ++idx) {
            const double prod = s[i] * s[j];
            K[idx] += wk * prod;
            if (in_gauss) G[idx] += wg * prod;
          }
        }
      }
    }
    return true;
  };

  Interval stack[MAX_STACK];
  int n_int = 0;
  int evals = 0;
  double total[M];
  std::fill(total, total + M, 0.0);

  // Split [-t_max, t_max] into 2 initial halves [-t_max, 0] and [0, t_max]
  const double init_a[2] = {-t_max, 0.0};
  const double init_b[2] = {0.0, t_max};
  double init_G[2][M];

  for (int s = 0; s < 2; ++s) {
    stack[n_int].a = init_a[s];
    stack[n_int].b = init_b[s];
    if (!eval_interval(init_a[s], init_b[s], stack[n_int].K, init_G[s])) {
      return false;
    }
    evals += 15;
    for (int m = 0; m < M; ++m) total[m] += stack[n_int].K[m];
    ++n_int;
  }

  for (int s = 0; s < n_int; ++s) {
    stack[s].err = fisher_rel_diff<P>(stack[s].K, init_G[s], total);
  }

  while (evals + 30 <= MAX_EVALS && n_int + 1 < MAX_STACK) {
    // Check interrupt periodically
    if ((evals % 60) < 30) Rcpp::checkUserInterrupt();

    // Find subinterval with largest error and sum total error
    int worst = 0;
    double sum_err = 0.0;
    for (int s = 0; s < n_int; ++s) {
      sum_err += stack[s].err;
      if (stack[s].err > stack[worst].err) worst = s;
    }
    if (sum_err <= rtol) break;

    const double a = stack[worst].a;
    const double b = stack[worst].b;
    const double mid = 0.5 * (a + b);
    if (mid <= a || mid >= b) {
      stack[worst].err = 0.0;
      continue;
    }

    Interval left, right;
    left.a = a;
    left.b = mid;
    right.a = mid;
    right.b = b;
    double Gl[M], Gr[M];
    if (!eval_interval(left.a, left.b, left.K, Gl)) return false;
    if (!eval_interval(right.a, right.b, right.K, Gr)) return false;
    evals += 30;

    for (int m = 0; m < M; ++m) {
      total[m] += (left.K[m] + right.K[m]) - stack[worst].K[m];
    }

    left.err  = fisher_rel_diff<P>(left.K, Gl, total);
    right.err = fisher_rel_diff<P>(right.K, Gr, total);

    stack[worst] = left;
    stack[n_int++] = right;
  }

  // Re-sum directly from the final positive-weighted subintervals to eliminate
  // incremental subtraction drift and guarantee exact PSD.
  std::fill(out, out + M, 0.0);
  double final_err = 0.0;
  for (int s = 0; s < n_int; ++s) {
    for (int m = 0; m < M; ++m) out[m] += stack[s].K[m];
    final_err += stack[s].err;
  }
  // The evaluation or interval budget ran out before the tolerance was met
  if (final_err > rtol) {
    gkw_warning("Fisher information quadrature did not reach its tolerance "
                "(estimated relative error %.1e)", final_err);
  }
  return true;
}

// Primary progressive nested tanh-sinh quadrature on [-T_MAX, T_MAX], widened
// where its ends still carry mass, with adaptive GK15 fallback if level 6 has
// not converged to rtol.
template <int P, typename ScoreFn>
inline bool gkw_quad_fisher(const ScoreFn& score_fn,
                            double (&out)[P * (P + 1) / 2]) {
  constexpr int M = P * (P + 1) / 2;
  constexpr double T_MAX = 3.6;
  constexpr double RTOL  = 1.0e-10;
  constexpr int MAX_LEVEL = 6;  // h = 0.5 -> 0.015625 (up to 461 nodes)

  double raw[M];
  double prev[M];
  double cur[M];
  std::fill(raw, raw + M, 0.0);
  std::fill(prev, prev + M, 0.0);

  // Level 1: h = 0.5, k = 0, +-1, ..., +-7
  double h = 0.5;
  if (!eval_and_accum<P>(score_fn, 0.0, 1.0, raw)) return false;
  const int k_max_1 = static_cast<int>(std::floor(T_MAX / h));
  for (int k = 1; k <= k_max_1; ++k) {
    const double t = k * h;
    if (!eval_and_accum<P>(score_fn, -t, 1.0, raw)) return false;
    if (!eval_and_accum<P>(score_fn, +t, 1.0, raw)) return false;
  }

  // [-T_MAX, T_MAX] reaches u = 1.7e-25 from either end. Where a diagonal
  // entry still has mass there (tiny beta or lambda puts it near u = beta^lambda),
  // the window widens in steps of h up to T_LIMIT, u = 1e-275, the last t whose
  // weight is a normal double.
  constexpr double T_LIMIT = 6.0;
  auto end_heavy = [&](double t) -> int {   // 1 heavy, 0 light, -1 failure
    double log_u, log_1mu, w_base, s[P];
    int heavy = 0;
    for (int side = 0; side < 2; ++side) {
      const double ts = side ? t : -t;
      tanh_sinh_map(ts, log_u, log_1mu, w_base);
      if (w_base == 0.0) continue;
      if (!score_fn(log_u, log_1mu, ts <= 0.0, s)) return -1;
      for (int i = 0; i < P; ++i) {
        if (h * w_base * s[i] * s[i] > RTOL * h * raw[diag_idx<P>(i)]) heavy = 1;
      }
    }
    return heavy;
  };
  double t_max = k_max_1 * h;
  for (int heavy = end_heavy(t_max); heavy != 0; heavy = end_heavy(t_max)) {
    if (heavy < 0) return false;
    if (t_max + h > T_LIMIT) {
      gkw_warning("Fisher information quadrature: the integrand still carries "
                  "mass at u = 1e-275, which is left out");
      break;
    }
    t_max += h;
    if (!eval_and_accum<P>(score_fn, -t_max, 1.0, raw)) return false;
    if (!eval_and_accum<P>(score_fn, +t_max, 1.0, raw)) return false;
  }
  // Unwidened, the later levels keep their nodes out to T_MAX itself
  if (t_max < T_MAX) t_max = T_MAX;
  for (int m = 0; m < M; ++m) prev[m] = h * raw[m];

  // Progressive halving: evaluate only new odd-index nodes at each level
  bool converged = false;
  for (int level = 2; level <= MAX_LEVEL; ++level) {
    h *= 0.5;
    if (level >= 5) Rcpp::checkUserInterrupt();

    const int k_max = static_cast<int>(std::floor(t_max / h));
    for (int k = 1; k <= k_max; k += 2) {
      const double t = k * h;
      if (!eval_and_accum<P>(score_fn, -t, 1.0, raw)) return false;
      if (!eval_and_accum<P>(score_fn, +t, 1.0, raw)) return false;
    }

    for (int m = 0; m < M; ++m) cur[m] = h * raw[m];

    if (level >= 3) {
      const double rel_err = fisher_rel_diff<P>(cur, prev, cur);
      if (rel_err < RTOL) {
        converged = true;
        break;
      }
    }
    for (int m = 0; m < M; ++m) prev[m] = cur[m];
  }

  if (converged) {
    for (int m = 0; m < M; ++m) out[m] = cur[m];
    return true;
  }

  // Fallback to adaptive GK15 in t-space for sharp interior spikes
  return gk15_fallback<P>(score_fn, t_max, RTOL, out);
}

// ---------------------------------------------------------------------------
// Closed-form Kumaraswamy Fisher core (used directly by fikw)
// ---------------------------------------------------------------------------
inline void kw_fisher_core(double alpha, double beta,
                           double& I_aa, double& I_ab, double& I_bb) {
  // I_bb = 1 / beta^2
  I_bb = 1.0 / (beta * beta);

  // I_ab = -(1 / alpha) * (psi(beta + 1) - psi(2)) / (beta - 1)
  double ratio_ab;
  if (std::fabs(beta - 1.0) < 0.05) {
    const double eps = beta - 1.0;
    // sum_{k=0}^{11} (-1)^k * (zeta(k + 2) - 1) * eps^k (Horner)
    double p = -ZETA_M1[11];
    for (int k = 10; k >= 0; --k) {
      const double term = (k % 2 == 0) ? ZETA_M1[k] : -ZETA_M1[k];
      p = p * eps + term;
    }
    ratio_ab = p;
  } else if (beta > 1.0) {
    ratio_ab = gkw_digamma_diff(2.0, beta - 1.0) / (beta - 1.0);
  } else {
    ratio_ab = gkw_digamma_diff(beta + 1.0, 1.0 - beta) / (1.0 - beta);
  }
  I_ab = -ratio_ab / alpha;

  // I_aa = (1 / alpha^2) * c_aa(beta)
  double c_aa;
  if (std::fabs(beta - 2.0) < 0.05) {
    const double eps = beta - 2.0;
    // P(eps) = (psi(2 + eps) - psi(2)) / eps
    double p = -ZETA_M1[11];
    for (int k = 10; k >= 0; --k) {
      const double term = (k % 2 == 0) ? ZETA_M1[k] : -ZETA_M1[k];
      p = p * eps + term;
    }
    // S(eps) = sum_{k=0}^{11} (-1)^k * (k + 2) * (zeta(k + 3) - 1) * eps^k
    double s = -13.0 * ZETA_M1[12];
    for (int k = 10; k >= 0; --k) {
      const double coeff = static_cast<double>(k + 2) * ZETA_M1[k + 1];
      const double term = (k % 2 == 0) ? coeff : -coeff;
      s = s * eps + term;
    }
    c_aa = 1.0 + beta * (eps * p * p + s);
  } else if (beta >= 2.05) {
    const double d0 = gkw_digamma_diff(2.0, beta - 2.0);
    const double t0 = gkw_trigamma_diff(2.0, beta - 2.0);
    c_aa = 1.0 + (beta / (beta - 2.0)) * (d0 * d0 + t0);
  } else if (beta < 0.05) {
    // Shifted cancellation-free series for beta -> 0+:
    // d0 = psi(1 + beta) - psi(1) = sum_{k=1}^{12} (-1)^{k+1} zeta(k + 1) beta^k
    // t0 = psi_1(1) - psi_1(1 + beta) = sum_{k=1}^{12} (-1)^{k+1} (k+1) zeta(k + 2) beta^k
    double d_sum = -(1.0 + ZETA_M1[11]);
    double t_sum = -13.0 * (1.0 + ZETA_M1[12]);
    for (int k = 11; k >= 1; --k) {
      const double zk1 = 1.0 + ZETA_M1[k - 1];
      const double zk2 = 1.0 + ZETA_M1[k];
      const double dt = (k % 2 == 1) ? zk1 : -zk1;
      const double tt = (k % 2 == 1) ? (static_cast<double>(k + 1) * zk2)
                                     : (-static_cast<double>(k + 1) * zk2);
      d_sum = d_sum * beta + dt;
      t_sum = t_sum * beta + tt;
    }
    const double d0 = beta * d_sum;
    const double t0 = beta * t_sum;
    c_aa = (-2.0 * d0 + beta * (1.0 + d0 * d0 - 2.0 * d0 + t0)) / (beta - 2.0);
  } else {
    // 0.05 <= beta <= 1.95: shifted pole-free identity via d1 = psi(1+beta)-psi(1)
    const double d1 = gkw_digamma_diff(1.0, beta);
    const double t1 = gkw_trigamma_diff(1.0, beta);
    c_aa = (-2.0 * d1 + beta * (1.0 + d1 * d1 - 2.0 * d1 + t1)) / (beta - 2.0);
  }

  I_aa = c_aa / (alpha * alpha);
}

// ---------------------------------------------------------------------------
// Closed-form McDonald Fisher core (used directly by fimc)
// ---------------------------------------------------------------------------
inline void mc_fisher_core(double gamma, double delta, double lambda,
                           double (&U)[6]) {
  const double dp1 = delta + 1.0;
  const double a   = gamma + 1.0;

  // (gamma, delta) Beta block
  const double I_gg = gkw_trigamma_diff(gamma, dp1);
  const double I_gd = -R::trigamma(gamma + dp1);
  const double I_dd = gkw_trigamma_diff(dp1, gamma);

  // I_gl = (psi(gamma + delta + 1) - psi(gamma)) / lambda
  const double I_gl = gkw_digamma_diff(gamma, dp1) / lambda;

  // I_dl = -(gamma / lambda) * (psi(gamma + 1 + delta) - psi(gamma + 1)) / delta
  double I_dl;
  if (a >= 1.0e6) {
    // Asymptotic divided difference; the Taylor branch below would need
    // psi''(a) and higher, which underflow for very large a.
    const double r  = delta / a;
    const double ad = a + delta;
    const double ratio_dl = ((r > 0.0) ? (std::log1p(r) / r) : 1.0) / a +
      (0.5 + (1.0 / a + 1.0 / ad) / 12.0) / a / ad;
    I_dl = -(gamma * ratio_dl) / lambda;
  } else if (delta < 1.0e-4 * a) {
    const double p1 = R::trigamma(a);
    const double p2 = R::psigamma(a, 2);
    const double p3 = R::psigamma(a, 3);
    const double p4 = R::psigamma(a, 4);
    const double ratio_dl = p1 + delta * (0.5 * p2 + delta * ((1.0 / 6.0) * p3 +
                            (1.0 / 24.0) * delta * p4));
    I_dl = -(gamma * ratio_dl) / lambda;
  } else {
    const double gd = gkw_digamma_diff(a, delta);
    const double num = (delta >= gamma)
      ? (gamma * (gd / delta))
      : ((gamma / delta) * gd);
    I_dl = -num / lambda;
  }

  // I_ll = (1 / lambda^2) * c_ll(gamma, delta)
  double c_ll;
  if (gamma >= 1.0e100) {
    // Asymptotic expansion avoids gamma * (gamma + delta) overflow and
    // simultaneous t0 / D^2 underflow for gamma >= sqrt(DBL_MAX).
    // Error is O(delta*(delta + 1)/gamma) <= 1e-64 for delta <= 1e18; for
    // delta > 1e18, d0 = log1p(delta/gamma) + O(1/gamma) and the trigamma
    // term equals 1 + O(1e-18).
    if (delta <= 1.0e18) {
      c_ll = 1.0 + delta;
    } else {
      const double r = delta / gamma;
      const double l = std::log1p(r);
      const double term = (r > 1.0)
        ? (gamma * ((1.0 / r + 1.0) * l) * l)
        : (gamma * (1.0 + r) * (l / r) * l);
      c_ll = 2.0 + term;
    }
  } else if (std::fabs(delta - 1.0) < 1.0e-4) {
    // 4-term Taylor series around delta = 1 (error < (1e-4)^4 = 1e-16 since a > 1)
    const double eps = delta - 1.0;
    const double p1 = R::trigamma(a);
    const double p2 = R::psigamma(a, 2);
    const double p3 = R::psigamma(a, 3);
    const double p4 = R::psigamma(a, 4);
    const double p5 = R::psigamma(a, 5);
    const double q = -p2 +
      eps * (0.5 * (2.0 * p1 * p1 - p3) +
      eps * ((6.0 * p1 * p2 - p4) / 6.0 +
      eps * ((6.0 * p2 * p2 + 8.0 * p1 * p3 - p5) / 24.0)));
    c_ll = 1.0 + gamma * (gamma + delta) * q;
  } else if (delta > 1.0) {
    // Strictly positive sum, zero subtraction; divide before multiplying when
    // delta is large so gamma * (gamma + delta) cannot overflow prematurely.
    const double d0 = gkw_digamma_diff(a, delta - 1.0);
    const double t0 = gkw_trigamma_diff(a, delta - 1.0);
    const double dm1 = delta - 1.0;
    const double scale = (dm1 >= gamma)
      ? (gamma * (1.0 + (gamma + 1.0) / dm1))
      : ((gamma / dm1) * (gamma + delta));
    c_ll = 1.0 + scale * (d0 * d0 + t0);
  } else if (delta >= 0.5) {
    // delta in [0.5, 1 - 1e-4]: gamma + delta >= 0.5, zero cancellation
    const double eta = 1.0 - delta;
    const double d0 = gkw_digamma_diff(gamma + delta, eta);
    const double t0 = gkw_trigamma_diff(gamma + delta, eta);
    c_ll = 1.0 + gamma * (gamma + delta) * ((t0 - d0 * d0) / eta);
  } else {
    // delta in [0, 0.5): shifted pole-free identity (exact 1.0 at delta = 0)
    const double D = gkw_digamma_diff(a, delta);
    const double T = gkw_trigamma_diff(a, delta);
    c_ll = 1.0 + (gamma / (delta - 1.0)) * (-2.0 * D + (gamma + delta) * (D * D + T));
  }
  const double I_ll = (c_ll / lambda) / lambda;

  // Packed upper triangle for (gamma, delta, lambda):
  // (0,0)=gg, (0,1)=gd, (0,2)=gl, (1,1)=dd, (1,2)=dl, (2,2)=ll
  U[0] = I_gg;
  U[1] = I_gd;
  U[2] = I_gl;
  U[3] = I_dd;
  U[4] = I_dl;
  U[5] = I_ll;
}

} // anonymous namespace


// ============================================================================
// 1. BETA EXPECTED FISHER INFORMATION: par = (gamma, delta)
// ============================================================================

// [[Rcpp::export(.fibeta_cpp, rng = false)]]
Rcpp::NumericMatrix fibeta(const Rcpp::NumericVector& par, double n = 1.0) {
  if (par.size() < 2) {
    gkw_warning("Parameter vector must have at least 2 elements for Beta");
    return nan_matrix(2);
  }
  const double gamma = par[0];
  const double delta = par[1];
  if (!check_beta_pars(gamma, delta) || !valid_n(n)) {
    gkw_warning("Invalid parameters in fibeta");
    return nan_matrix(2);
  }

  const double dp1 = delta + 1.0;
  double U[3];
  U[0] = gkw_trigamma_diff(gamma, dp1);
  U[1] = -R::trigamma(gamma + dp1);
  U[2] = gkw_trigamma_diff(dp1, gamma);

  return pack_to_matrix<2>(U, n, "fibeta");
}


// ============================================================================
// 2. KUMARASWAMY EXPECTED FISHER INFORMATION: par = (alpha, beta)
// ============================================================================

// [[Rcpp::export(.fikw_cpp, rng = false)]]
Rcpp::NumericMatrix fikw(const Rcpp::NumericVector& par, double n = 1.0) {
  if (par.size() < 2) {
    gkw_warning("Parameter vector must have at least 2 elements for Kw");
    return nan_matrix(2);
  }
  const double alpha = par[0];
  const double beta  = par[1];
  if (!check_kw_pars(alpha, beta) || !valid_n(n)) {
    gkw_warning("Invalid parameters in fikw");
    return nan_matrix(2);
  }

  double U[3];
  kw_fisher_core(alpha, beta, U[0], U[1], U[2]);
  return pack_to_matrix<2>(U, n, "fikw");
}


// ============================================================================
// 3. McDONALD EXPECTED FISHER INFORMATION: par = (gamma, delta, lambda)
// ============================================================================

// [[Rcpp::export(.fimc_cpp, rng = false)]]
Rcpp::NumericMatrix fimc(const Rcpp::NumericVector& par, double n = 1.0) {
  if (par.size() < 3) {
    gkw_warning("Parameter vector must have at least 3 elements for Mc");
    return nan_matrix(3);
  }
  const double gamma  = par[0];
  const double delta  = par[1];
  const double lambda = par[2];
  if (!check_bp_pars(gamma, delta, lambda) || !valid_n(n)) {
    gkw_warning("Invalid parameters in fimc");
    return nan_matrix(3);
  }

  double U[6];
  mc_fisher_core(gamma, delta, lambda, U);
  return pack_to_matrix<3>(U, n, "fimc");
}


// ============================================================================
// 4. EXPONENTIATED KUMARASWAMY EXPECTED FISHER INFORMATION: par = (a, b, l)
// ============================================================================

// [[Rcpp::export(.fiekw_cpp, rng = false)]]
Rcpp::NumericMatrix fiekw(const Rcpp::NumericVector& par, double n = 1.0) {
  if (par.size() < 3) {
    gkw_warning("Parameter vector must have at least 3 elements for EKw");
    return nan_matrix(3);
  }
  const double alpha  = par[0];
  const double beta   = par[1];
  const double lambda = par[2];
  if (!check_ekw_pars(alpha, beta, lambda) || !valid_n(n)) {
    gkw_warning("Invalid parameters in fiekw");
    return nan_matrix(3);
  }

  const double inv_a = 1.0 / alpha;
  const double inv_b = 1.0 / beta;
  const double inv_l = 1.0 / lambda;
  const double bm1   = beta - 1.0;
  const double lm1   = lambda - 1.0;
  const double log_beta = std::log(beta);
  const double log_alpha = std::log(alpha), log_lambda = std::log(lambda);

  auto score_fn = [&](double log_u, double log_1mu, bool /*lower*/,
                      double (&s)[3]) -> bool {
    // EKw: w^lambda = u, 1 - w^lambda = 1 - u (zero qbeta calls)
    const double log_w      = log_u * inv_l;
    const double log_v_beta = gkw_log1mexp_pow(log_1mu, log_u, log_w, inv_l);
    const double log_v      = log_v_beta * inv_b;
    const double log_x_a    = gkw_log1mexp_pow(log_w, log_v_beta, log_v, inv_b);
    const double log_x      = log_x_a * inv_a;
    const bool   deep       = log_w < LOG_W_DEEP;
    const double log_xa_w   = gkw_log_xa_over_w(log_w, log_x_a, inv_b);

    double s_a, s_b;
    if (-log_x_a > 1.0) {
      // gamma = 1, delta = 0
      const GkwLargeU f(-log_x_a, log_alpha, log_x, beta, log_beta, lambda,
                        log_lambda, log_v, log_v_beta, log_w, 1.0, 0.0, false);
      s_a = f.g_a * inv_a;
      s_b = f.g_b * inv_b;
    } else {
      s_a = inv_a + log_x;
      if (bm1 != 0.0) {
        const double P = -inv_a * gkw_mul_small_log(log_x_a, log_v, log_x_a - log_v);
        s_a += bm1 * P;
      }
      if (lm1 != 0.0) {
        const double Q = -(beta * inv_a) *
          gkw_mul_small_log(log_x_a, log_v, log_xa_w + bm1 * log_v);
        s_a -= lm1 * Q;
      }

      s_b = inv_b + log_v;
      if (lm1 != 0.0) {
        // -log(v) / w = 1 / beta in the deep lower tail
        const double R = deep
          ? inv_b
          : -gkw_mul_small_log(log_v, log_x_a, log_v_beta - log_w);
        s_b += lm1 * R;
      }
    }

    const double s_l = inv_l + log_w;

    s[0] = s_a;
    s[1] = s_b;
    s[2] = s_l;
    return std::isfinite(s[0]) && std::isfinite(s[1]) && std::isfinite(s[2]);
  };

  double U[6];
  if (!gkw_quad_fisher<3>(score_fn, U)) {
    gkw_warning("Quadrature failed in fiekw");
    return nan_matrix(3);
  }
  return pack_to_matrix<3>(U, n, "fiekw");
}


// ============================================================================
// 5. BETA-KUMARASWAMY EXPECTED FISHER INFORMATION: par = (a, b, g, d)
// ============================================================================

// [[Rcpp::export(.fibkw_cpp, rng = false)]]
Rcpp::NumericMatrix fibkw(const Rcpp::NumericVector& par, double n = 1.0) {
  if (par.size() < 4) {
    gkw_warning("Parameter vector must have at least 4 elements for BKw");
    return nan_matrix(4);
  }
  const double alpha = par[0];
  const double beta  = par[1];
  const double gamma = par[2];
  const double delta = par[3];
  if (!check_bkw_pars(alpha, beta, gamma, delta) || !valid_n(n)) {
    gkw_warning("Invalid parameters in fibkw");
    return nan_matrix(4);
  }

  const double inv_a  = 1.0 / alpha;
  const double inv_b  = 1.0 / beta;
  const double dp1    = delta + 1.0;
  const double bdp1m1 = beta * dp1 - 1.0;
  const double bm1    = beta - 1.0;
  const double gm1    = gamma - 1.0;
  const double dg_g   = gkw_digamma_diff(gamma, dp1);
  const double dg_d   = gkw_digamma_diff(dp1, gamma);
  const double log_beta = std::log(beta);
  const double log_alpha = std::log(alpha);

  auto score_fn = [&](double log_u, double log_1mu, bool lower,
                      double (&s)[4]) -> bool {
    // BKw (lambda = 1): w = I^{-1}(u; gamma, delta + 1), 1 - w = v^beta
    double log_w, log_v_beta;
    if (lower) {
      gkw_log_qbeta(log_u, gamma, dp1, true, true, log_w, log_v_beta);
    } else {
      gkw_log_qbeta(log_1mu, gamma, dp1, false, true, log_w, log_v_beta);
    }
    const double log_v   = log_v_beta * inv_b;
    const double log_x_a = gkw_log1mexp_pow(log_w, log_v_beta, log_v, inv_b);
    const double log_x   = log_x_a * inv_a;
    const bool   deep       = log_w < LOG_W_DEEP;
    const double log_xa_w   = gkw_log_xa_over_w(log_w, log_x_a, inv_b);

    double s_a, s_b;
    if (-log_x_a > 1.0) {
      // lambda = 1: W = -log(w)
      const GkwLargeU f(-log_x_a, log_alpha, log_x, beta, log_beta, 1.0, 0.0,
                        log_v, log_v_beta, log_w, gamma, delta, false);
      s_a = f.g_a * inv_a;
      s_b = f.g_b * inv_b;
    } else {
      s_a = inv_a + log_x;
      if (bdp1m1 != 0.0) {
        const double P = -inv_a * gkw_mul_small_log(log_x_a, log_v, log_x_a - log_v);
        s_a += bdp1m1 * P;
      }
      if (gm1 != 0.0) {
        const double Q = -(beta * inv_a) *
          gkw_mul_small_log(log_x_a, log_v, log_xa_w + bm1 * log_v);
        s_a -= gm1 * Q;
      }

      s_b = inv_b + dp1 * log_v;
      if (gm1 != 0.0) {
        // -log(v) / w = 1 / beta in the deep lower tail
        const double R = deep
          ? inv_b
          : -gkw_mul_small_log(log_v, log_x_a, log_v_beta - log_w);
        s_b += gm1 * R;
      }
    }

    const double s_g = dg_g + log_w;
    const double s_d = dg_d + log_v_beta;

    s[0] = s_a;
    s[1] = s_b;
    s[2] = s_g;
    s[3] = s_d;
    return std::isfinite(s[0]) && std::isfinite(s[1]) &&
           std::isfinite(s[2]) && std::isfinite(s[3]);
  };

  double U[10];
  if (!gkw_quad_fisher<4>(score_fn, U)) {
    gkw_warning("Quadrature failed in fibkw");
    return nan_matrix(4);
  }
  return pack_to_matrix<4>(U, n, "fibkw");
}


// ============================================================================
// 6. KUMARASWAMY-KUMARASWAMY EXPECTED FISHER INFORMATION: par = (a, b, d, l)
// ============================================================================

// [[Rcpp::export(.fikkw_cpp, rng = false)]]
Rcpp::NumericMatrix fikkw(const Rcpp::NumericVector& par, double n = 1.0) {
  if (par.size() < 4) {
    gkw_warning("Parameter vector must have at least 4 elements for KKw");
    return nan_matrix(4);
  }
  const double alpha  = par[0];
  const double beta   = par[1];
  const double delta  = par[2];
  const double lambda = par[3];
  if (!check_kkw_pars(alpha, beta, delta, lambda) || !valid_n(n)) {
    gkw_warning("Invalid parameters in fikkw");
    return nan_matrix(4);
  }

  const double inv_a  = 1.0 / alpha;
  const double inv_b  = 1.0 / beta;
  const double inv_l  = 1.0 / lambda;
  const double dp1    = delta + 1.0;
  const double inv_dp1 = 1.0 / dp1;
  const double bm1    = beta - 1.0;
  const double lm1    = lambda - 1.0;
  const double log_beta = std::log(beta);
  const double log_alpha = std::log(alpha), log_lambda = std::log(lambda);

  auto score_fn = [&](double log_u, double log_1mu, bool /*lower*/,
                      double (&s)[4]) -> bool {
    // KKw (gamma = 1): z = (1 - u)^{1/(delta+1)}, w^lambda = 1 - z (zero qbeta calls)
    const double log_z      = log_1mu * inv_dp1;
    const double log_w_lam  = gkw_log1mexp_pow(log_u, log_1mu, log_z, inv_dp1);
    const double log_w      = log_w_lam * inv_l;
    const double log_v_beta = gkw_log1mexp_pow(log_z, log_w_lam, log_w, inv_l);
    const double log_v      = log_v_beta * inv_b;
    const double log_x_a    = gkw_log1mexp_pow(log_w, log_v_beta, log_v, inv_b);
    const double log_x      = log_x_a * inv_a;
    const bool   deep       = log_w < LOG_W_DEEP;
    const double log_xa_w   = gkw_log_xa_over_w(log_w, log_x_a, inv_b);

    double s_a, s_b;
    if (-log_x_a > 1.0) {
      // gamma = 1: W = -log(w^lambda)
      const GkwLargeU f(-log_x_a, log_alpha, log_x, beta, log_beta, lambda,
                        log_lambda, log_v, log_v_beta, log_w, 1.0, delta, false);
      s_a = f.g_a * inv_a;
      s_b = f.g_b * inv_b;
    } else {
      s_a = inv_a + log_x;
      if (bm1 != 0.0) {
        const double P = -inv_a * gkw_mul_small_log(log_x_a, log_v, log_x_a - log_v);
        s_a += bm1 * P;
      }
      if (lm1 != 0.0) {
        const double Q = -(beta * inv_a) *
          gkw_mul_small_log(log_x_a, log_v, log_xa_w + bm1 * log_v);
        s_a -= lm1 * Q;
      }
      if (delta != 0.0) {
        const double U_pos = -(lambda * beta * inv_a) *
          gkw_mul_small_log(log_x_a, log_v,
                            log_xa_w + bm1 * log_v + log_w_lam - log_z);
        s_a += delta * U_pos;
      }

      s_b = inv_b + log_v;
      if (lm1 != 0.0) {
        // -log(v) / w = 1 / beta in the deep lower tail
        const double R = deep
          ? inv_b
          : -gkw_mul_small_log(log_v, log_x_a, log_v_beta - log_w);
        s_b += lm1 * R;
      }
      if (delta != 0.0) {
        const double V = deep
          ? (lambda * inv_b * std::exp(log_w_lam - log_z))
          : (-lambda * gkw_mul_small_log(log_v, log_x_a,
                                         log_v_beta + lm1 * log_w - log_z));
        s_b -= delta * V;
      }
    }

    const double s_d = inv_dp1 + log_z;

    double s_l = inv_l + log_w;
    if (delta != 0.0) {
      const double W = -gkw_mul_small_log(log_w, log_v_beta, log_w_lam - log_z);
      s_l += delta * W;
    }

    s[0] = s_a;
    s[1] = s_b;
    s[2] = s_d;
    s[3] = s_l;
    return std::isfinite(s[0]) && std::isfinite(s[1]) &&
           std::isfinite(s[2]) && std::isfinite(s[3]);
  };

  double U[10];
  if (!gkw_quad_fisher<4>(score_fn, U)) {
    gkw_warning("Quadrature failed in fikkw");
    return nan_matrix(4);
  }
  return pack_to_matrix<4>(U, n, "fikkw");
}


// ============================================================================
// 7. GENERALIZED KUMARASWAMY EXPECTED FISHER INFORMATION: par = (a,b,g,d,l)
// ============================================================================

// [[Rcpp::export(.figkw_cpp, rng = false)]]
Rcpp::NumericMatrix figkw(const Rcpp::NumericVector& par, double n = 1.0) {
  if (par.size() < 5) {
    gkw_warning("Parameter vector must have at least 5 elements for GKw");
    return nan_matrix(5);
  }
  const double alpha  = par[0];
  const double beta   = par[1];
  const double gamma  = par[2];
  const double delta  = par[3];
  const double lambda = par[4];
  if (!check_pars(alpha, beta, gamma, delta, lambda) || !valid_n(n)) {
    gkw_warning("Invalid parameters in figkw");
    return nan_matrix(5);
  }

  const double inv_a = 1.0 / alpha;
  const double inv_b = 1.0 / beta;
  const double inv_l = 1.0 / lambda;
  const double dp1   = delta + 1.0;
  const double bm1   = beta - 1.0;
  const double lm1   = lambda - 1.0;
  const double glm1  = gamma * lambda - 1.0;
  const double dg_g  = gkw_digamma_diff(gamma, dp1);
  const double dg_d  = gkw_digamma_diff(dp1, gamma);
  const double log_beta = std::log(beta);
  const double log_alpha = std::log(alpha), log_lambda = std::log(lambda);

  auto score_fn = [&](double log_u, double log_1mu, bool lower,
                      double (&s)[5]) -> bool {
    double log_w_lam, log_z;
    if (lower) {
      gkw_log_qbeta(log_u, gamma, dp1, true, true, log_w_lam, log_z);
    } else {
      gkw_log_qbeta(log_1mu, gamma, dp1, false, true, log_w_lam, log_z);
    }
    const double log_w      = log_w_lam * inv_l;
    const double log_v_beta = gkw_log1mexp_pow(log_z, log_w_lam, log_w, inv_l);
    const double log_v      = log_v_beta * inv_b;
    const double log_x_a    = gkw_log1mexp_pow(log_w, log_v_beta, log_v, inv_b);
    const double log_x      = log_x_a * inv_a;
    const bool   deep       = log_w < LOG_W_DEEP;
    const double log_xa_w   = gkw_log_xa_over_w(log_w, log_x_a, inv_b);

    double s_a, s_b;
    if (-log_x_a > 1.0) {
      const GkwLargeU f(-log_x_a, log_alpha, log_x, beta, log_beta, lambda,
                        log_lambda, log_v, log_v_beta, log_w, gamma, delta,
                        false);
      s_a = f.g_a * inv_a;
      s_b = f.g_b * inv_b;
    } else {
      s_a = inv_a + log_x;
      if (bm1 != 0.0) {
        const double P = -inv_a * gkw_mul_small_log(log_x_a, log_v, log_x_a - log_v);
        s_a += bm1 * P;
      }
      if (glm1 != 0.0) {
        const double Q = -(beta * inv_a) *
          gkw_mul_small_log(log_x_a, log_v, log_xa_w + bm1 * log_v);
        s_a -= glm1 * Q;
      }
      if (delta != 0.0) {
        const double U_pos = -(lambda * beta * inv_a) *
          gkw_mul_small_log(log_x_a, log_v,
                            log_xa_w + bm1 * log_v + log_w_lam - log_z);
        s_a += delta * U_pos;
      }

      s_b = inv_b + log_v;
      if (glm1 != 0.0) {
        // -log(v) / w = 1 / beta in the deep lower tail
        const double R = deep
          ? inv_b
          : -gkw_mul_small_log(log_v, log_x_a, log_v_beta - log_w);
        s_b += glm1 * R;
      }
      if (delta != 0.0) {
        const double V = deep
          ? (lambda * inv_b * std::exp(log_w_lam - log_z))
          : (-lambda * gkw_mul_small_log(log_v, log_x_a,
                                         log_v_beta + lm1 * log_w - log_z));
        s_b -= delta * V;
      }
    }

    const double s_g = dg_g + log_w_lam;
    const double s_d = dg_d + log_z;

    double s_l = inv_l + gamma * log_w;
    if (delta != 0.0) {
      const double W = -gkw_mul_small_log(log_w, log_v_beta, log_w_lam - log_z);
      s_l += delta * W;
    }

    s[0] = s_a;
    s[1] = s_b;
    s[2] = s_g;
    s[3] = s_d;
    s[4] = s_l;
    return std::isfinite(s[0]) && std::isfinite(s[1]) &&
           std::isfinite(s[2]) && std::isfinite(s[3]) && std::isfinite(s[4]);
  };

  double U[15];
  if (!gkw_quad_fisher<5>(score_fn, U)) {
    gkw_warning("Quadrature failed in figkw");
    return nan_matrix(5);
  }
  return pack_to_matrix<5>(U, n, "figkw");
}
