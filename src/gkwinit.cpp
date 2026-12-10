// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
#include <cctype>
#include <cmath>
#include <limits>
#include <random>
#include <string>
#include "utils.h"   // gkw_warning()

/**
 * A uniform draw on [a, b) whose bits are fixed by the C++ standard.
 *
 * std::mt19937 is fully specified, but std::uniform_real_distribution is not:
 * the mapping from engine output to double is left to the implementation, so
 * the "deterministic" starting values could differ between libstdc++ (GCC,
 * the CRAN Linux and Windows toolchains), libc++ (macOS) and MSVC. This spells
 * out the libstdc++ mapping -- two 32-bit words combined as
 * (w1 + w2 * 2^32) / 2^64, with the rare 1.0 stepped down to the largest double
 * below it, then u * (b - a) + a -- which was checked bit for bit against
 * std::uniform_real_distribution<double> on GCC 15 over 10^6 draws. Linux
 * results are therefore unchanged; every other platform now matches them.
 */
struct gkw_uniform {
  double a, b;
  gkw_uniform(double lo, double hi) : a(lo), b(hi) {}
  double operator()(std::mt19937 &gen) const {
    const double w1 = static_cast<double>(gen());
    const double w2 = static_cast<double>(gen());
    double u = (w1 + w2 * 4294967296.0) / 18446744073709551616.0;
    if (u >= 1.0) u = std::nextafter(1.0, 0.0);
    return u * (b - a) + a;
  }
};

// 32-point Gauss-Legendre nodes and weights mapped to (0, 1).
// Used to compute raw moments E[X^r] = int_0^1 [Q(u)]^r du for the four
// non-closed-form families (EKw, BKw, KKw, GKw). Quantile-space quadrature
// has a bounded, monotone integrand on [0, 1], eliminating density endpoint
// singularities and narrow spikes near 0 or 1.
static const double GL32_U[32] = {
  1.36806907525921506e-03, 7.19424422736580915e-03, 1.76188722062468051e-02, 3.25469620311301666e-02,
  5.18394221169739544e-02, 7.53161931337150148e-02, 1.02758102016028807e-01, 1.33908940629855144e-01,
  1.68477866534892384e-01, 2.06142121379618848e-01, 2.46550045533885320e-01, 2.89324361934682361e-01,
  3.34065698858936166e-01, 3.80356318873931454e-01, 4.27764019208601742e-01, 4.75846167156130817e-01,
  5.24153832843869183e-01, 5.72235980791398258e-01, 6.19643681126068491e-01, 6.65934301141063889e-01,
  7.10675638065317639e-01, 7.53449954466114624e-01, 7.93857878620381152e-01, 8.31522133465107616e-01,
  8.66091059370144856e-01, 8.97241897983971137e-01, 9.24683806866285041e-01, 9.48160577883025990e-01,
  9.67453037968869833e-01, 9.82381127793753195e-01, 9.92805755772634191e-01, 9.98631930924740785e-01
};

static const double GL32_W[32] = {
  3.50930500473525288e-03, 8.13719736545287162e-03, 1.26960326546310120e-02, 1.71369314565108823e-02,
  2.14179490111134178e-02, 2.54990296311880457e-02, 2.93420467392677825e-02, 3.29111113881808415e-02,
  3.61728970544241690e-02, 3.90969478935351139e-02, 4.16559621134733535e-02, 4.38260465022018916e-02,
  4.55869393478818899e-02, 4.69221995404022554e-02, 4.78193600396373542e-02, 4.82700442573638297e-02,
  4.82700442573638297e-02, 4.78193600396373542e-02, 4.69221995404022554e-02, 4.55869393478818899e-02,
  4.38260465022018916e-02, 4.16559621134733535e-02, 3.90969478935351139e-02, 3.61728970544241690e-02,
  3.29111113881808415e-02, 2.93420467392677825e-02, 2.54990296311880457e-02, 2.14179490111134178e-02,
  1.71369314565108823e-02, 1.26960326546310120e-02, 8.13719736545287162e-03, 3.50930500473525288e-03
};

/**
 * Compute theoretical raw moments E[X^1], ..., E[X^5] for a given family.
 *
 * Uses exact closed-form Beta/Pochhammer expressions for Beta, Mc and Kw,
 * and 32-point Gauss-Legendre quadrature in quantile space for EKw, BKw,
 * KKw and GKw (evaluating Q(u) once per node for all five moments).
 */
bool theoretical_moments_5(const arma::vec &theta,
                           const std::string &family,
                           double out[5]) {
  for (int r = 0; r < 5; ++r) out[r] = 0.0;

  if (family == "beta") {
    const double g = theta(0);
    const double d = theta(1);
    double acc = 1.0;
    for (int r = 1; r <= 5; ++r) {
      acc *= (g + (r - 1.0)) / (g + d + r);
      out[r - 1] = acc;
    }
    return true;
  }

  if (family == "mc") {
    const double g = theta(0);
    const double d = theta(1);
    const double l = theta(2);
    const double lB0 = R::lbeta(g, d + 1.0);
    for (int r = 1; r <= 5; ++r) {
      out[r - 1] = std::exp(R::lbeta(g + r / l, d + 1.0) - lB0);
    }
    return true;
  }

  if (family == "kw") {
    const double a = theta(0);
    const double b = theta(1);
    const double lb = std::log(b);
    for (int r = 1; r <= 5; ++r) {
      out[r - 1] = std::exp(lb + R::lbeta(1.0 + r / a, b));
    }
    return true;
  }

  // Non-closed-form families: 32-point Gauss-Legendre on int_0^1 [Q(u)]^r du
  for (int k = 0; k < 32; ++k) {
    const double u = GL32_U[k];
    const double wt = GL32_W[k];
    const double log_u = std::log(u);
    const double log_1mu = std::log1p(-u);
    double q = 0.0;

    if (family == "ekw") {
      const double a = theta(0), b = theta(1), l = theta(2);
      const double log_w = log_u / l;
      const double log_1mw = gkw_log1mexp_pow(log_1mu, log_u, log_w, 1.0 / l);
      q = std::exp(gkw_log_inv_link_s(log_w, log_1mw, b) / a);
    } else if (family == "kkw") {
      const double a = theta(0), b = theta(1), d = theta(2), l = theta(3);
      const double log_1myl = log_1mu / (d + 1.0);
      const double log_yl = gkw_log1mexp_pow(log_u, log_1mu, log_1myl, 1.0 / (d + 1.0));
      const double log_y = log_yl / l;
      const double log_1my = gkw_log1mexp_pow(log_1myl, log_yl, log_y, 1.0 / l);
      q = std::exp(gkw_log_inv_link_s(log_y, log_1my, b) / a);
    } else if (family == "bkw") {
      const double a = theta(0), b = theta(1), g = theta(2), d = theta(3);
      double log_z, log_1mz;
      gkw_log_qbeta(u, g, d + 1.0, true, false, log_z, log_1mz);
      q = std::exp(gkw_log1mexp_pow(log_z, log_1mz, log_1mz / b, 1.0 / b) / a);
    } else if (family == "gkw") {
      const double a = theta(0), b = theta(1), g = theta(2), d = theta(3), l = theta(4);
      double log_v, log_1mv;
      gkw_log_qbeta(u, g, d + 1.0, true, false, log_v, log_1mv);
      const double log_w = log_v / l;
      const double log_1mw = gkw_log1mexp_pow(log_1mv, log_v, log_w, 1.0 / l);
      q = std::exp(gkw_log_inv_link_s(log_w, log_1mw, b) / a);
    } else {
      return false;
    }

    if (!std::isfinite(q)) return false;
    double qr = q;
    for (int r = 0; r < 5; ++r) {
      out[r] += wt * qr;
      qr *= q;
    }
  }

  for (int r = 0; r < 5; ++r) {
    if (!std::isfinite(out[r])) return false;
  }
  return true;
}

/**
 * Objective function
 */
double objective_function(const arma::vec &theta,
                          const arma::vec &sample_moments,
                          const std::string &family) {
  if (arma::any(theta <= 0.0)) {
    return std::numeric_limits<double>::max();
  }

  double theor_moments[5];
  if (!theoretical_moments_5(theta, family, theor_moments)) {
    return std::numeric_limits<double>::max();
  }

  double error = 0.0;
  const double weights[5] = {1.0, 0.8, 0.6, 0.4, 0.2};

  for (int r = 0; r < 5; ++r) {
    const double theor = theor_moments[r];
    if (!std::isfinite(theor)) {
      return std::numeric_limits<double>::max();
    }

    const double sample_moment = sample_moments(r);
    if (std::abs(sample_moment) < 1e-10) {
      error += weights[r] * theor * theor;
    } else {
      const double rel_err = (theor - sample_moment) / sample_moment;
      error += weights[r] * rel_err * rel_err;
    }
  }

  if (!std::isfinite(error)) {
    return std::numeric_limits<double>::max();
  }

  return error;
}

/**
 * Nelder-Mead optimization
 */
arma::vec optimize_nelder_mead(const arma::vec &initial,
                               const arma::vec &sample_moments,
                               const std::string &family,
                               int max_iter = 1000,
                               double tol = 1e-6) {
  const int n = initial.n_elem;

  arma::mat simplex(n, n+1);
  simplex.col(0) = initial;

  for (int i = 1; i <= n; i++) {
    arma::vec step = initial;
    double step_size = 0.05 * std::max(std::abs(initial(i-1)), 0.1);
    step(i-1) += step_size;

    for (int j = 0; j < n; j++) {
      if (step(j) <= 0.0) step(j) = 0.01;
    }

    simplex.col(i) = step;
  }

  arma::vec function_values(n+1);
  for (int i = 0; i <= n; i++) {
    function_values(i) = objective_function(simplex.col(i), sample_moments, family);
  }

  const double alpha = 1.0;
  const double gamma = 2.0;
  const double rho = 0.5;
  const double sigma = 0.5;

  for (int iter = 0; iter < max_iter; iter++) {
    arma::uvec sorted_indices = arma::sort_index(function_values);
    arma::mat sorted_simplex(n, n+1);
    arma::vec sorted_values(n+1);

    for (int i = 0; i <= n; i++) {
      sorted_simplex.col(i) = simplex.col(sorted_indices(i));
      sorted_values(i) = function_values(sorted_indices(i));
    }

    simplex = sorted_simplex;
    function_values = sorted_values;

    double diameter = 0.0;
    for (int i = 1; i <= n; i++) {
      diameter = std::max(diameter, arma::norm(simplex.col(i) - simplex.col(0)));
    }

    if (diameter < tol) {
      break;
    }

    arma::vec centroid = arma::mean(simplex.cols(0, n-1), 1);

    arma::vec reflected = centroid + alpha * (centroid - simplex.col(n));

    for (int j = 0; j < n; j++) {
      if (reflected(j) <= 0.0) reflected(j) = 0.01;
    }

    double f_reflected = objective_function(reflected, sample_moments, family);

    if (f_reflected < function_values(0)) {
      arma::vec expanded = centroid + gamma * (reflected - centroid);

      for (int j = 0; j < n; j++) {
        if (expanded(j) <= 0.0) expanded(j) = 0.01;
      }

      double f_expanded = objective_function(expanded, sample_moments, family);

      if (f_expanded < f_reflected) {
        simplex.col(n) = expanded;
        function_values(n) = f_expanded;
      } else {
        simplex.col(n) = reflected;
        function_values(n) = f_reflected;
      }
    }
    else if (f_reflected < function_values(n-1)) {
      simplex.col(n) = reflected;
      function_values(n) = f_reflected;
    }
    else {
      arma::vec contracted;
      double f_contracted;

      if (f_reflected < function_values(n)) {
        contracted = centroid + rho * (reflected - centroid);

        for (int j = 0; j < n; j++) {
          if (contracted(j) <= 0.0) contracted(j) = 0.01;
        }

        f_contracted = objective_function(contracted, sample_moments, family);

        if (f_contracted <= f_reflected) {
          simplex.col(n) = contracted;
          function_values(n) = f_contracted;
        } else {
          for (int i = 1; i <= n; i++) {
            simplex.col(i) = simplex.col(0) + sigma * (simplex.col(i) - simplex.col(0));

            for (int j = 0; j < n; j++) {
              if (simplex(j, i) <= 0.0) simplex(j, i) = 0.01;
            }

            function_values(i) = objective_function(simplex.col(i), sample_moments, family);
          }
        }
      } else {
        contracted = centroid - rho * (centroid - simplex.col(n));

        for (int j = 0; j < n; j++) {
          if (contracted(j) <= 0.0) contracted(j) = 0.01;
        }

        f_contracted = objective_function(contracted, sample_moments, family);

        if (f_contracted < function_values(n)) {
          simplex.col(n) = contracted;
          function_values(n) = f_contracted;
        } else {
          for (int i = 1; i <= n; i++) {
            simplex.col(i) = simplex.col(0) + sigma * (simplex.col(i) - simplex.col(0));

            for (int j = 0; j < n; j++) {
              if (simplex(j, i) <= 0.0) simplex(j, i) = 0.01;
            }

            function_values(i) = objective_function(simplex.col(i), sample_moments, family);
          }
        }
      }
    }
  }

  arma::uvec best_idx = arma::sort_index(function_values);
  return simplex.col(best_idx(0));
}

/**
 * Get number of parameters
 */
int get_npar(const std::string &family) {
  if (family == "gkw") return 5;
  if (family == "bkw") return 4;
  if (family == "kkw") return 4;
  if (family == "ekw") return 3;
  if (family == "mc") return 3;
  if (family == "kw") return 2;
  if (family == "beta") return 2;
  return 5;
}

/**
 * Get parameter names
 */
Rcpp::CharacterVector get_param_names(const std::string &family) {
  if (family == "gkw") {
    return Rcpp::CharacterVector::create("alpha", "beta", "gamma", "delta", "lambda");
  } else if (family == "bkw") {
    return Rcpp::CharacterVector::create("alpha", "beta", "gamma", "delta");
  } else if (family == "kkw") {
    return Rcpp::CharacterVector::create("alpha", "beta", "delta", "lambda");
  } else if (family == "ekw") {
    return Rcpp::CharacterVector::create("alpha", "beta", "lambda");
  } else if (family == "mc") {
    return Rcpp::CharacterVector::create("gamma", "delta", "lambda");
  } else if (family == "kw") {
    return Rcpp::CharacterVector::create("alpha", "beta");
  } else if (family == "beta") {
    return Rcpp::CharacterVector::create("gamma", "delta");
  }
  return Rcpp::CharacterVector::create("alpha", "beta", "gamma", "delta", "lambda");
}

/**
 * Generate initial points
 */
std::vector<arma::vec> generate_initial_points(const arma::vec &sample_moments,
                                               const std::string &family,
                                               int n_starts) {
  std::vector<arma::vec> initial_points;

  double m1 = sample_moments(0);
  double m2 = sample_moments(1);
  double var = m2 - m1*m1;

  if (var <= 1e-10) var = 0.01;
  if (m1 <= 0.01) m1 = 0.01;
  if (m1 >= 0.99) m1 = 0.99;

  // Method-of-moments initial shape approximation: k = m1*(1 - m1)/var - 1,
  // alpha_init = m1 * k, beta_init = (1 - m1) * k.
  double k_mom = m1 * (1.0 - m1) / var - 1.0;
  double alpha_init = m1 * k_mom;
  double beta_init = (1.0 - m1) * k_mom;
  alpha_init = std::min(20.0, std::max(0.1, alpha_init));
  beta_init = std::min(20.0, std::max(0.1, beta_init));

  // Deliberately a fixed, self-contained seed rather than R's RNG.  The grid
  // below is a search design, not a statistical sample: the function is a
  // method-of-moments estimator whose output seeds optimisers elsewhere, so two
  // calls on the same data must return the same starting values.  Drawing
  // through R's stream would make every fit depend on the ambient seed and
  // would consume draws the caller did not ask to spend.  set.seed() therefore
  // has no effect here, and R's RNG state is neither read nor advanced -- both
  // documented in the roxygen block below.  Do not "fix" this to R::unif_rand()
  // without changing that contract.  Users who want a wider search raise
  // n_starts, which is monotone: more starts can only lower the objective.
  std::mt19937 gen(42);

  if (family == "gkw") {
    initial_points.push_back(arma::vec({alpha_init, beta_init, 1.0, 0.1, 1.0}));
    initial_points.push_back(arma::vec({2.0, 2.0, 1.0, 0.5, 1.0}));
    initial_points.push_back(arma::vec({1.0, 1.0, 1.0, 0.1, 1.0}));
    initial_points.push_back(arma::vec({4.0, 2.0, 0.8, 0.5, 1.0}));

    gkw_uniform dist_alpha(0.5, 10.0);
    gkw_uniform dist_beta(0.5, 10.0);
    gkw_uniform dist_gamma(0.5, 2.0);
    gkw_uniform dist_delta(0.1, 1.0);
    gkw_uniform dist_lambda(0.5, 2.0);

    for (int i = initial_points.size(); i < n_starts; i++) {
      initial_points.push_back(arma::vec({
        dist_alpha(gen), dist_beta(gen), dist_gamma(gen),
        dist_delta(gen), dist_lambda(gen)
      }));
    }
  }
  else if (family == "bkw") {
    initial_points.push_back(arma::vec({alpha_init, beta_init, 1.0, 0.5}));
    initial_points.push_back(arma::vec({2.0, 2.0, 1.0, 0.5}));
    initial_points.push_back(arma::vec({1.0, 1.0, 0.8, 0.3}));
    initial_points.push_back(arma::vec({3.0, 2.0, 1.5, 0.5}));

    gkw_uniform dist_alpha(0.5, 10.0);
    gkw_uniform dist_beta(0.5, 10.0);
    gkw_uniform dist_gamma(0.5, 2.0);
    gkw_uniform dist_delta(0.1, 1.0);

    for (int i = initial_points.size(); i < n_starts; i++) {
      initial_points.push_back(arma::vec({
        dist_alpha(gen), dist_beta(gen), dist_gamma(gen), dist_delta(gen)
      }));
    }
  }
  else if (family == "kkw") {
    initial_points.push_back(arma::vec({alpha_init, beta_init, 0.5, 1.0}));
    initial_points.push_back(arma::vec({2.0, 2.0, 0.5, 1.0}));
    initial_points.push_back(arma::vec({1.0, 1.0, 0.3, 1.2}));
    initial_points.push_back(arma::vec({3.0, 2.0, 0.7, 1.5}));

    gkw_uniform dist_alpha(0.5, 10.0);
    gkw_uniform dist_beta(0.5, 10.0);
    gkw_uniform dist_delta(0.1, 1.0);
    gkw_uniform dist_lambda(0.5, 2.0);

    for (int i = initial_points.size(); i < n_starts; i++) {
      initial_points.push_back(arma::vec({
        dist_alpha(gen), dist_beta(gen), dist_delta(gen), dist_lambda(gen)
      }));
    }
  }
  else if (family == "ekw") {
    initial_points.push_back(arma::vec({alpha_init, beta_init, 1.0}));
    initial_points.push_back(arma::vec({2.0, 2.0, 1.0}));
    initial_points.push_back(arma::vec({1.0, 1.0, 1.2}));
    initial_points.push_back(arma::vec({3.0, 2.0, 1.5}));

    gkw_uniform dist_alpha(0.5, 10.0);
    gkw_uniform dist_beta(0.5, 10.0);
    gkw_uniform dist_lambda(0.5, 2.0);

    for (int i = initial_points.size(); i < n_starts; i++) {
      initial_points.push_back(arma::vec({
        dist_alpha(gen), dist_beta(gen), dist_lambda(gen)
      }));
    }
  }
  else if (family == "mc") {
    double gamma_init = m1 > 0.5 ? 2.0 : 1.0;
    double delta_init = m1 < 0.5 ? 2.0 : 1.0;

    initial_points.push_back(arma::vec({gamma_init, delta_init, 1.0}));
    initial_points.push_back(arma::vec({1.0, 1.0, 1.0}));
    initial_points.push_back(arma::vec({2.0, 2.0, 1.2}));
    initial_points.push_back(arma::vec({1.5, 1.5, 1.5}));

    gkw_uniform dist_gamma(0.5, 5.0);
    gkw_uniform dist_delta(0.5, 5.0);
    gkw_uniform dist_lambda(0.5, 2.0);

    for (int i = initial_points.size(); i < n_starts; i++) {
      initial_points.push_back(arma::vec({
        dist_gamma(gen), dist_delta(gen), dist_lambda(gen)
      }));
    }
  }
  else if (family == "kw") {
    initial_points.push_back(arma::vec({alpha_init, beta_init}));
    initial_points.push_back(arma::vec({2.0, 2.0}));
    initial_points.push_back(arma::vec({1.0, 1.0}));
    initial_points.push_back(arma::vec({3.0, 2.0}));

    gkw_uniform dist_alpha(0.5, 10.0);
    gkw_uniform dist_beta(0.5, 10.0);

    for (int i = initial_points.size(); i < n_starts; i++) {
      initial_points.push_back(arma::vec({dist_alpha(gen), dist_beta(gen)}));
    }
  }
  else if (family == "beta") {
    // Method of moments for Beta(gamma, delta + 1), the package's
    // parameterisation: the second shape is delta + 1, so delta is one less
    // than the classical moment estimate (1 - m1) * k. The former line
    // returned (1 - m1) * k itself, an off-by-one that put this start at
    // Beta(gamma, delta + 2) and matched neither sample moment.
    double gamma_init = m1 * ((m1 * (1.0 - m1) / var) - 1.0);
    double delta_init = (1.0 - m1) * ((m1 * (1.0 - m1) / var) - 1.0) - 1.0;
    gamma_init = std::min(50.0, std::max(0.1, gamma_init));
    delta_init = std::min(50.0, std::max(0.1, delta_init));

    initial_points.push_back(arma::vec({gamma_init, delta_init}));
    initial_points.push_back(arma::vec({2.0, 2.0}));
    initial_points.push_back(arma::vec({1.0, 1.0}));
    initial_points.push_back(arma::vec({3.0, 2.0}));

    gkw_uniform dist_gamma(0.5, 10.0);
    gkw_uniform dist_delta(0.5, 10.0);

    for (int i = initial_points.size(); i < n_starts; i++) {
      initial_points.push_back(arma::vec({dist_gamma(gen), dist_delta(gen)}));
    }
  }

  return initial_points;
}

/**
 * Constrain parameters
 */
arma::vec constrain_parameters(const arma::vec &theta, const std::string &family) {
  arma::vec constrained = theta;

  for (size_t i = 0; i < constrained.n_elem; i++) {
    if (!std::isfinite(constrained(i)) || constrained(i) <= 0.0) {
      constrained(i) = 1.0;
    }
  }

  if (family == "gkw") {
    constrained(0) = std::min(50.0, std::max(0.1, constrained(0)));
    constrained(1) = std::min(50.0, std::max(0.1, constrained(1)));
    constrained(2) = std::min(10.0, std::max(0.1, constrained(2)));
    constrained(3) = std::min(10.0, std::max(0.01, constrained(3)));
    constrained(4) = std::min(20.0, std::max(0.1, constrained(4)));
  }
  else if (family == "bkw") {
    constrained(0) = std::min(50.0, std::max(0.1, constrained(0)));
    constrained(1) = std::min(50.0, std::max(0.1, constrained(1)));
    constrained(2) = std::min(10.0, std::max(0.1, constrained(2)));
    constrained(3) = std::min(10.0, std::max(0.01, constrained(3)));
  }
  else if (family == "kkw") {
    constrained(0) = std::min(50.0, std::max(0.1, constrained(0)));
    constrained(1) = std::min(50.0, std::max(0.1, constrained(1)));
    constrained(2) = std::min(10.0, std::max(0.01, constrained(2)));
    constrained(3) = std::min(20.0, std::max(0.1, constrained(3)));
  }
  else if (family == "ekw") {
    constrained(0) = std::min(50.0, std::max(0.1, constrained(0)));
    constrained(1) = std::min(50.0, std::max(0.1, constrained(1)));
    constrained(2) = std::min(20.0, std::max(0.1, constrained(2)));
  }
  else if (family == "mc") {
    constrained(0) = std::min(20.0, std::max(0.1, constrained(0)));
    constrained(1) = std::min(20.0, std::max(0.1, constrained(1)));
    constrained(2) = std::min(20.0, std::max(0.1, constrained(2)));
  }
  else if (family == "kw") {
    constrained(0) = std::min(50.0, std::max(0.1, constrained(0)));
    constrained(1) = std::min(50.0, std::max(0.1, constrained(1)));
  }
  else if (family == "beta") {
    constrained(0) = std::min(50.0, std::max(0.1, constrained(0)));
    constrained(1) = std::min(50.0, std::max(0.1, constrained(1)));
  }

  return constrained;
}

// Exported without RNGScope: gkwgetstartvalues() uses a fixed-seed std::mt19937
// and must neither read nor create R's .Random.seed.
// [[Rcpp::export(.gkwgetstartvalues_cpp, rng = false)]]
Rcpp::NumericVector gkwgetstartvalues(const Rcpp::NumericVector &x,
                                     std::string family = "gkw",
                                     int n_starts = 5) {
 // ::tolower on a plain char is undefined for negative values (any byte above
 // 0x7F where char is signed); it must see the value as unsigned char.
 std::transform(family.begin(), family.end(), family.begin(),
                [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

 if (family != "gkw" && family != "bkw" && family != "kkw" &&
     family != "ekw" && family != "mc" && family != "kw" && family != "beta") {
   Rcpp::stop("Invalid family. Must be one of: 'gkw', 'bkw', 'kkw', 'ekw', 'mc', 'kw', 'beta'");
 }

 if (x.size() == 0) {
   gkw_warning("Empty input vector");
   int npar = get_npar(family);
   Rcpp::NumericVector result(npar, Rcpp::NumericVector::get_na());
   result.attr("names") = get_param_names(family);
   return result;
 }

 try {
   // Filter NAs and clamp to (0,1) — std::max(1e-10, NaN) is platform-dependent
   //
   // The clamp is retained so that a boundary observation does not abort a fit,
   // but it is no longer silent.  Moving an observation to the edge of the
   // support changes every sample moment and therefore every estimate, and the
   // commonest cause is data on the wrong scale (0-100 rather than 0-1), which
   // the caller has to be told about.  Count the offenders and report the
   // observed range so the scale is visible in the message.
   std::vector<double> clean;
   clean.reserve(x.size());
   int n_outside = 0;
   double lo = std::numeric_limits<double>::infinity();
   double hi = -std::numeric_limits<double>::infinity();
   for (int i = 0; i < x.size(); i++) {
     if (!Rcpp::NumericVector::is_na(x[i]) && std::isfinite(x[i])) {
       const double xi = x[i];
       if (xi <= 0.0 || xi >= 1.0) {
         n_outside++;
         if (xi < lo) lo = xi;
         if (xi > hi) hi = xi;
       }
       clean.push_back(std::max(1e-10, std::min(1.0 - 1e-10, xi)));
     }
   }
   if (n_outside > 0) {
     gkw_warning(
       "gkwgetstartvalues: %d of %d observations lie outside the open interval "
       "(0,1) (observed range [%g, %g]) and were clamped to it; the estimates "
       "below are those of the clamped sample. Data on a percentage or 0-100 "
       "scale must be rescaled before use.",
       n_outside, (int)clean.size(), lo, hi);
   }
   if (clean.empty()) {
     gkw_warning("No valid (non-NA, finite, in (0,1)) observations found.");
     int npar = get_npar(family);
     Rcpp::NumericVector result(npar, Rcpp::NumericVector::get_na());
     result.attr("names") = get_param_names(family);
     return result;
   }
   arma::vec data(clean.data(), clean.size());

   int n = data.n_elem;

   if(n < 10) {
     gkw_warning("Insufficient data for robust estimation (n < 10). Results may be unreliable.");
   }

   arma::vec sample_moments(5, arma::fill::zeros);
   for (int r = 1; r <= 5; r++) {
     sample_moments(r-1) = arma::mean(arma::pow(data, r));
   }

   std::vector<arma::vec> initial_points = generate_initial_points(sample_moments, family, n_starts);

   int npar = get_npar(family);
   arma::vec best_theta(npar);
   double best_obj = std::numeric_limits<double>::max();
   bool found_valid_solution = false;

   // Every candidate is optimized and only the OPTIMIZED objectives are
   // compared.  Gating the Nelder-Mead call on the raw objective at the
   // starting point, against a best_obj that already holds an optimized
   // value, discarded every start that did not happen to begin below the
   // incumbent -- in practice only the first point was ever optimized and
   // n_starts had no effect at all.
   const double kSentinel = std::numeric_limits<double>::max();

   for (size_t i = 0; i < initial_points.size(); i++) {
     Rcpp::checkUserInterrupt();
     try {
       // Skip only points the objective cannot score at all; a merely poor
       // start is exactly the case multi-start exists to rescue.
       const double start_obj = objective_function(initial_points[i], sample_moments, family);
       if (!std::isfinite(start_obj) || start_obj >= kSentinel) {
         continue;
       }

       // Score the candidate AFTER the box constraints, because that is the
       // vector the function returns.  Nelder-Mead is unconstrained and can
       // leave the family box; comparing the pre-clamp objective and then
       // clamping the winner could hand back a worse fit than a rival that
       // stayed inside, and made the reported error non-monotone in n_starts.
       arma::vec optimized = constrain_parameters(
         optimize_nelder_mead(initial_points[i], sample_moments, family), family);

       const double obj_val = objective_function(optimized, sample_moments, family);

       if (std::isfinite(obj_val) && obj_val < best_obj) {
         best_theta = optimized;
         best_obj = obj_val;
         found_valid_solution = true;
       }
     } catch (...) {
       continue;
     }
   }

   if (!found_valid_solution) {
     gkw_warning("Could not find valid parameter estimates. Using defaults.");
     if (family == "gkw") {
       best_theta = arma::vec({1.0, 1.0, 1.0, 0.1, 1.0});
     } else if (family == "bkw") {
       best_theta = arma::vec({1.0, 1.0, 1.0, 0.5});
     } else if (family == "kkw") {
       best_theta = arma::vec({1.0, 1.0, 0.5, 1.0});
     } else if (family == "ekw") {
       best_theta = arma::vec({1.0, 1.0, 1.0});
     } else if (family == "mc") {
       best_theta = arma::vec({1.0, 1.0, 1.0});
     } else if (family == "kw") {
       best_theta = arma::vec({1.0, 1.0});
     } else if (family == "beta") {
       best_theta = arma::vec({1.0, 1.0});
     }
   }

   best_theta = constrain_parameters(best_theta, family);

   Rcpp::NumericVector result(npar);
   for (int i = 0; i < npar; i++) {
     result[i] = best_theta(i);
   }
   result.attr("names") = get_param_names(family);

   return result;
 } catch (Rcpp::LongjumpException &) {
   // An R condition raised by one of the warnings above (options(warn = 2), or
   // a tryCatch(warning = ) handler) unwinds as this exception. It has to reach
   // the generated wrapper, which resumes R's longjmp; catch (...) below would
   // swallow it and raise a second, unrelated warning in its place.
   throw;
 } catch (Rcpp::internal::InterruptedException &) {
   // Preserve user interrupts raised by Rcpp::checkUserInterrupt().
   throw;
 } catch (std::exception &e) {
   gkw_warning("Exception in parameter estimation: %s", e.what());
   int npar = get_npar(family);
   Rcpp::NumericVector result(npar, Rcpp::NumericVector::get_na());
   result.attr("names") = get_param_names(family);
   return result;
 } catch (...) {
   gkw_warning("Unknown exception in parameter estimation");
   int npar = get_npar(family);
   Rcpp::NumericVector result(npar, Rcpp::NumericVector::get_na());
   result.attr("names") = get_param_names(family);
   return result;
 }
}
