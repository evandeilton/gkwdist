#' Generalized Kumaraswamy Distribution Family
#'
#' @description
#' The \pkg{gkwdist} package provides a comprehensive, high-performance
#' implementation of the five-parameter Generalized Kumaraswamy (GKw)
#' distribution and its seven nested sub-families for modeling bounded
#' continuous data on the unit interval \eqn{(0,1)}. All distribution and
#' likelihood functions are implemented in \strong{C++} via
#' \pkg{RcppArmadillo}.
#'
#' @details
#' \subsection{Overview}{
#' The Generalized Kumaraswamy distribution, proposed by Carrasco, Ferrari and
#' Cordeiro (2010), extends the Kumaraswamy distribution (Jones, 2009) by
#' incorporating three additional shape parameters. This generalization provides
#' remarkable flexibility in accommodating various density shapes including
#' unimodality, asymmetry, J-shapes, inverted J-shapes, U-shapes, bathtub
#' shapes, and heavy or light tails.
#'
#' Two interior modes are possible but uncommon. Among 200,000 parameter
#' vectors spanning \eqn{(10^{-3}, 300)} in each of the five parameters, two
#' had them, and about 2 percent combined one interior mode with a divergence
#' at \eqn{x = 0} or \eqn{x = 1} (see the boundary limits documented in
#' \code{\link{dgkw}}). The two-mode densities found have their modes next to
#' the boundaries. At \eqn{(\alpha, \beta, \gamma, \delta, \lambda) =
#' (0.2435, 0.1312, 31.04, 6.819, 0.1516)} the modes lie within
#' \eqn{10^{-5}} of 0 and 1 and the density falls below 40 percent of either
#' in between; at \eqn{(0.27722, 0.09276, 81.78, 10.055, 0.06573)} they lie
#' near 0.0016 and 0.997 and the density dips by about 18 percent. No density
#' with two well-separated modes away from the boundaries was found; such data
#' call for a mixture.
#' }
#'
#' \subsection{Mathematical Specification}{
#' The probability density function (PDF) of the GKw distribution with
#' parameters \eqn{\theta = (\alpha, \beta, \gamma, \delta, \lambda)}
#' (\eqn{\alpha, \beta, \gamma, \lambda > 0} and \eqn{\delta \ge 0}) is:
#' \deqn{f(x; \theta) = \frac{\lambda\alpha\beta x^{\alpha-1}}{B(\gamma, \delta + 1)}
#' (1 - x^\alpha)^{\beta-1} [1 - (1 - x^\alpha)^\beta]^{\gamma\lambda-1}
#' \{1 - [1 - (1 - x^\alpha)^\beta]^\lambda\}^\delta}
#' for \eqn{0 < x < 1}, where \eqn{B(a,b) = \Gamma(a)\Gamma(b)/\Gamma(a+b)}
#' is the beta function.
#'
#' The cumulative distribution function (CDF) is:
#' \deqn{F(x; \theta) = I_{[1-(1-x^\alpha)^\beta]^\lambda}(\gamma, \delta + 1)}
#' where \eqn{I_y(a,b)} denotes the regularized incomplete beta function ratio.
#' }
#'
#' \subsection{Distribution Family Hierarchy}{
#' The GKw distribution nests seven important sub-models:
#' \describe{
#'   \item{\strong{Beta-Kumaraswamy (BKw)}}{4 parameters:
#'     \eqn{(\alpha, \beta, \gamma, \delta)}. Set \eqn{\lambda = 1} in GKw.}
#'   \item{\strong{Kumaraswamy-Kumaraswamy (KKw)}}{4 parameters:
#'     \eqn{(\alpha, \beta, \delta, \lambda)}. Set \eqn{\gamma = 1} in GKw.}
#'   \item{\strong{Exponentiated Kumaraswamy (EKw)}}{3 parameters:
#'     \eqn{(\alpha, \beta, \lambda)}. Set \eqn{\gamma = 1, \delta = 0} in GKw.
#'     Has closed-form quantile function.}
#'   \item{\strong{McDonald (Mc)}}{3 parameters:
#'     \eqn{(\gamma, \delta, \lambda)}. Set \eqn{\alpha = \beta = 1} in GKw.
#'     Also known as Beta-Power distribution.}
#'   \item{\strong{Kumaraswamy (Kw)}}{2 parameters: \eqn{(\alpha, \beta)}.
#'     Set \eqn{\gamma = 1}, \eqn{\delta = 0} and \eqn{\lambda = 1} in GKw.
#'     Has closed-form CDF and quantile function.}
#'   \item{\strong{Beta}}{2 parameters: \eqn{(\gamma, \delta)}.
#'     Set \eqn{\alpha = \beta = \lambda = 1} in GKw. Classical beta
#'     distribution with \code{shape1 = gamma}, \code{shape2 = delta + 1}.}
#'   \item{\strong{Uniform}}{0 parameters. Set \eqn{\alpha = \beta = \gamma =
#'     \lambda = 1} and \eqn{\delta = 0} in GKw. Note that \eqn{\delta = 0}, not
#'     \eqn{\delta = 1}, is the neutral value: \eqn{\delta} enters the density
#'     through \eqn{B(\gamma, \delta+1)} and \eqn{z^{\delta}}.}
#' }
#' }
#'
#' @section Distribution Functions:
#' The package provides the standard R distribution function API for all
#' seven distributions. Each distribution has four core functions with
#' prefix \code{d}, \code{p}, \code{q}, \code{r}:
#'
#' \strong{Generalized Kumaraswamy (GKw):}
#' \itemize{
#'   \item \code{\link{dgkw}}: Density function
#'   \item \code{\link{pgkw}}: Distribution function (CDF)
#'   \item \code{\link{qgkw}}: Quantile function (inverse CDF)
#'   \item \code{\link{rgkw}}: Random generation
#' }
#'
#' \strong{Beta-Kumaraswamy (BKw):}
#' \code{\link{dbkw}}, \code{\link{pbkw}}, \code{\link{qbkw}}, \code{\link{rbkw}}
#'
#' \strong{Kumaraswamy-Kumaraswamy (KKw):}
#' \code{\link{dkkw}}, \code{\link{pkkw}}, \code{\link{qkkw}}, \code{\link{rkkw}}
#'
#' \strong{Exponentiated Kumaraswamy (EKw):}
#' \code{\link{dekw}}, \code{\link{pekw}}, \code{\link{qekw}}, \code{\link{rekw}}
#'
#' \strong{McDonald (Mc):}
#' \code{\link{dmc}}, \code{\link{pmc}}, \code{\link{qmc}}, \code{\link{rmc}}
#'
#' \strong{Kumaraswamy (Kw):}
#' \code{\link{dkw}}, \code{\link{pkw}}, \code{\link{qkw}}, \code{\link{rkw}}
#'
#' \strong{Beta:}
#' \code{\link{dbeta_}}, \code{\link{pbeta_}}, \code{\link{qbeta_}}, \code{\link{rbeta_}}
#'
#' All distribution functions are implemented in C++ for optimal performance.
#'
#' @section Likelihood Functions:
#' High-performance analytical log-likelihood, gradient, and Hessian functions
#' are provided for maximum likelihood estimation. These functions return
#' \strong{negative} values to facilitate direct use with optimization routines
#' like \code{\link[stats]{optim}}, which perform minimization by default.
#'
#' Function signature: \code{function(par, data)} where \code{par} is a numeric
#' vector of parameters and \code{data} is the observed sample.
#'
#' \describe{
#'   \item{\code{ll*}}{Negative log-likelihood:
#'     \eqn{-\ell(\theta) = -\sum_{i=1}^n \log f(x_i; \theta)}}
#'   \item{\code{gr*}}{Negative gradient (negative score vector):
#'     \eqn{-\nabla_\theta \ell(\theta)}}
#'   \item{\code{hs*}}{Negative Hessian matrix:
#'     \eqn{-\nabla^2_\theta \ell(\theta)}}
#' }
#'
#' Available for all distributions:
#' \itemize{
#'   \item \strong{GKw:} \code{\link{llgkw}}, \code{\link{grgkw}}, \code{\link{hsgkw}}
#'   \item \strong{BKw:} \code{\link{llbkw}}, \code{\link{grbkw}}, \code{\link{hsbkw}}
#'   \item \strong{KKw:} \code{\link{llkkw}}, \code{\link{grkkw}}, \code{\link{hskkw}}
#'   \item \strong{EKw:} \code{\link{llekw}}, \code{\link{grekw}}, \code{\link{hsekw}}
#'   \item \strong{Mc:} \code{\link{llmc}}, \code{\link{grmc}}, \code{\link{hsmc}}
#'   \item \strong{Kw:} \code{\link{llkw}}, \code{\link{grkw}}, \code{\link{hskw}}
#'   \item \strong{Beta:} \code{\link{llbeta}}, \code{\link{grbeta}}, \code{\link{hsbeta}}
#' }
#'
#' These analytical derivatives are exact (up to floating-point precision) and
#' provide substantial performance gains over numerical approximations.
#'
#' @section Utility Functions:
#' \itemize{
#'   \item \code{\link{gkwgetstartvalues}}: Compute starting values for
#'     optimization using method of moments or quantile matching
#' }
#'
#' @section Applications:
#' The GKw distribution family is particularly suitable for modeling:
#' \itemize{
#'   \item \strong{Proportions and rates}: Bounded continuous data in \eqn{(0,1)}
#'   \item \strong{Percentages}: Economic indices, market shares, conversion rates
#'   \item \strong{Fractions}: Parts of a whole, concentration measures
#'   \item \strong{Scores and indices}: Normalized measurements, standardized tests
#'   \item \strong{Reliability data}: Component lifetimes on bounded domains
#'   \item \strong{Hydrological phenomena}: Reservoir levels, soil moisture content
#'   \item \strong{Financial ratios}: Debt-to-equity, current ratio, profit margins
#'   \item \strong{Quality metrics}: Defect rates, efficiency scores, purity levels
#'   \item \strong{Biostatistics}: Survival probabilities, dose-response curves
#' }
#'
#' @section Advantages Over Standard Distributions:
#' Compared to the classical Beta distribution, the GKw family offers:
#' \itemize{
#'   \item Greater flexibility in density shapes (U-shaped, bathtub, J and
#'     reverse J)
#'   \item Better accommodation of asymmetry and tail behavior
#'   \item Closed-form CDF and quantile for some sub-models (Kw, EKw, KKw)
#'   \item Analytical score and Hessian for every member
#'   \item Easy parameter interpretation through nested structure
#' }
#'
#' @section Performance:
#' All functions are implemented in C++ using \pkg{RcppArmadillo} and run in
#' time linear in the sample size. Evaluating a density or a log-likelihood
#' costs about the same as vectorized R code; the gain is in the analytical
#' derivatives, which replace numerical differentiation.
#'
#' Indicative timings on one machine, which vary with hardware:
#' \itemize{
#'   \item Log-likelihood at \eqn{n = 10^6}: under 100 ms for every family
#'   \item Gradient and Hessian of the GKw log-likelihood: about 1.4 and 2.2
#'     times the cost of the log-likelihood itself
#'   \item Against Richardson extrapolation (\pkg{numDeriv}) at
#'     \eqn{n = 20000}: the GKw gradient is about 28 times faster and the
#'     Hessian about 54 times faster
#' }
#'
#' @section Model Selection Workflow:
#' Recommended strategy for choosing among distributions:
#' \enumerate{
#'   \item \strong{Exploratory Analysis}: Examine histograms, kernel density
#'     estimates, and summary statistics of your data.
#'   \item \strong{Start Simple}: Fit Beta and Kumaraswamy distributions
#'     (2 parameters). Use \code{\link[stats]{optim}} with \code{method = "BFGS"}
#'     and analytical gradients.
#'   \item \strong{Diagnostic Checking}: Assess fit quality using Q-Q plots,
#'     probability plots, and goodness-of-fit tests (e.g., Kolmogorov-Smirnov).
#'   \item \strong{Progressive Complexity}: If simple models inadequate, try
#'     3-parameter models (EKw or Mc), then 4-parameter models (BKw or KKw).
#'   \item \strong{Information Criteria}: Use AIC, BIC, or AICc to balance
#'     goodness-of-fit and model parsimony. Lower values indicate better models.
#'   \item \strong{Nested Testing}: Perform likelihood ratio tests when
#'     comparing nested models (e.g., Kw vs. EKw).
#'   \item \strong{Cross-Validation}: Validate final model on held-out data
#'     or via bootstrap procedures.
#'   \item \strong{Residual Analysis}: Examine probability integral transform
#'     residuals for uniformity and independence.
#' }
#'
#' @section Statistical Inference:
#' Maximum likelihood estimation is performed using numerical optimization:
#' \enumerate{
#'   \item Obtain starting values via \code{\link{gkwgetstartvalues}} or
#'     manual specification based on sample moments
#'   \item Minimize negative log-likelihood using \code{\link[stats]{optim}}
#'     with \code{method = "BFGS"} or \code{"L-BFGS-B"}
#'   \item Provide analytical gradient via \code{gr} argument for faster
#'     convergence and improved accuracy
#'   \item Set \code{hessian = TRUE} to obtain observed information matrix
#'   \item Compute standard errors as \code{sqrt(diag(solve(hessian)))}
#'   \item Construct confidence intervals using normal approximation or
#'     profile likelihood
#'   \item Perform hypothesis tests using Wald, score, or likelihood ratio
#'     statistics
#' }
#'
#' For large samples (\eqn{n > 10^4}), consider using \code{method = "L-BFGS-B"}
#' with box constraints to prevent parameter estimates from drifting to
#' boundary values or becoming numerically unstable.
#'
#' @author
#' Lopes, J. E. \email{evandeilton@@gmail.com}
#' \href{https://orcid.org/0009-0007-5887-4084}{ORCID: 0009-0007-5887-4084}
#'
#' LEG - Laboratory of Statistics and Geoinformation
#'
#' PPGMNE - Graduate Program in Numerical Methods in Engineering
#'
#' Federal University of Paraná (UFPR), Brazil
#'
#' @references
#' Carrasco, J. M. F., Ferrari, S. L. P., and Cordeiro, G. M. (2010).
#' A new generalized Kumaraswamy distribution.
#' \emph{arXiv preprint arXiv:1004.0911}.
#' \doi{10.48550/arXiv.1004.0911}
#'
#' Jones, M. C. (2009).
#' Kumaraswamy's distribution: A beta-type distribution with some tractability
#' advantages.
#' \emph{Statistical Methodology}, \strong{6}(1), 70-81.
#' \doi{10.1016/j.stamet.2008.04.001}
#'
#' Kumaraswamy, P. (1980).
#' A generalized probability density function for double-bounded random processes.
#' \emph{Journal of Hydrology}, \strong{46}(1-2), 79-88.
#' \doi{10.1016/0022-1694(80)90036-0}
#'
#' Cordeiro, G. M., and de Castro, M. (2011).
#' A new family of generalized distributions.
#' \emph{Journal of Statistical Computation and Simulation}, \strong{81}(7), 883-898.
#' \doi{10.1080/00949650903530745}
#'
#' McDonald, J. B. (1984).
#' Some generalized functions for the size distribution of income.
#' \emph{Econometrica}, \strong{52}(3), 647-663.
#' \doi{10.2307/1913469}
#'
#' Eddelbuettel, D., and Francois, R. (2011).
#' Rcpp: Seamless R and C++ Integration.
#' \emph{Journal of Statistical Software}, \strong{40}(8), 1-18.
#' \doi{10.18637/jss.v040.i08}
#'
#' Eddelbuettel, D., and Sanderson, C. (2014).
#' RcppArmadillo: Accelerating R with high-performance C++ linear algebra.
#' \emph{Computational Statistics & Data Analysis}, \strong{71}, 1054-1063.
#' \doi{10.1016/j.csda.2013.02.005}
#'
#' @seealso
#' \code{\link[stats]{Beta}} for the standard beta distribution,
#' \code{\link[stats]{optim}} for numerical optimization,
#' \code{\link[stats]{dbeta}} for beta distribution functions
#'
#' @examples
#' x <- c(0.1, 0.3, 0.5, 0.7, 0.9)
#' dgkw(x, alpha = 2, beta = 3, gamma = 1.5, delta = 0.5, lambda = 1.2)
#'
#' ## Every sub-family is GKw with some parameters fixed
#' all.equal(dkw(x, alpha = 2, beta = 3), dgkw(x, alpha = 2, beta = 3))
#' all.equal(dekw(x, 2, 3, 1.2), dgkw(x, 2, 3, gamma = 1, delta = 0, lambda = 1.2))
#'
#' ## Maximum likelihood with the analytic gradient
#' set.seed(123)
#' y <- rkw(300, alpha = 2, beta = 3)
#' optim(c(alpha = 1, beta = 1), llkw, grkw, data = y, method = "L-BFGS-B",
#'     lower = 1e-04)$par
#'
"_PACKAGE"
