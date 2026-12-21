---
title: 'gkwdist: An R Package for the Generalized Kumaraswamy Distribution Family'
tags:
- R
- Kumaraswamy distribution
- bounded data
- unit interval
- maximum likelihood
- analytical derivatives
- RcppArmadillo
date: "7 December 2026"
output: pdf_document
authors:
- name: José Evandeilton Lopes
  orcid: "0009-0007-5887-4084"
  affiliation: '1'
bibliography: paper.bib
affiliations:
- name: Federal University of Paraná (UFPR), Brazil
  index: 1
---

# Summary

`gkwdist` provides the distribution layer of the Generalized Kumaraswamy (GKw)
family [@carrasco2010] in R: densities, distribution and quantile functions,
random generation, and exact analytical log-likelihoods, score vectors and
Hessian matrices for the five-parameter GKw distribution and its six
implemented nested sub-families (seven distributions in total). The analytical derivatives are what set it apart from
existing implementations of these distributions. All routines are
implemented in C++ through `RcppArmadillo` [@Eddelbuettel2014; @eddelbuettel2011]
and evaluated in log space, which keeps them accurate for data
concentrated near the boundaries of $(0,1)$, where the naive algebra loses every
significant digit. The analytical derivatives make gradient-based maximum
likelihood estimation, observed-information standard errors and likelihood ratio
tests available across the hierarchy without numerical differentiation.

# Statement of Need

Bounded continuous data on $(0,1)$, such as proportions, rates and indices, are
ubiquitous, and the Beta [@ferrari2004; @smithson2006] and Kumaraswamy
[@kumaraswamy1980; @jones2009] distributions are the standard tools for them.
Both struggle with samples that are simultaneously asymmetric, heavy-tailed and
concentrated near a boundary. The GKw family embeds both as special cases within
a five-parameter hierarchy, so an analyst can start from a two-parameter model
and adopt extra parameters only when a likelihood ratio test justifies them.

That workflow needs three things the existing ecosystem does not supply
together: every member of the hierarchy under one interface, exact derivatives of
each log-likelihood, and numerics that survive the boundary. The third is not a
detail. For $x = 10^{-7}$ and $\alpha = 3.5$, the quantity $1 - x^{\alpha}$
rounds to exactly $1$ in double precision, so the inner factors of the density
collapse to zero and their logarithms are lost. Clamping them at a small constant
instead of using a $\log(1-e^{u})$ formulation [@machler2012] yields
log-likelihoods wrong by thousands of units, which silently corrupts AIC, BIC and
every likelihood ratio test built on them.

# The GKw Family

Let $X \sim \mathrm{GKw}(\alpha,\beta,\gamma,\delta,\lambda)$ on $(0,1)$, with
$\alpha,\beta,\gamma,\lambda > 0$ and $\delta \ge 0$. Writing the three chained
quantities

$$v = 1 - x^{\alpha}, \qquad w = 1 - v^{\beta}, \qquad z = 1 - w^{\lambda},$$

the density and distribution functions are

$$f(x;\boldsymbol{\theta}) = \frac{\lambda\alpha\beta}{B(\gamma,\delta+1)}\,
x^{\alpha-1}\, v^{\beta-1}\, w^{\gamma\lambda-1}\, z^{\delta},
\qquad F(x;\boldsymbol{\theta}) = I_{w^{\lambda}}(\gamma,\delta+1),$$

where $\boldsymbol{\theta} = (\alpha,\beta,\gamma,\delta,\lambda)^{\top}$,
$B(\cdot,\cdot)$ is the beta function and $I_{y}(a,b)$ the regularized incomplete
beta function. For a sample $x_1,\dots,x_n$ the log-likelihood is

$$\ell(\boldsymbol{\theta}) = n\log\frac{\lambda\alpha\beta}{B(\gamma,\delta+1)}
+ \sum_{i=1}^{n}\Big[(\alpha-1)\log x_i + (\beta-1)\log v_i
+ (\gamma\lambda-1)\log w_i + \delta\log z_i\Big].$$

Every score and Hessian entry follows from differentiating these nested
logarithms, so each can be written as a single exponentiated difference of log
quantities, for example $\partial\log w/\partial\alpha = \beta\log(x)\,
\exp(\alpha\log x + (\beta-1)\log v - \log w)$. `gkwdist` evaluates $\log v$,
$\log w$ and $\log z$ through one stable kernel and implements every derivative
in that form, so the score and Hessian stay accurate wherever the log-likelihood
itself does.

The family arises by applying the McDonald (generalized beta) generator to the
Kumaraswamy distribution [@carrasco2010; @mcdonald1984]; it is related to, but
distinct from, the Kumaraswamy-G family [@cordeiro2011; @nadarajah2012]. Six
nested parametric sub-families (plus the degenerate
Uniform(0,1) case at $\alpha=\beta=\gamma=\lambda=1, \delta=0$) follow from
parameter constraints (\autoref{tab:subfamilies}). The McDonald case recovers the generalized beta of
the first kind [@mcdonald1984], and the Beta distribution appears at
$\alpha=\beta=\lambda=1$ as $\mathrm{Beta}(\gamma,\delta+1)$. The Kw, KKw and EKw
members admit closed-form quantiles, so their random generation is direct
inversion.

: GKw sub-family hierarchy. \label{tab:subfamilies}

| Sub-family | Par. | Constraint | Closed quantile |
|:-----------|:----:|:-----------|:---------------:|
| GKw (`gkw`) | 5 | none | No |
| BKw (`bkw`) | 4 | $\lambda=1$ | No |
| KKw (`kkw`) | 4 | $\gamma=1$ | Yes |
| EKw (`ekw`) | 3 | $\gamma=1, \delta=0$ | Yes |
| Mc (`mc`) | 3 | $\alpha=\beta=1$ | No |
| Kw (`kw`) | 2 | $\gamma=1, \delta=0, \lambda=1$ | Yes |
| Beta (`beta_`) | 2 | $\alpha=\beta=\lambda=1$ | No |

# State of the Field

`extraDistr` [@extraDistr] supplies basic Kumaraswamy density, distribution and
quantile functions but no likelihood derivatives. `VGAM` [@yee2015] offers
Kumaraswamy regression via its `kumar()` family and `betareg` [@betareg] covers
Beta regression, but both are regression packages exposing no reusable
distribution-level derivative interface. `gamlss.dist` [@rigby2019] includes Beta
variants, and `unitquantreg` [@unitquantreg] implements quantile regression for
several unit-interval distributions. None covers the GKw hierarchy, and none
exports analytical score and Hessian functions a user can pass to an optimizer.

# Software Design

`gkwdist` is deliberately the distribution layer only. The split was made during
the review of `gkwreg` [@gkwreg], at the reviewers' request, to reduce that
package's complexity; `gkwreg` 2.0.0 moved its `d`/`p`/`q`/`r` functions here and
now imports them, retaining regression with covariates and estimation through
`TMB` [@tmb]. The separation leaves the densities and derivatives usable by anyone
fitting a GKw model with `optim()`, `nlminb()` or their own machinery, and makes
them testable on their own.

The interface has two layers. The 28 `d`/`p`/`q`/`r` functions follow R's
distribution conventions, with the sub-family name as suffix. The 21 likelihood
functions `ll*`, `gr*` and `hs*` share the signature `(par, data)` and return the
negative log-likelihood, its gradient and its Hessian, so they can be passed
unchanged as the objective, gradient and Hessian arguments of R's optimizers.
Each family also has `fi*()`, its expected Fisher information, and `dist_*()`, a
constructor for the `distributional` package. A further export,
`gkwgetstartvalues()`, supplies moment-based starting values.

Each sub-family has its own compiled routines instead of calling the GKw code
with fixed parameters. This avoids evaluating terms that are constant under the
constraint and returns score vectors and Hessians of the sub-family's own
dimension, at the cost of duplicated algebra across the seven families. The six
Kumaraswamy-based families compute $\log v$, $\log w$ and $\log z$ with the same
$\log(1-e^{u})$ helper, and all seven share the parameter and boundary checks in
one header, so the numerical safeguards live in a single place. The theory
vignette derives the GKw score and observed information in full; those of the
sub-families follow by parameter restriction.

# Validation and Performance

Because every sub-family is the GKw distribution with parameters fixed, each
specialized routine has an exact reference: the general GKw routine evaluated at
the constrained point. The test suite exploits this, and it is what keeps the
duplicated algebra consistent. Every gradient component and
every Hessian entry is compared individually against both that reference and
Richardson extrapolation [@numDeriv], rather than through an aggregate norm, over
grids including the degenerate values $\gamma=1$, $\beta=1$, $\lambda=1$,
$\delta=0$ and samples with observations near zero. Those points matter: a mixed
derivative
such as $\partial^{2}\ell/\partial\alpha\,\partial\gamma$ loses its $(\gamma-1)$
factor under differentiation and so does not vanish at $\gamma=1$, precisely
where a guarded implementation is most likely to be wrong. Across 2,000
configurations per family the maximum componentwise error, relative to
$\max(|\text{reference}|, 1)$, of the gradients is $1.3\times10^{-7}$ against Richardson extrapolation and
$2.5\times10^{-13}$ against the GKw reference, and that of the Hessians
$1.1\times10^{-9}$ and $10^{-14}$; log-likelihoods match an independent
log-space reference to $2.1\times10^{-13}$. Densities are additionally checked to integrate to one and to
reproduce base R for the Beta and closed-form Kumaraswamy cases.

At $n = 2\times10^{4}$ the analytical score is about 28 times faster than
Richardson extrapolation and the analytical Hessian about 54 times faster, and
supplying the analytical gradient shortens Kw and EKw maximum likelihood fits
by a factor of 1.5 to 2. In a recovery study of 1,400 fits the optimizer reached
a log-likelihood at least as high as the one at the data-generating parameter in
every replicate, while individual estimates of the four- and
five-parameter members were often far from their true values. This illustrates
the weak identifiability of the larger models directly, and it is why the package
is built to make the parsimonious members easy to fit and compare.

# Research Impact Statement

`gkwdist` is the computational foundation of `gkwreg` [@gkwreg], published in
this journal, which declares it among its imports and relies on it for every
density, distribution and quantile evaluation. The package has been on CRAN since
November 2025 and downloaded more than 6,100 times, currently around 490 times a
month. Development has proceeded publicly since October 2025 across eight tagged
releases, with continuous integration, a changelog, contribution guidelines and
an issue tracker.

# AI Usage Disclosure

Claude (Anthropic) assisted with prose editing of the documentation and this
manuscript, and with the numerical audit that compared each analytical derivative
component against independent references. The distribution theory, the derivations
of the score and Hessian, the C++ implementation and all design decisions are the
author's own. Every AI-assisted output was reviewed and validated by the author,
and the accuracy, speed and recovery figures reported here are reproduced by the script
`inst/paper/reproduce.R` in the repository.

# Acknowledgements

The author thanks Prof. Wagner Hugo Bonat (UFPR) for guidance on statistical
methodology and the R community for feedback during development.

# References
