# Package index

## Package Overview

Scope, the nested family hierarchy, and worked estimation workflows

- [`gkwdist`](https://evandeilton.github.io/gkwdist/reference/gkwdist-package.md)
  [`gkwdist-package`](https://evandeilton.github.io/gkwdist/reference/gkwdist-package.md)
  : Generalized Kumaraswamy Distribution Family

## Utility Functions

Helper functions for parameter initialization

- [`gkwgetstartvalues()`](https://evandeilton.github.io/gkwdist/reference/gkwgetstartvalues.md)
  : Estimate Distribution Parameters Using Method of Moments

## distributional Integration

Vectorized constructors and S3 methods for the distributional ecosystem

- [`dist_gkw()`](https://evandeilton.github.io/gkwdist/reference/dist_gkw.md)
  [`dist_bkw()`](https://evandeilton.github.io/gkwdist/reference/dist_gkw.md)
  [`dist_kkw()`](https://evandeilton.github.io/gkwdist/reference/dist_gkw.md)
  [`dist_ekw()`](https://evandeilton.github.io/gkwdist/reference/dist_gkw.md)
  [`dist_mc()`](https://evandeilton.github.io/gkwdist/reference/dist_gkw.md)
  [`dist_kw()`](https://evandeilton.github.io/gkwdist/reference/dist_gkw.md)
  [`dist_beta_()`](https://evandeilton.github.io/gkwdist/reference/dist_gkw.md)
  :

  Generalized Kumaraswamy Family Distributions for `distributional`

## Generalized Kumaraswamy (GKw) - Distribution

Density, CDF, quantile, and random generation (α, β, γ, δ, λ)

- [`dgkw()`](https://evandeilton.github.io/gkwdist/reference/dgkw.md) :
  Density of the Generalized Kumaraswamy Distribution
- [`pgkw()`](https://evandeilton.github.io/gkwdist/reference/pgkw.md) :
  Cumulative Distribution Function (CDF) of the Generalized Kumaraswamy
  Distribution
- [`qgkw()`](https://evandeilton.github.io/gkwdist/reference/qgkw.md) :
  Quantile Function of the Generalized Kumaraswamy Distribution
- [`rgkw()`](https://evandeilton.github.io/gkwdist/reference/rgkw.md) :
  Random Number Generation for the Generalized Kumaraswamy Distribution

## Generalized Kumaraswamy (GKw) - Inference

Log-likelihood, gradient, Hessian, and expected Fisher information

- [`llgkw()`](https://evandeilton.github.io/gkwdist/reference/llgkw.md)
  : Negative Log-Likelihood for the Generalized Kumaraswamy Distribution
- [`grgkw()`](https://evandeilton.github.io/gkwdist/reference/grgkw.md)
  : Gradient of the Negative Log-Likelihood for the GKw Distribution
- [`hsgkw()`](https://evandeilton.github.io/gkwdist/reference/hsgkw.md)
  : Hessian Matrix of the Negative Log-Likelihood for the GKw
  Distribution
- [`figkw()`](https://evandeilton.github.io/gkwdist/reference/figkw.md)
  : Expected Fisher Information Matrix of the Generalized Kumaraswamy
  (GKw) Distribution

## Beta-Kumaraswamy (BKw) - Distribution

Density, CDF, quantile, and random generation (α, β, γ, δ) — GKw with λ
= 1

- [`dbkw()`](https://evandeilton.github.io/gkwdist/reference/dbkw.md) :
  Density of the Beta-Kumaraswamy (BKw) Distribution
- [`pbkw()`](https://evandeilton.github.io/gkwdist/reference/pbkw.md) :
  Cumulative Distribution Function (CDF) of the Beta-Kumaraswamy (BKw)
  Distribution
- [`qbkw()`](https://evandeilton.github.io/gkwdist/reference/qbkw.md) :
  Quantile Function of the Beta-Kumaraswamy (BKw) Distribution
- [`rbkw()`](https://evandeilton.github.io/gkwdist/reference/rbkw.md) :
  Random Number Generation for the Beta-Kumaraswamy (BKw) Distribution

## Beta-Kumaraswamy (BKw) - Inference

Log-likelihood, gradient, Hessian, and expected Fisher information

- [`llbkw()`](https://evandeilton.github.io/gkwdist/reference/llbkw.md)
  : Negative Log-Likelihood for the Beta-Kumaraswamy (BKw) Distribution
- [`grbkw()`](https://evandeilton.github.io/gkwdist/reference/grbkw.md)
  : Gradient of the Negative Log-Likelihood for the BKw Distribution
- [`hsbkw()`](https://evandeilton.github.io/gkwdist/reference/hsbkw.md)
  : Hessian Matrix of the Negative Log-Likelihood for the BKw
  Distribution
- [`fibkw()`](https://evandeilton.github.io/gkwdist/reference/fibkw.md)
  : Expected Fisher Information Matrix of the Beta-Kumaraswamy (BKw)
  Distribution

## Kumaraswamy-Kumaraswamy (KKw) - Distribution

Density, CDF, quantile, and random generation (α, β, δ, λ) — GKw with γ
= 1

- [`dkkw()`](https://evandeilton.github.io/gkwdist/reference/dkkw.md) :
  Density of the Kumaraswamy-Kumaraswamy (KKw) Distribution
- [`pkkw()`](https://evandeilton.github.io/gkwdist/reference/pkkw.md) :
  Cumulative Distribution Function (CDF) of the KKw Distribution
- [`qkkw()`](https://evandeilton.github.io/gkwdist/reference/qkkw.md) :
  Quantile Function of the Kumaraswamy-Kumaraswamy (KKw) Distribution
- [`rkkw()`](https://evandeilton.github.io/gkwdist/reference/rkkw.md) :
  Random Number Generation for the KKw Distribution

## Kumaraswamy-Kumaraswamy (KKw) - Inference

Log-likelihood, gradient, Hessian, and expected Fisher information

- [`llkkw()`](https://evandeilton.github.io/gkwdist/reference/llkkw.md)
  : Negative Log-Likelihood for the KKw Distribution
- [`grkkw()`](https://evandeilton.github.io/gkwdist/reference/grkkw.md)
  : Gradient of the Negative Log-Likelihood for the KKw Distribution
- [`hskkw()`](https://evandeilton.github.io/gkwdist/reference/hskkw.md)
  : Hessian Matrix of the Negative Log-Likelihood for the KKw
  Distribution
- [`fikkw()`](https://evandeilton.github.io/gkwdist/reference/fikkw.md)
  : Expected Fisher Information Matrix of the Kumaraswamy-Kumaraswamy
  (KKw) Distribution

## Exponentiated Kumaraswamy (EKw) - Distribution

Density, CDF, quantile, and random generation (α, β, λ) — GKw with γ =
1, δ = 0

- [`dekw()`](https://evandeilton.github.io/gkwdist/reference/dekw.md) :
  Density of the Exponentiated Kumaraswamy (EKw) Distribution
- [`pekw()`](https://evandeilton.github.io/gkwdist/reference/pekw.md) :
  Cumulative Distribution Function (CDF) of the EKw Distribution
- [`qekw()`](https://evandeilton.github.io/gkwdist/reference/qekw.md) :
  Quantile Function of the Exponentiated Kumaraswamy (EKw) Distribution
- [`rekw()`](https://evandeilton.github.io/gkwdist/reference/rekw.md) :
  Random Number Generation for the Exponentiated Kumaraswamy (EKw)
  Distribution

## Exponentiated Kumaraswamy (EKw) - Inference

Log-likelihood, gradient, Hessian, and expected Fisher information

- [`llekw()`](https://evandeilton.github.io/gkwdist/reference/llekw.md)
  : Negative Log-Likelihood for the Exponentiated Kumaraswamy (EKw)
  Distribution
- [`grekw()`](https://evandeilton.github.io/gkwdist/reference/grekw.md)
  : Gradient of the Negative Log-Likelihood for the EKw Distribution
- [`hsekw()`](https://evandeilton.github.io/gkwdist/reference/hsekw.md)
  : Hessian Matrix of the Negative Log-Likelihood for the EKw
  Distribution
- [`fiekw()`](https://evandeilton.github.io/gkwdist/reference/fiekw.md)
  : Expected Fisher Information Matrix of the Exponentiated Kumaraswamy
  (EKw) Distribution

## McDonald (MC) - Distribution

Density, CDF, quantile, and random generation (γ, δ, λ) — GKw with α = β
= 1

- [`dmc()`](https://evandeilton.github.io/gkwdist/reference/dmc.md) :
  Density of the McDonald (Mc)/Beta Power Distribution
- [`pmc()`](https://evandeilton.github.io/gkwdist/reference/pmc.md) :
  Cumulative Distribution Function (CDF) of the McDonald (Mc)/Beta Power
  Distribution
- [`qmc()`](https://evandeilton.github.io/gkwdist/reference/qmc.md) :
  Quantile Function of the McDonald (Mc)/Beta Power Distribution
- [`rmc()`](https://evandeilton.github.io/gkwdist/reference/rmc.md) :
  Random Number Generation for the McDonald (Mc)/Beta Power Distribution

## McDonald (MC) - Inference

Log-likelihood, gradient, Hessian, and expected Fisher information

- [`llmc()`](https://evandeilton.github.io/gkwdist/reference/llmc.md) :
  Negative Log-Likelihood for the McDonald (Mc)/Beta Power Distribution
- [`grmc()`](https://evandeilton.github.io/gkwdist/reference/grmc.md) :
  Gradient of the Negative Log-Likelihood for the McDonald (Mc)/Beta
  Power Distribution
- [`hsmc()`](https://evandeilton.github.io/gkwdist/reference/hsmc.md) :
  Hessian Matrix of the Negative Log-Likelihood for the McDonald
  (Mc)/Beta Power Distribution
- [`fimc()`](https://evandeilton.github.io/gkwdist/reference/fimc.md) :
  Expected Fisher Information Matrix of the McDonald (MC) Distribution

## Kumaraswamy (Kw) - Distribution

Density, CDF, quantile, and random generation (α, β) — GKw with γ = 1, δ
= 0, λ = 1

- [`dkw()`](https://evandeilton.github.io/gkwdist/reference/dkw.md) :
  Density of the Kumaraswamy (Kw) Distribution
- [`pkw()`](https://evandeilton.github.io/gkwdist/reference/pkw.md) :
  Cumulative Distribution Function (CDF) of the Kumaraswamy (Kw)
  Distribution
- [`qkw()`](https://evandeilton.github.io/gkwdist/reference/qkw.md) :
  Quantile Function of the Kumaraswamy (Kw) Distribution
- [`rkw()`](https://evandeilton.github.io/gkwdist/reference/rkw.md) :
  Random Number Generation for the Kumaraswamy (Kw) Distribution

## Kumaraswamy (Kw) - Inference

Log-likelihood, gradient, Hessian, and expected Fisher information

- [`llkw()`](https://evandeilton.github.io/gkwdist/reference/llkw.md) :
  Negative Log-Likelihood for the Kumaraswamy (Kw) Distribution
- [`grkw()`](https://evandeilton.github.io/gkwdist/reference/grkw.md) :
  Gradient of the Negative Log-Likelihood for the Kumaraswamy (Kw)
  Distribution
- [`hskw()`](https://evandeilton.github.io/gkwdist/reference/hskw.md) :
  Hessian Matrix of the Negative Log-Likelihood for the Kw Distribution
- [`fikw()`](https://evandeilton.github.io/gkwdist/reference/fikw.md) :
  Expected Fisher Information Matrix of the Kumaraswamy (Kw)
  Distribution

## Beta - Distribution

Density, CDF, quantile, and random generation (γ, δ) — GKw with α = β =
λ = 1; Beta(γ, δ+1)

- [`dbeta_()`](https://evandeilton.github.io/gkwdist/reference/dbeta_.md)
  : Density of the Beta Distribution (gamma, delta+1 Parameterization)
- [`pbeta_()`](https://evandeilton.github.io/gkwdist/reference/pbeta_.md)
  : Cumulative Distribution Function (CDF) of the Beta Distribution
  (gamma, delta+1 Parameterization)
- [`qbeta_()`](https://evandeilton.github.io/gkwdist/reference/qbeta_.md)
  : Quantile Function of the Beta Distribution (gamma, delta+1
  Parameterization)
- [`rbeta_()`](https://evandeilton.github.io/gkwdist/reference/rbeta_.md)
  : Random Number Generation for the Beta Distribution (gamma, delta+1
  Parameterization)

## Beta - Inference

Log-likelihood, gradient, Hessian, and expected Fisher information

- [`llbeta()`](https://evandeilton.github.io/gkwdist/reference/llbeta.md)
  : Negative Log-Likelihood for the Beta Distribution (gamma, delta+1
  Parameterization)
- [`grbeta()`](https://evandeilton.github.io/gkwdist/reference/grbeta.md)
  : Gradient of the Negative Log-Likelihood for the Beta Distribution
  (gamma, delta+1 Parameterization)
- [`hsbeta()`](https://evandeilton.github.io/gkwdist/reference/hsbeta.md)
  : Hessian Matrix of the Negative Log-Likelihood for the Beta
  Distribution (gamma, delta+1 Parameterization)
- [`fibeta()`](https://evandeilton.github.io/gkwdist/reference/fibeta.md)
  : Expected Fisher Information Matrix of the Beta Distribution
