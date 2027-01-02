# Over-dispersed Poisson GLM

This note summarizes the over-dispersed Poisson generalized linear model and its
analytic prediction errors implemented in `src/reserving/models/odp_glm.py`, following
England and Verrall (2002), Sections 2.3 and 7.2 (Equations 7.1 to 7.9), and the
project notation in [notation.md](notation.md).

## Model specification

Incremental payments $`X_{i,k}`$ ($`i + k \le n + 1`$) are modelled as independent
over-dispersed Poisson random variables (Equation 7.1):

```math
\mathbb{E}[X_{i,k}] = m_{i,k},
\qquad
\operatorname{Var}(X_{i,k}) = \phi \, m_{i,k},
```

with a logarithmic link function and a cross-classified linear predictor (Equation 7.3):

```math
\eta_{i,k} = \log(m_{i,k}) = c + \alpha_i + \beta_k,
\qquad \alpha_1 = \beta_1 = 0.
```

Because the row and column sums of fitted incremental payments equal the observed row
and column sums, the predicted future payments reproduce the deterministic
chain-ladder reserves identically whenever all observed row sums are strictly positive
and all development factors are greater than 1.

## Handling negative incremental payments

Following England and Verrall (2002), Section 2.3.5, the model is fitted via the
Poisson quasi-likelihood (`statsmodels.api.GLM` with the Poisson family and log link).
Quasi-likelihood estimation does not require integer or strictly positive individual
observations (Section 2.3.5).

- Isolated negative incremental payments (such as cell `(2, 7) = -103` in the RAA
  triangle) are retained directly without dropping or reweighting them, preserving exact
  equality with the chain-ladder reserves.
- A solution with positive fitted means exists only if all observed accident-year sums
  are strictly positive and all chain-ladder development factors are greater than 1.
  Positive development-age column sums (Section 2.3.2) are necessary but not sufficient.
  `OverDispersedPoissonGLM` raises a `ValueError` when these conditions are violated.

## Over-dispersion parameter $`\phi`$

With $`N_{\text{obs}} = \frac{1}{2}n(n+1)`$ observed cells and $`p = 2n - 1`$
parameters, the residual degrees of freedom are
$`\text{df} = N_{\text{obs}} - p = \frac{1}{2}n(n+1) - 2n + 1`$ (requiring $`n \ge 3`$).
Two dispersion estimators are supported:

- **`dispersion_method="pearson"` (default):**

  ```math
  \widehat{\phi}_{\text{Pearson}}
  = \frac{1}{\text{df}} \sum_{i+k \le n+1} \frac{(X_{i,k} - \widehat{m}_{i,k})^2}{\widehat{m}_{i,k}},
  ```

  which matches the Pearson scale parameter used in the Appendix 3 bootstrap
  (`src/reserving/models/bootstrap.py`).
- **`dispersion_method="deviance"`:**

  ```math
  \widehat{\phi}_{\text{deviance}}
  = \frac{1}{\text{df}} \sum_{i+k \le n+1}
    2 \left( X_{i,k} \log \frac{X_{i,k}}{\widehat{m}_{i,k}} - (X_{i,k} - \widehat{m}_{i,k}) \right),
  ```

  with $`X_{i,k} \log(X_{i,k} / \widehat{m}_{i,k}) = 0`$ whenever $`X_{i,k} \le 0`$.
  This reproduces the dispersion reported in England and Verrall (2002), Tables 2
  and 3 (`1049.8` on RAA, compared to `983.6` under Pearson chi-square; on GenIns the
  two agree to within 0.5%: `52,601` vs. `52,862`).

## Analytic prediction errors (Equations 7.7 to 7.9)

Let $`\Delta`$ denote the set of future cells ($`i + k > n + 1`$), $`\Delta_i`$ the
future cells in accident year $`i`$, $`X_{\text{future}}`$ the design matrix evaluated
at $`\Delta`$, and $`\widehat{\Sigma}_{\theta} = \widehat{\phi} (X_{\text{obs}}^T W X_{\text{obs}})^{-1}`$
the scaled covariance matrix of the fitted parameters. The covariance matrix of the
future linear predictors is

```math
\widehat{\Sigma}_{\eta} = X_{\text{future}} \, \widehat{\Sigma}_{\theta} \, X_{\text{future}}^T.
```

By Taylor expansion of $`\widehat{m}_{i,k} = \exp(\widehat{\eta}_{i,k})`$ (Equations 7.6
to 7.9):

- **Accident-year mean squared error of prediction (Equation 7.8):**

  ```math
  \operatorname{MSEP}[\widehat{R}_i]
  \approx \sum_{k \in \Delta_i} \widehat{\phi} \, \widehat{m}_{i,k}
  + \sum_{k \in \Delta_i} \widehat{m}_{i,k}^2 \operatorname{Var}[\widehat{\eta}_{i,k}]
  + 2 \sum_{\substack{k_1, k_2 \in \Delta_i \\ k_2 > k_1}}
      \widehat{m}_{i,k_1} \widehat{m}_{i,k_2} \operatorname{Cov}[\widehat{\eta}_{i,k_1}, \widehat{\eta}_{i,k_2}].
  ```

- **Total reserve mean squared error of prediction (Equation 7.9):**

  ```math
  \operatorname{MSEP}[\widehat{R}]
  \approx \sum_{(i,k) \in \Delta} \widehat{\phi} \, \widehat{m}_{i,k}
  + \sum_{(i,k) \in \Delta} \widehat{m}_{i,k}^2 \operatorname{Var}[\widehat{\eta}_{i,k}]
  + \sum_{\substack{(i_1, k_1), (i_2, k_2) \in \Delta \\ (i_1, k_1) \neq (i_2, k_2)}}
      \widehat{m}_{i_1, k_1} \widehat{m}_{i_2, k_2}
      \operatorname{Cov}[\widehat{\eta}_{i_1, k_1}, \widehat{\eta}_{i_2, k_2}].
  ```

The second sum runs over ordered pairs, so every covariance already appears twice.
Equation 7.9 as printed in the article has an additional factor of 2 in front of this
sum, which would count each covariance twice and contradict the published Table 3.

In matrix form, the estimation variance terms are evaluated cleanly as
$`\widehat{m}_{\Delta_i}^T \widehat{\Sigma}_{\eta, i} \widehat{m}_{\Delta_i}`$ per
accident year and $`\widehat{m}_{\Delta}^T \widehat{\Sigma}_{\eta} \widehat{m}_{\Delta}`$
in total. Taking square roots gives `prediction_errors` and `total_prediction_error`.

## Published benchmarks verified in tests

- **RAA** (England and Verrall 2002, Tables 2, 3, and 7): all 19 GLM parameter
  estimates match Table 2 to four decimal places; reserves match chain-ladder (`52,135`);
  under `dispersion_method="deviance"`, `dispersion_parameter` is `1049.8` and the
  analytic prediction errors reproduce Table 3 (year 2: `556`, year 10: `12,987`,
  overall: `18,193`).
- **GenIns** (Mack 1993, Table 2): reserves match chain-ladder (`18,681` thousand) and
  the analytic prediction error agrees with the bootstrap standard deviation to within
  about 2%.
