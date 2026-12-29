# Notation guide

Our sources describe the same quantities with different letters. This page maps them
to each other and fixes the names used in the code.

- **Our Project**: the notation of the project, used in our documentation.
- **Mack**: T. Mack (1993), *Distribution-free calculation of the standard error of
  chain ladder reserve estimates*.
- **E&V**: P. D. England and R. J. Verrall (2002), *Stochastic claims reserving in
  general insurance*.

## Watch out

The same letter can mean different things:

| Letter | Our Project | Mack | E&V |
|---|---|---|---|
| $`C`$ | cumulative payments | cumulative claims | **incremental** claims |
| $`D`$ | not used | the set of all observed data | **cumulative** claims $`D_{ij}`$ (and, in section 7.2, the set of future cells) |
| $`f`$ | chain-ladder factor $`f_k`$ | chain-ladder factor $`f_k`$ | **individual** factor $`f_{ij}`$ of one accident year |

## Data and predictions

| Quantity | Our Project | Mack | E&V |
|---|---|---|---|
| Number of accident years and development ages | $`n`$ | $`I`$ | $`n`$ |
| Accident (origin) year | $`i`$ | $`i`$ | $`i`$ |
| Development age (delay) | $`k`$ | $`k`$ | $`j`$ |
| Observed cells | $`i + k \le n + 1`$ | $`i + k \le I + 1`$ | $`j \le n - i + 1`$ |
| Latest observed age | $`d_i = n + 1 - i`$ | $`I + 1 - i`$ | $`n - i + 1`$ |
| Cumulative payments | $`C_{i,k}`$ | $`C_{ik}`$ | $`D_{ij}`$ |
| Incremental payments | $`X_{i,k} = C_{i,k} - C_{i,k-1}`$ | not used | $`C_{ij}`$ |
| Latest diagonal | $`C_{i,d_i}`$ | $`C_{i,I+1-i}`$ | $`D_{i,n-i+1}`$ |
| Ultimate claims | $`C_{i,n}`$ | $`C_{iI}`$ | $`U_i = D_{in}`$ |
| Reserve of one accident year | $`R_i`$ | $`R_i`$ | $`R_i`$ |
| Total reserve | $`R`$ | $`R`$ | $`R`$ |
| Estimated reserve of one accident year | $`\widehat{R}_i`$ | $`\widehat{R}_i`$ | $`\widehat{R}_i`$ (section 7.3), $`\widehat{C}_{i+}`$ (section 7.2) |
| Estimated total reserve | $`\widehat{R}`$ | $`\widehat{R}`$ | $`\widehat{R}`$ (section 7.3), $`\widehat{C}_{++}`$ (section 7.2) |
| Development factor from age $`k`$ to $`k+1`$ | $`f_k`$ | $`f_k`$ | $`\lambda_{k+1}`$ |
| Variance parameter from age $`k`$ to $`k+1`$ | $`\sigma_k^2`$ | $`\sigma_k^2`$ | $`\sigma_{k+1}^2`$ |
| Expected ultimate claims from outside the triangle | $`B_i`$ | not used | $`U_i^{BF}`$ |

$`X_{i,k}`$ is our own symbol for incremental payments, with $`X_{i,1} = C_{i,1}`$.

"Ultimate" means the value at age $`n`$, the last age in the triangle. Payments after
that age need a tail factor.

## The index shift

Our Project and Mack label a development factor by the age it **starts from**. E&V
label it by the age it **leads to**:

```math
f_k = \lambda_{k+1}, \qquad \sigma_k^2 \ (\text{Our Project, Mack}) = \sigma_{k+1}^2 \ (\text{E\&V}).
```

For the step from age 9 to age 10:

| Parameter | Our Project and Mack | E&V |
|---|---|---|
| Development factor | $`f_9`$ | $`\lambda_{10}`$ |
| Variance parameter | $`\sigma_9^2`$ | $`\sigma_{10}^2`$ |

The same shift applies to products of factors. The development still to come for
accident year $`i`$ is

```math
\prod_{k=d_i}^{n-1} f_k = \lambda_{n-i+2} \, \lambda_{n-i+3} \cdots \lambda_n .
```

The code always follows Our Project and Mack: the factor stored for development age
$`k`$ describes the step from $`k`$ to $`k+1`$.

## Model parameters that appear only in E&V

| Symbol | Meaning |
|---|---|
| $`\phi`$ | dispersion (scale) parameter of the over-dispersed Poisson and related models |
| $`\phi_j`$ | variance parameter of the Normal approximation to the negative binomial model; it plays the role of $`\sigma_j^2`$ in Mack's model |
| $`m_{ij}`$ | expected incremental payment |
| $`c, \alpha_i, \beta_j`$ | intercept, accident year effect and development age effect in $`\log m_{ij} = c + \alpha_i + \beta_j`$ |
| $`x_i, y_j`$ | expected ultimate claims of accident year $`i`$ and proportion of ultimate claims emerging at age $`j`$ in $`m_{ij} = x_i y_j`$, where $`\sum_{k=1}^{n} y_k = 1`$ |

## Names in the code

Names for one value are singular. Names for arrays or tables are plural.

| Mathematical symbol | Python name |
|---|---|
| $`n`$ | `number_of_accident_years`, `number_of_development_ages` |
| $`i`$ | `accident_year` |
| $`k`$ | `development_age` |
| $`i + k - 1`$ | `calendar_year` |
| $`d_i`$ | `latest_development_ages` |
| $`C_{i,k}`$ | `cumulative_payments` |
| $`X_{i,k}`$ | `incremental_payments` |
| $`C_{i,d_i}`$ | `latest_cumulative_payments` |
| $`C_{i,k+1} / C_{i,k}`$ | `individual_development_factors` |
| $`\widehat{f}_k`$ | `development_factor`, `development_factors` |
| $`\widehat{\sigma}_k^2`$ | `variance_parameters` |
| $`\widehat{C}_{i,k}`$ | `completed_cumulative_payments` |
| $`\widehat{C}_{i,n}`$ | `ultimate_claims` |
| $`\widehat{R}_i`$ | `reserves` |
| $`\widehat{R}`$ | `total_reserve` |
| $`B_i`$ | `expected_ultimate_claims` |
| $`\widehat{p}_i`$ | `expected_paid_proportions` |
| no symbol | `tail_factor` |
| $`m_{ij}`$ | `expected_incremental_payments` |
| $`\phi`$ | `dispersion_parameter` |
| process variance | `process_variance`, `total_process_variance` |
| estimation variance | `estimation_variance`, `total_estimation_variance` |
| mean squared prediction error | `mean_squared_prediction_error` |
| prediction error | `prediction_errors`, `total_prediction_error` |
| simulated values of $`R`$ | `simulated_total_reserves` |

`accident_year` and `development_age` count from 1, as in the formulas. Python arrays
count from 0, so array positions get the names `accident_year_index` and
`development_age_index`:

```python
accident_year_index = accident_year - 1
development_age_index = development_age - 1
```

## Three kinds of uncertainty

A reserve is a forecast of payments that have not happened yet. It can miss for two
reasons, and the third term combines them.

- **Process error** is the randomness of the future itself. Even if we knew the true
  development factors, the actual payments would scatter around their expected values.
- **Estimation error** comes from not knowing the true factors. We estimate them from
  one small triangle, and a different history would have given different estimates.
- **Prediction error** is the total uncertainty of the forecast, with both sources
  together.

The two sources are added as variances, not as standard deviations:

```math
\text{prediction error}^2 = \text{process error}^2 + \text{estimation error}^2 .
```

The squared prediction error is called the *mean squared error of prediction* (MSEP)
by E&V and the *mean squared error* (mse) by Mack.

### "Standard error" has two meanings

- Strictly, the standard error is the square root of the estimation variance only
  (E&V, section 7.1.4).
- Much of the literature, including Mack (1993), uses "standard error" for the whole
  prediction error. Mack's `s.e.` contains both process and estimation error.

In this project we say **prediction error** for the total and **estimation error**
for the part caused by estimating the parameters.

None of these measures covers the risk that the model itself is wrong, or that the
future develops differently from the past (Mack, end of section 4).

## Where to read more

- Mack (1993), sections 2 and 3: assumptions, estimators and the mean squared error.
- E&V, section 2.1: the chain-ladder technique in their notation.
- E&V, section 7.1: process, estimation and prediction variance.
