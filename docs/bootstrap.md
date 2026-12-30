# Bootstrap for chain-ladder

This note summarizes the two-stage over-dispersed Poisson bootstrap implemented in
`src/reserving/models/bootstrap.py`, following England and Verrall (2002), Section 8.2
and Appendix 3 (pp. 517–518), and the project notation in [notation.md](notation.md).

## Goal

Analytic methods such as Mack's model and the over-dispersed Poisson GLM provide a mean
reserve and a prediction error (the first two moments). The bootstrap produces a full
predictive distribution of possible reserve outcomes, from which percentiles (such as the
75th, 90th, 95th, or 99th) and skewness can be evaluated directly.

## Algorithm (England and Verrall, Appendix 3)

Given an $`n \times n`$ run-off triangle with $`n \ge 3`$, observed cumulative payments
$`C_{i,k}`$, and observed incremental payments $`X_{i,k}`$ for $`i + k \le n + 1`$:

1. **Chain-ladder development factors:** Estimate $`\widehat{f}_1, \dots, \widehat{f}_{n-1}`$
   using `estimate_development_factors` from `src/reserving/models/chain_ladder.py`.
2. **Fitted past payments (backwards recursion):** Start from the observed cumulative
   payments on the latest diagonal, $`\widehat{C}_{i,d_i} = C_{i,d_i}`$ where
   $`d_i = n + 1 - i`$, and work backwards:

   ```math
   \widehat{C}_{i,k} = \frac{\widehat{C}_{i,k+1}}{\widehat{f}_k},
   \qquad k = d_i - 1, \dots, 1.
   ```

   Differencing along development ages gives the fitted past incremental payments
   $`\widehat{m}_{i,k}`$, which match the fitted means of the over-dispersed Poisson
   chain-ladder GLM. Every observed $`\widehat{m}_{i,k}`$ must be strictly positive.
3. **Pearson residuals, dispersion parameter, and bias adjustment:** For each observed
   cell $`(i, k)`$,

   ```math
   r_{i,k}^{(P)} = \frac{X_{i,k} - \widehat{m}_{i,k}}{\sqrt{\widehat{m}_{i,k}}}.
   ```

   With $`N_{\text{obs}} = \frac{1}{2}n(n+1)`$ observed cells and $`p = 2n - 1`$
   parameters (degrees of freedom $`\text{df} = N_{\text{obs}} - p = \frac{1}{2}n(n+1) - 2n + 1`$),
   the Pearson dispersion parameter and adjusted residuals are

   ```math
   \widehat{\phi} = \frac{\sum_{i+k \le n+1} \bigl(r_{i,k}^{(P)}\bigr)^2}{\text{df}},
   \qquad
   r_{i,k}^{\text{adj}} = \sqrt{\frac{N_{\text{obs}}}{\text{df}}} \, r_{i,k}^{(P)}.
   ```

4. **Simulation loop (repeated $`N`$ times):**
   - Resample $`N_{\text{obs}}`$ adjusted residuals with replacement to form $`r_{i,k}^*`$.
   - Invert the Pearson residual formula to create pseudo-incremental payments
     $`X_{i,k}^* = r_{i,k}^* \sqrt{\widehat{m}_{i,k}} + \widehat{m}_{i,k}`$ and cumulate
     them into pseudo-cumulative payments $`C_{i,k}^*`$.
   - Refit chain-ladder development factors $`\widehat{f}_k^*`$ on $`C_{i,k}^*`$, project
     the future cumulative triangle from the pseudo latest diagonal, and difference to
     obtain projected future incremental payments $`\widetilde{m}_{i,k}`$.
   - Add process error by simulating each future cell from a distribution with mean
     $`\widetilde{m}_{i,k}`$ and variance $`\widehat{\phi} \widetilde{m}_{i,k}`$.
   - Sum simulated future payments by accident year and overall.
5. **Summary:** The sample means across iterations estimate `reserves` and
   `total_reserve`, the sample standard deviations (`ddof=1`) estimate
   `prediction_errors` and `total_prediction_error`, and all simulated totals are stored
   in `ReserveEstimate.simulated_total_reserves`.

## Implementation choices

- **Corner cells:** Cells $`(1, n)`$ and $`(n, 1)`$ are uniquely determined by their
  column and row parameters, so their residuals are identically 0. We keep all
  $`N_{\text{obs}}`$ cells in the resampling pool so that the Appendix 3 scaling factor
  $`\sqrt{N_{\text{obs}} / \text{df}}`$ makes the average squared resampled residual
  equal $`\widehat{\phi}`$ exactly.
- **Process distribution:** Future incremental payments are drawn from a Gamma
  distribution with `shape = mean / dispersion_parameter` and
  `scale = dispersion_parameter`, matching the over-dispersed Poisson mean and variance.
  When a volatile pseudo-triangle produces a negative projected increment
  $`\widetilde{m}_{i,k} < 0`$, a signed Gamma draw
  $`-\mathrm{Gamma}(|\widetilde{m}_{i,k}| / \widehat{\phi},\ \widehat{\phi})`$ is used
  so the conditional mean stays $`\widetilde{m}_{i,k}`$ instead of biasing reserves
  upward by clamping negatives to zero.
- **Reproducibility:** `BootstrapChainLadder` accepts an integer seed or a
  `numpy.random.Generator` via `random_seed`.
- **Percentiles:** `compute_reserve_percentiles` returns the Table 34 percentiles
  (1st, 5th, 10th, 25th, 50th, 75th, 90th, 95th, and 99th) by default.

## Benchmark

On the RAA triangle (England and Verrall 2002, Tables 33–34, p. 497), the deterministic
chain-ladder reserve is 52,135, the published 1,000-iteration bootstrap mean is 53,210,
and the published bootstrap prediction error is 19,267 (analytic ODP value 18,193).
