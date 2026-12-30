# Mack's model: individual prediction errors

## Purpose and assumptions

Mack's distribution-free model retains the chain-ladder point estimates
and adds estimates of their uncertainty. Different accident-year paths are
assumed independent. Using the notation in [notation.md](notation.md), the
conditional moments of cumulative claims are

$$
\mathbb E[C_{i,k+1}\mid\mathcal F_{i,k}]=f_k C_{i,k},
\qquad
\operatorname{Var}(C_{i,k+1}\mid\mathcal F_{i,k})
=\sigma_k^2 C_{i,k}.
$$

No particular probability distribution is assumed. The implementation uses
positive cumulative weights and development factors; a negative incremental
claim does not by itself violate this requirement.

## Variance parameter estimation

The individual development factors are $C_{i,k+1}/C_{i,k}$. With the
volume-weighted factors from [chain-ladder](chain_ladder.md), Mack (1993),
Section 3, estimates the variance parameters by

$$
\widehat{\sigma}_k^2 =
\frac{1}{n-k-1}\sum_{i=1}^{n-k} C_{i,k}
\left(\frac{C_{i,k+1}}{C_{i,k}}-\widehat f_k\right)^2,
\qquad k=1,\ldots,n-2.
$$

Only one observed pair remains at the last development step, so the residual
variance cannot be estimated from that step alone. The default extrapolation
is Mack's minimum rule:

$$
\widehat{\sigma}_{n-1}^2 =
\min\left(
\frac{(\widehat{\sigma}_{n-2}^2)^2}{\widehat{\sigma}_{n-3}^2},
\widehat{\sigma}_{n-2}^2,\widehat{\sigma}_{n-3}^2
\right).
$$

If either previous component is zero, the implementation returns zero. This
convention avoids division by zero. The rule needs two previously estimated
components, so for a triangle with fewer than four ages, an explicit final
variance parameter must be supplied. The optional argument
*last_variance_parameter* also permits reproduction of published benchmarks
that use a different final-variance assumption.

## Process and estimation uncertainty

Let $d_i=n+1-i$, and let $S_k=\sum_{j=1}^{n-k}C_{j,k}$ denote the sum of
observed cumulative payments paired at ages $k$ and $k+1$.
With no tail adjustment, the two components of Mack's Theorem 3 are

$$
\widehat{\operatorname{Var}}_{\mathrm{process}}(R_i)
=\widehat C_{i,n}^{\,2}
\sum_{k=d_i}^{n-1}\frac{\widehat{\sigma}_k^2}
{\widehat f_k^{\,2}\widehat C_{i,k}},
$$

$$
\widehat{\operatorname{Var}}_{\mathrm{estimation}}(\widehat R_i)
=\widehat C_{i,n}^{\,2}
\sum_{k=d_i}^{n-1}\frac{\widehat{\sigma}_k^2}
{\widehat f_k^{\,2}S_k}.
$$

The first component describes randomness in future payments; the second
describes uncertainty from estimating the development factors. The estimated
mean squared prediction error is their sum, and the prediction error is its
square root:

$$
\widehat{\operatorname{PE}}_i =
\sqrt{\widehat{\operatorname{Var}}_{\mathrm{process}}(R_i)
+\widehat{\operatorname{Var}}_{\mathrm{estimation}}(\widehat R_i)}.
$$

Both sums are empty for the oldest accident year, which has no outstanding
development in the no-tail model.

## Implementation and benchmarks

Mack.estimate reuses ChainLadder().estimate(triangle), estimates the variance
parameters, calculates the two variance components separately, and returns a
new read-only ReserveEstimate with the individual prediction errors.

The tests compare GenIns with Mack (1993), Table 3, and RAA with England and
Verrall (2002), Table 13. The latter uses the variance for the step from age
7 to age 8 as the final component (England and Verrall label it by the
destination age, 8). This value is calculated from the data rather than
taken from the rounded variance in the paper. A small triangle checks the
separate process and estimation calculations.

The individual prediction errors cannot be added to obtain the overall
prediction error, because common estimated factors induce dependencies.
The total variance fields and total prediction error remain unset until
the covariance adjustment is implemented in issue #11. The model also does
not account for tail uncertainty or structural changes in claims development.

## References

- Mack, T. (1993). *Distribution-free calculation of the standard error of chain
  ladder reserve estimates*. ASTIN Bulletin, 23(2), 213–225. Section 3 and
  Theorem 3, Table 3. [DOI](https://doi.org/10.2143/AST.23.2.2005092).
- England, P. D., & Verrall, R. J. (2002). *Stochastic claims reserving in general
  insurance*. British Actuarial Journal, 8(3), 443–518. Section 7.5,
  Tables 12–14. [DOI](https://doi.org/10.1017/S1357321700003809).
