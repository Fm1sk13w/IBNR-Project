# Chain-ladder method

## Purpose and assumptions

Chain-ladder estimates outstanding claims from a cumulative claims triangle.
It assumes a common development pattern across accident years: the conditional
expected cumulative claims at the next age equal the current cumulative claims
multiplied by an age-specific development factor. Accident-year paths are assumed
independent in Mack's formulation. Changes in inflation, claim handling or
settlement patterns can make historical factors less representative of the future.

The deterministic chain-ladder method produces point estimates, not measures
of prediction uncertainty. Mack's model extends it with a variance structure.

## Calculation

The notation follows [notation.md](notation.md). For an $n$-by-$n$ triangle,
the development factor from age $k$ to $k+1$ is

$$
\widehat f_k =
\frac{\sum_{j=1}^{n-k} C_{j,k+1}}{\sum_{j=1}^{n-k} C_{j,k}},
\qquad k=1,\ldots,n-1.
$$

Only accident years with both ages observed enter each ratio. This is a
volume-weighted estimate, not the unweighted average of individual ratios.

Let $d_i=n+1-i$ denote the latest observed development age for accident year
$i$. Future cumulative payments are predicted recursively:

$$
\widehat C_{i,d_i}=C_{i,d_i},\qquad
\widehat C_{i,k+1}=\widehat C_{i,k}\widehat f_k,
\qquad k=d_i,\ldots,n-1.
$$

The ultimate estimate includes the optional externally supplied tail factor
$t$, which defaults to 1:

$$
\widehat U_i=t\widehat C_{i,n},\qquad
\widehat R_i=\widehat U_i-C_{i,d_i},\qquad
\widehat R=\sum_{i=1}^{n}\widehat R_i.
$$

The tail factor only adjusts ultimate claims; the completed triangle still ends
at development age $n$. With the default tail factor, the oldest accident year
has zero outstanding reserve.

## Implementation

- `estimate_development_factors` uses paired observations and rejects a zero
  denominator.
- `complete_triangle` fills future cells on a copy, preserving observed data.
- `calculate_ultimate_claims`, `calculate_reserves` and
  `calculate_total_reserve` produce the reserve point estimates.
- `ChainLadder.estimate` returns the shared `ReserveEstimate`, including its
  development factors and completed cumulative triangle for reuse by other
  models. Prediction-error and variance fields remain unset.

## Published benchmarks

With no tail adjustment, the tests compare the GenIns factors and reserves
with Mack (1993), Tables 1 and 2, and the RAA factors and reserves with England
and Verrall (2002), Tables 12 and 13. Tolerances reflect the precision printed
in the papers. The GenIns reserve table is in thousands; internal calculations
use the original data units and do not round intermediate values.

## References

- Mack, T. (1993). *Distribution-free calculation of the standard error of chain
  ladder reserve estimates*. ASTIN Bulletin, 23(2), 213–225. Sections 2 and 4.
  [DOI](https://doi.org/10.2143/AST.23.2.2005092).
- England, P. D., & Verrall, R. J. (2002). *Stochastic claims reserving in general
  insurance*. British Actuarial Journal, 8(3), 443–518. Sections 2.1 and 7.5.
  [DOI](https://doi.org/10.1017/S1357321700003809).
