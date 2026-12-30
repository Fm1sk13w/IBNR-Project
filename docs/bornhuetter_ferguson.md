# Bornhuetter-Ferguson method

This note summarizes the deterministic Bornhuetter-Ferguson reserving method implemented
in `src/reserving/models/bornhuetter_ferguson.py`, following England and Verrall (2002),
Section 6.2 and Table 31, and the project notation in [notation.md](notation.md).

## Motivation

In the standard chain-ladder method, the reserve for a young accident year multiplies
its latest observed cumulative payment $`C_{i,d_i}`$ by a large cumulative development
factor. When early cumulative payments are small or volatile, small fluctuations at
early development ages get heavily amplified.

The Bornhuetter-Ferguson method stabilizes these estimates by combining:

1. An **external prior estimate** of ultimate claims, $`B_i`$, for each accident year
   $`i = 1, \dots, n`$ (for example, earned premium multiplied by an assumed loss
   ratio).
2. The **payment pattern** learned from the run-off triangle through the chain-ladder
   development factors $`\widehat{f}_1, \dots, \widehat{f}_{n-1}`$.

## Formulas

From the observed cumulative payments $`C_{i,k}`$ ($`i + k \le n + 1`$), the
volume-weighted chain-ladder development factors are

```math
\widehat{f}_k = \frac{\sum_{j=1}^{n-k} C_{j,k+1}}{\sum_{j=1}^{n-k} C_{j,k}},
\qquad k = 1, \dots, n - 1.
```

For accident year $`i`$ with latest observed development age $`d_i = n + 1 - i`$, the
expected proportion of ultimate claims paid to date is

```math
\widehat{p}_i = \left( \text{tail\_factor} \cdot \prod_{k=d_i}^{n-1} \widehat{f}_k \right)^{-1},
```

where the empty product for $`i = 1`$ ($`d_1 = n`$) equals 1 and `tail_factor` defaults
to 1.0 (no development after development age $`n`$).

The Bornhuetter-Ferguson reserve and ultimate claims estimate for accident year $`i`$
are then

```math
\widehat{R}_i^{\mathrm{BF}} = B_i (1 - \widehat{p}_i),
\qquad
\widehat{C}_{i,n}^{\mathrm{BF}} = C_{i,d_i} + \widehat{R}_i^{\mathrm{BF}},
\qquad
\widehat{R}^{\mathrm{BF}} = \sum_{i=1}^{n} \widehat{R}_i^{\mathrm{BF}}.
```

When $`B_i`$ is set equal to the chain-ladder ultimate $`\widehat{C}_{i,n}^{\mathrm{CL}} = C_{i,d_i} / \widehat{p}_i`$,
the Bornhuetter-Ferguson reserve reduces identically to the chain-ladder reserve.

### Completing intermediate future cells

Reversing the vector $`(\widehat{p}_1, \dots, \widehat{p}_n)`$ gives the expected
cumulative paid proportion $`\widehat{p}_{\text{age}}(k)`$ at each development age
$`k = 1, \dots, n`$. Each future cell $`(i, k)`$ with $`d_i < k \le n`$ is filled as

```math
\widehat{C}_{i,k}^{\mathrm{BF}}
= C_{i,d_i} + B_i \bigl(\widehat{p}_{\text{age}}(k) - \widehat{p}_{\text{age}}(d_i)\bigr),
```

which sums to $`C_{i,d_i} + \widehat{R}_i^{\mathrm{BF}}`$ at $`k = n`$ when
`tail_factor = 1.0`.

## Choosing the prior `expected_ultimate_claims`

- **When earned premiums are available** (such as CAS Schedule P), use
  `expected_ultimate_claims_from_premium(earned_premiums, assumed_loss_ratio)` or
  `BornhuetterFerguson.from_premium(...)` to set
  $`B_i = \text{earned\_premium}_i \times \text{assumed\_loss\_ratio}_i`$.
- **For the example triangles (`GenIns` and `RAA`)**, no earned premiums are supplied
  in the published tables, so priors must be chosen explicitly by hand. Following
  England and Verrall (2002), Section 7.11.9 and Table 31, the RAA benchmark uses the
  chain-ladder ultimate claims for accident years 1 through 9 and $`B_{10} = 16{,}000`$
  for accident year 10, yielding a reserve of 14,206 for accident year 10 and an
  overall reserve of 50,002.

## Relationship to Bayesian reserving and limitations

As discussed in England and Verrall (2002), Section 6.3, the chain-ladder and
Bornhuetter-Ferguson methods represent two extremes of a Bayesian credibility model:
chain-ladder places zero prior weight on external information, whereas
Bornhuetter-Ferguson treats the external prior $`B_i`$ as exact for the unobserved
portion of each accident year. Because the classical formulation is deterministic,
`BornhuetterFerguson.estimate` returns `ReserveEstimate` with point estimates only
(`prediction_errors` and variance fields are `None`).

## Implementation notes

- `BornhuetterFerguson` implements the `ReservingMethod` protocol from
  `src/reserving/models/base.py`.
- Development factors are currently computed locally inside
  `src/reserving/models/bornhuetter_ferguson.py`; once issue #9 (`chain_ladder.py`)
  is merged, this helper can be replaced by the shared chain-ladder function.
