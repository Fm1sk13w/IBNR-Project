# Chain-ladder method

This note summarizes the deterministic chain-ladder method implemented in
`src/reserving/models/chain_ladder.py`, following Mack (1993), Section 2, England and
Verrall (2002), Section 2.1, and the project notation in [notation.md](notation.md).

## Idea and assumptions

The chain-ladder method forecasts future cumulative payments by assuming that claims
grow by the same proportional factor from one development age to the next across all
accident years.

Following Mack (1993), Section 2, the implicit assumptions are:

1. **Proportional expected growth:** there exist development factors
   $`f_1, \dots, f_{n-1} > 0`$ such that

   ```math
   \mathbb{E}[C_{i,k+1} \mid C_{i,1}, \dots, C_{i,k}] = f_k C_{i,k},
   \qquad 1 \le i \le n, \; 1 \le k \le n - 1.
   ```

2. **Independence between accident years:** the development paths
   $`\{C_{i,1}, \dots, C_{i,n}\}`$ and $`\{C_{j,1}, \dots, C_{j,n}\}`$ for
   $`i \neq j`$ are independent.

In practice, calendar-year effects—such as changing claims inflation, shifts in
settlement speed, or changes in case-reserving practice—can violate these assumptions.

## Formulas

From the observed cumulative payments $`C_{i,k}`$ ($`i + k \le n + 1`$), the
volume-weighted development factor from age $`k`$ to age $`k + 1`$ uses only the
$`n - k`$ accident years observed at both ages:

```math
\widehat{f}_k = \frac{\sum_{j=1}^{n-k} C_{j,k+1}}{\sum_{j=1}^{n-k} C_{j,k}},
\qquad k = 1, \dots, n - 1.
```

Starting from each accident year's latest observed payment $`C_{i,d_i}`$ at age
$`d_i = n + 1 - i`$, future cumulative payments up to development age $`n`$ are
completed recursively:

```math
\widehat{C}_{i,d_i} = C_{i,d_i},
\qquad
\widehat{C}_{i,k} = \widehat{C}_{i,k-1} \widehat{f}_{k-1},
\qquad k = d_i + 1, \dots, n.
```

With an optional `tail_factor` (default `1.0`, meaning no development after age $`n`$),
the estimated ultimate claims, accident-year reserves, and total reserve are

```math
\widehat{C}_{i,\text{ultimate}} = \widehat{C}_{i,n} \cdot \text{tail\_factor},
\qquad
\widehat{R}_i = \widehat{C}_{i,\text{ultimate}} - C_{i,d_i},
\qquad
\widehat{R} = \sum_{i=1}^{n} \widehat{R}_i.
```

## Implementation notes

- `src/reserving/models/chain_ladder.py` provides standalone functions for every step:
  - `estimate_development_factors(triangle)`
  - `complete_cumulative_payments(triangle, development_factors=None)`
  - `compute_ultimate_claims(triangle, development_factors=None, tail_factor=1.0)`
  - `compute_reserves(triangle, development_factors=None, tail_factor=1.0)`
  - `compute_total_reserve(triangle, development_factors=None, tail_factor=1.0)`
- `ChainLadder(tail_factor=1.0)` implements the `ReservingMethod` protocol and returns
  a read-only `ReserveEstimate` with `development_factors` and
  `completed_cumulative_payments` populated so downstream methods (Mack's model,
  Bornhuetter-Ferguson, and the bootstrap) can reuse them directly.
- Because the classical chain-ladder method only produces point estimates, the
  uncertainty fields on `ReserveEstimate` remain `None`.

## Published benchmarks verified in tests

- **GenIns** (Mack 1993, Tables 1 and 2, p. 221): development factors `3.49, 1.75, 1.46, 1.174, 1.104, 1.086, 1.054, 1.077, 1.018` and accident-year reserves `95, 470, 710, 985, 1419, 2178, 3920, 4279, 4626` (in thousands; overall `18,681`).
- **RAA** (England and Verrall 2002, Table 1, p. 464): development factors `2.999, 1.624, 1.271, 1.172, 1.113, 1.042, 1.033, 1.017, 1.009` and accident-year reserves `154, 617, 1636, 2747, 3649, 5435, 10907, 10650, 16339` (overall `52,135`).
