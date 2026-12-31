# Documentation

Methodology notes, derivations and design decisions belong in this directory.

- [Notation guide](notation.md): the symbols used by our sources, the names used in the
  code and the kinds of uncertainty.
- [Chain-ladder method](chain_ladder.md): assumptions, development factors,
  reserve calculations and implementation.
- [Mack's model](mack_model.md): variance estimation, process and estimation
  uncertainty, and individual prediction errors.
- [Bornhuetter-Ferguson method](bornhuetter_ferguson.md): combining external
  prior ultimate claims with chain-ladder development factors.
- [Bootstrap for chain-ladder](bootstrap.md): two-stage residual resampling and
  process-error simulation for predictive reserve distributions.
- [Over-dispersed Poisson GLM](odp_glm.md): log-linear quasi-Poisson model,
  negative increment handling, and analytic prediction errors.
