# IBNR Reserving: Chain-Ladder and Stochastic Claims Reserving

[![CI](https://github.com/Fm1sk13w/IBNR-Project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Fm1sk13w/IBNR-Project/actions/workflows/ci.yml)

## Project goal

*IBNR* means incurred but not reported. A paid-claims triangle is used to estimate
all outstanding payments, including reported but unsettled claims. This project
studies how such reserves are estimated and how uncertain these estimates are.

Let $C_{i,k}$ denote cumulative payments for accident year $i$ at development age
$k$, observed for $i + k \le n + 1$, and let $d_i = n + 1 - i$. The chain-ladder
method predicts

$$
\widehat{f}_k = \frac{\sum_{j=1}^{n-k} C_{j,k+1}}{\sum_{j=1}^{n-k} C_{j,k}},
\qquad
\widehat{C}_{i,n} = C_{i,d_i} \prod_{k=d_i}^{n-1} \widehat{f}_k,
\qquad
\widehat{R}_i = \widehat{C}_{i,n} - C_{i,d_i},
\qquad
\widehat{R} = \sum_i \widehat{R}_i .
$$

Mack's model assumes independent accident-year paths and the conditional moments

$$
\mathbb{E}[C_{i,k+1} \mid \mathcal{F}_{i,k}] = f_k C_{i,k},
\qquad
\mathrm{Var}(C_{i,k+1} \mid \mathcal{F}_{i,k}) = \sigma_k^2 C_{i,k},
$$

and yields an estimate of the mean squared prediction error that includes process
and estimation uncertainty. Shared development factors introduce cross terms in the
error of the total reserve. Other approaches considered are bootstrap prediction,
overdispersed-Poisson GLMs for incremental claims, and Bornhuetter-Ferguson
reserves $\widehat{R}_i^{\mathrm{BF}} = B_i (1 - \widehat{p}_i)$, where $B_i$ is an
external expected ultimate and
$`\widehat{p}_i = \left(\prod_{k=d_i}^{n-1} \widehat{f}_k\right)^{-1}`$ is the
estimated paid proportion. A tail factor is needed if age $n$ is not ultimate.

### Project directions

1. Compare reserve estimates and their uncertainty across methods.
2. Backtest by hiding future development and comparing it with predictions.
3. Investigate the effect of inflation and changing settlement speed.

### Example data

- `ChainLadder::GenIns` or `RAA` (R package `ChainLadder`) for small triangles.
- CAS Schedule P, which includes later development and allows retrospective testing.

### Starting references

- T. Mack (1993). Distribution-free calculation of the standard error of chain ladder
  reserve estimates. *ASTIN Bulletin* 23(2), 213-225.
  [doi:10.2143/AST.23.2.2005092](https://doi.org/10.2143/AST.23.2.2005092)
- P. D. England and R. J. Verrall (2002). Stochastic Claims Reserving in General
  Insurance. *British Actuarial Journal* 8(3), 443-518.
  [doi:10.1017/S1357321700003809](https://doi.org/10.1017/S1357321700003809)

## Repository structure

```
.
├── .github/              # Pull request template and GitHub Actions workflows
├── data/
│   ├── raw/              # Original, unmodified triangles
│   └── processed/        # Cleaned and transformed data
├── docs/                 # Methodology notes and design documents
├── tests/                 # Tests storage
├── notebooks/            # Exploratory and reporting notebooks
├── reports/figures/      # Figures produced for the final report
└── src/reserving/
    ├── data/             # Triangle loading and validation
    ├── models/           # Chain-ladder, Mack, BF, bootstrap, ODP GLM
    ├── backtesting/      # Retrospective testing of predictions
    ├── analysis/         # Inflation and settlement speed studies
    └── visualization/    # Plotting helpers
```

## Getting started

```bash
git clone <repository-url>
cd ibnr-reserving
python -m venv .venv
source .venv/bin/activate     # Windows Git Bash: source .venv/Scripts/activate
                              # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```
More detailed instructions are in [CONTRIBUTING.md](CONTRIBUTING.md). 

## Basic Git workflow

```bash
git pull
# make your changes
git add .
git commit -m "short description of what changed"
git push
```

## Authors

Franziska Kossatz, Joanna Kusy, Bartosz Łuksza, Filip Miśkiewicz, Tomasz Srebrniak