# Instructions for AI assistants

This file gives context to AI assistants working with this repository. People should
read `README.md` and `CONTRIBUTING.md`.

## Project

Claims reserving (IBNR): chain-ladder, Mack's model, Bornhuetter-Ferguson, bootstrap
and over-dispersed Poisson GLM, followed by backtesting and studies of claims
inflation and settlement speed.

## Required sources

The work is based on two articles:

1. T. Mack (1993), *Distribution-free calculation of the standard error of chain
   ladder reserve estimates*, ASTIN Bulletin 23(2), doi:10.2143/AST.23.2.2005092.
2. P. D. England and R. J. Verrall (2002), *Stochastic claims reserving in general
   insurance*, British Actuarial Journal 8(3), doi:10.1017/S1357321700003809.

If a task involves formulas, methods or published numbers and you do not have both
articles as sources, tell the user which one is missing and ask for it before
continuing. Do not reconstruct formulas or reference values from memory.

If the user refers to any file that you cannot open, stop and say so.

## Before you start

- Read `README.md`, `CONTRIBUTING.md` and `docs/notation.md`.
- The same letter means different things in the two articles. Follow
  `docs/notation.md` for symbols and Python names.
- Check what already exists in the repository. If it is unclear whether an earlier
  change has been applied, ask the user.

## Rules for code and files

- Everything in the repository is written in English.
- Follow PEP 8 and PEP 257, with NumPy style docstrings and type hints on every
  function signature.
- Use long, descriptive names without abbreviations.
- Comments and notebook markdown cells explain what happens and why, without
  repeating every line.
- Do not put remarks addressed to the user into project files. Explain such things
  in the conversation. Mark items that still need work with `TO DO:`.
- Notebooks run from top to bottom and use fixed random seeds.

## Checks

```bash
ruff check .
ruff format --check .
mypy src
pytest
```
