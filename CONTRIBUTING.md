# Contributing

This is a short guide to working together on the project. It is meant to help, not
to restrict: if something does not fit your situation, use common sense and tell
the others.

## 1. First-time setup

You need Python 3.10 or newer and Git.

```bash
git clone <repository-url>
cd ibnr-reserving
python -m venv .venv
```

Activate the virtual environment:

```bash
source .venv/bin/activate       # Linux, macOS, Windows Git Bash: source .venv/Scripts/activate
.venv\Scripts\Activate.ps1      # Windows PowerShell
```

Install the project together with the development tools (pytest, ruff, mypy):

```bash
python -m pip install -e ".[dev]"
```

Check that everything works:

```bash
pytest
```

From now on, activate the environment (the `activate` line above) every time you open
a new terminal to work on the project.

## 2. Working on an issue

All tasks live in GitHub Issues. They are numbered in the suggested working order
and each one lists the issues it depends on. Before starting the work on any issue,
it is highly recommended to read the issues that are already done
(Project -> IBNR reserving -> status: Done). After selecting the issue, you can
read what it provides and the comments left by the contributors. 

1. **Pick an issue.** Assign yourself or leave a comment that you take it. Several
   people can work on one issue; say in a comment who does which part.
2. **Create a branch from the issue.** Use *Development > Create a branch* in the
   right-hand sidebar of the issue, or from the terminal:

   ```bash
   gh issue develop <issue-number> --checkout
   ```

   Without the GitHub CLI, fetch and check out the branch created on GitHub:

   ```bash
   git fetch
   git checkout <branch-name>
   ```
  **Small issues:** If the issue is small and does not mess up with other files, I recommend working directly on main, no need to open a new branch and creating a pull request for every little update. It's up to you.

3. **Work and commit.** Small commits with a short message in the imperative mood
   are enough, for example `Add validation of triangle shape`.
4. **Open a pull request** into `main` (see section 5). Put `Closes #<issue-number>`
   in the description so that the issue is closed automatically after merging.

Before you start, run `git pull` on `main` and make sure the issues you depend on
are finished.

## 3. Checking your code

Run these commands from the repository root before opening a pull request:

```bash
pytest                      # tests
ruff check .                # style, import order, naming
ruff format --check .       # formatting
mypy src                    # type hints
```

Most style problems can be fixed automatically with `ruff check . --fix` and
`ruff format .`.

## 4. Code guidelines

Nothing exotic, just a few rules that keep the code readable for everyone:

- Everything in the repository (code, comments, documentation, notebooks, commit
  messages) is written in **English**.
- Follow **PEP 8** (style) and **PEP 257** (docstrings). Docstrings use the NumPy
  style.
- Every function signature has **type hints**, every public function has a
  **docstring**.
- Names are **long and descriptive**, without abbreviations
  (`development_factors`, not `dev_f`). The names agreed in `docs/notation.md` are
  preferred.
- Comments tell the story of what happens and why, they do not repeat every line.
  In notebooks, use markdown cells for the same purpose.
- Notebooks must run **from top to bottom** and use **fixed random seeds**.
  Heavy computations belong in `src/`; notebooks only call them.
- Do not commit large data files. Describe how to download them in
  `data/raw/README.md` and add them to `.gitignore`.

## 5. Nothing leftover from AI assistants, unfinished things marked `TO DO:`

If you use an AI assistant, read its output before committing. The repository must
not contain remarks addressed to the person who asked, such as
*"Change the numbers to the results you obtained on your device"* or
*"Replace this with your own value"*.

If something really needs to be edited or filled in later, mark it in the file with
`TO DO:` followed by a short description, for example:

```python
# TO DO: replace the placeholder with the loss ratio chosen in the notebook.
```

This way every open item can be found with `Ctrl+F` (or `git grep "TO DO:"`).

## 6. Pull requests and review

- The pull request template contains a short checklist and a place for your
  doubts. Fill in what applies, delete what does not.
- Please mention in the description what you are unsure about or where a reviewer
  should look more closely (a formula, a modelling choice, a hidden assumption).
- Every pull request gets **at least one review** from a teammate before merging.
  Reviewing means reading the changes, running the code if it makes sense, and
  leaving comments. Keep it friendly and concrete.
- Merge into `main` only when the checks in section 3 pass.

## Questions

If something is unclear, write a comment in the relevant issue or ask the team
directly. Improvements to this file are welcome as well.
