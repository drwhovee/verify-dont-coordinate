# Verify, Don't Coordinate? — replication code

Replication code for Greg W. Hunter, *Verify, Don't Coordinate? Selection, Scoring and Herding in AI Agent Swarms*, working paper, December 2026.

`swarm_wp.py` regenerates every table (`tables/*.tex`) and figure (`figures/*.pdf`) in the paper from fixed random seeds.

## Requirements
Python 3.9+ with NumPy, SciPy and Matplotlib:

    pip install numpy scipy matplotlib

Tested with Python 3.13, NumPy 2.5, SciPy 1.18 and Matplotlib 3.11: a fresh run reproduces every committed table byte for byte and every figure identically.

## Usage

    python swarm_wp.py .

This writes `tables/` and `figures/` in the current directory, plus `tables/numbers.json` with the numbers quoted in the text. A full run takes one and a half to three minutes on a laptop; the two-phase design search (Table 6) and the budget search (Table 10) are the slow steps.

## What each output is
| File | Paper |
|---|---|
| tab_aN.tex | Table 1, expected maximum of N normals |
| tab_mc.tex | Table 2, Monte Carlo check of Proposition 1 |
| tab_beta_rel.tex, fig_beta_N.pdf | Table 3 and Figure 1, Proposition 2 |
| tab_beta_abs.tex, fig_beta_omega.pdf | Table 4 and Figure 2, Proposition 3 |
| tab_hybrid.tex | Two-phase designs |
| tab_reliability.tex | Proposition 5, reliability ceiling |
| tab_naive.tex, fig_invisible.pdf | Proposition 6, informed vs naive swarm size |
| tab_budget.tex | Section 7, budget allocation |
| elast48.tex, elast128.tex | Corollary 1 elasticities |

## License
Code: MIT (see LICENSE).
