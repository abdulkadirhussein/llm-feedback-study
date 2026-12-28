"""Leakage sensitivity (supervisor point 5; decisions.md 2026-12-21). Run from the dissertation folder.
Leaked problems = problems with at least one E message coded 1 by both coders in results/leakage50_agreement.csv.
Repeats the planned exact Wilcoxon contrasts on the 18 failing problems without them. EXPLORATORY, low power."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse as A
import analyse_exact as X

ag = pd.read_csv(A.RES / "leakage50_agreement.csv")
assert (ag.abdul == ag.coder2).all()
leaked = sorted(int(t.split("/")[1]) for t in ag[ag.abdul == 1].task_id.unique())
d = A.load(); f = A.per_problem_values(A.per_problem(d))
rng = np.random.default_rng(A.BOOT_SEED)
print("leaked problems:", leaked, "| failing set size:", f.task_id.nunique())
out = []
for name, ex in (("all", []), ("without_leaked", leaked)):
    w = X.all_wilcoxon(f, ex, np.random.default_rng(A.BOOT_SEED)); w.insert(0, "subset", name); out.append(w)
big = pd.concat(out); big.to_csv(A.RES / "analysis" / "exact" / "wilcoxon_leakage_sensitivity.csv", index=False)
show = big[big.planned & big.outcome.isin(["solve_rate", "att6", "IST", "RR"])]
print(X.fmt(show[["subset", "outcome", "pair", "n_problems", "n_nonzero", "mean_first", "mean_second", "mean_diff", "p_exact", "p_holm_exact"]]))
