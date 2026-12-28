"""Exact-test analysis (supervisor feedback 10 Dec 2026, points 4-7; decisions.md 2026-12-10).
Run from the dissertation folder:
  python analysis/analyse_exact.py            # exact tests + sensitivity subsets on the existing runs
  python analysis/analyse_exact.py --peratt   # also compare the per-attempt-seed rerun (B, C, E) with the original runs
  python analysis/analyse_exact.py --demo     # self-test on made-up numbers (checks the exact test against brute force and scipy)
Outputs: results/analysis/exact/*.csv and summary_exact.md. Nothing in results/analysis/ itself is overwritten.

Methods (same as analyse.py except the p-value):
 * Wilcoxon signed-rank on per-problem values averaged over seeds, zero differences dropped, mid-ranks for ties,
   p-value from the EXACT permutation distribution (all 2^n sign patterns of the n non-zero differences, computed by
   dynamic programming). Two-sided p = P(|T - E[T]| >= |T_obs - E[T]|). No non-zero difference -> p = 1.
 * McNemar: exact binomial (as before).
 * Holm over the four planned contrasts (A-B, B-C, C-E, D-E) within each outcome and subset.
Sensitivity subsets (supervisor points 5 and 6): all problems; without HumanEval/39; without 120 and 115; without 39, 120 and 115.
"""
import argparse, itertools, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse as A

OUT = A.RES / "analysis" / "exact"
SUBSETS = {"all": [], "without_39": [39], "without_120_115": [120, 115], "without_39_120_115": [39, 120, 115]}
OUTCOMES = ["solve_rate", "att6", "att7", "att10", "IST", "ST", "RR"]


def exact_signed_rank_p(d):
    """Exact two-sided p-value of the Wilcoxon signed-rank test (zeros dropped, mid-ranks). Returns (p, T_plus, n)."""
    d = np.round(np.asarray(d, float), 9)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0, np.nan, 0
    r2 = np.round(2 * stats.rankdata(np.abs(d))).astype(int)      # doubled mid-ranks are integers
    total = int(r2.sum())
    dist = np.zeros(total + 1); dist[0] = 1.0                      # distribution of the sum of doubled ranks of '+' signs
    for r in r2:
        new = dist.copy(); new[r:] += dist[:total + 1 - r]; dist = new
    dist /= dist.sum()
    t_obs = int(r2[d > 0].sum())
    dev = np.abs(2 * np.arange(total + 1) - total)
    p = float(dist[dev >= abs(2 * t_obs - total)].sum())
    return min(1.0, p), t_obs / 2, n


def wilcoxon_exact_table(wide, name, rng):
    rows = []
    for a, b in A.ALLPAIRS:
        ok = wide[[a, b]].dropna(); x, y = ok[a].to_numpy(), ok[b].to_numpy(); d = x - y
        p, Tp, nz = exact_signed_rank_p(d)
        if nz:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); p_old = stats.wilcoxon(x, y, zero_method="wilcox").pvalue
        else:
            p_old = 1.0
        lo, hi = A.boot_ci(lambda i: (x[i] - y[i]).mean(), len(x), rng) if len(x) else (np.nan, np.nan)
        rows.append(dict(outcome=name, pair=f"{a}-{b}", planned=(a, b) in A.PLANNED, n_problems=len(x), n_nonzero=nz,
                         mean_first=x.mean() if len(x) else np.nan, mean_second=y.mean() if len(x) else np.nan,
                         mean_diff=d.mean() if len(x) else np.nan, ci_lo=lo, ci_hi=hi,
                         T_plus=Tp, p_approx_old=p_old, p_exact=p))
    t = pd.DataFrame(rows); idx = t.index[t.planned]
    t["p_holm_exact"] = np.nan; t.loc[idx, "p_holm_exact"] = A.holm(t.loc[idx, "p_exact"])
    return t


def all_wilcoxon(f, exclude, rng):
    f = f[~f.task_id.isin([f"HumanEval/{i}" for i in exclude])]
    tabs = [wilcoxon_exact_table(A.avg_over_seeds(f, "solved5"), "solve_rate", rng)]
    for col in OUTCOMES[1:]:
        tabs.append(wilcoxon_exact_table(A.avg_over_seeds(f, col), col, rng))
    return pd.concat(tabs, ignore_index=True)


def mcnemar_tables(pp, exclude):
    m = pp[(pp.seed == 1) & ~pp.task_id.isin([f"HumanEval/{i}" for i in exclude])]
    rows = []
    for k in (3, 5):
        piv = m.pivot(index="task_id", columns="condition", values=f"solved{k}")[A.CONDS]
        for a, b in A.ALLPAIRS:
            x, y = piv[a].to_numpy(), piv[b].to_numpy()
            bb, cc = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
            rows.append(dict(outcome=f"pass@{k}", pair=f"{a}-{b}", planned=(a, b) in A.PLANNED, n_problems=len(x),
                             only_first=bb, only_second=cc, p_exact=A.mcnemar_exact(bb, cc)))
    t = pd.DataFrame(rows); t["p_holm_exact"] = np.nan
    for o in t.outcome.unique():
        idx = t.index[(t.outcome == o) & t.planned]
        t.loc[idx, "p_holm_exact"] = A.holm(t.loc[idx, "p_exact"])
    return t


def fmt(t):
    try:
        return t.to_markdown(index=False, floatfmt=".3f")
    except Exception:
        return t.to_string(index=False, float_format=lambda v: f"{v:.3f}")


def load_peratt():
    parts = [pd.read_csv(A.RES / f"peratt_failing_r{r}.csv") for r in range(1, 6)
             if (A.RES / f"peratt_failing_r{r}.csv").exists()]
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True)
    d["code"] = d["llm_response"].map(lambda r: A.norm(A.extract_code(r)))
    return d


def peratt_comparison(d_orig, d_new):
    """Original (one seed per run) vs per-attempt seeds, conditions B, C, E, on the 18 problems."""
    keep = ["B", "C", "E"]
    out, tabs = [], []
    for name, d in (("original_same_seed", d_orig), ("per_attempt_seed", d_new)):
        f = A.per_problem_values(A.per_problem(d)); f = f[f.condition.isin(keep)]
        runs = f.groupby("condition").agg(runs=("solved5", "size"), solved_runs=("solved5", "sum"),
                                          pairs=("n_pairs", "sum"), same_code_pairs=("n_same_code", "sum"))
        runs["solve_rate"] = runs.solved_runs / runs.runs
        runs["IST_pooled"] = runs.same_code_pairs / runs.pairs
        runs.insert(0, "version", name); out.append(runs.reset_index())
        for col in ("solve_rate", "IST", "att6"):
            wide = f.groupby(["task_id", "condition"])["solved5" if col == "solve_rate" else col].mean().unstack("condition")[keep]
            for a, b in (("B", "C"), ("C", "E")):
                ok = wide[[a, b]].dropna(); p, Tp, nz = exact_signed_rank_p((ok[a] - ok[b]).to_numpy())
                tabs.append(dict(version=name, outcome=col, pair=f"{a}-{b}", n_problems=len(ok), n_nonzero=nz,
                                 mean_first=ok[a].mean(), mean_second=ok[b].mean(), p_exact=p))
    return pd.concat(out, ignore_index=True), pd.DataFrame(tabs)


def demo():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = int(rng.integers(1, 15)); d = rng.integers(-6, 7, n).astype(float)
        p, _, nz = exact_signed_rank_p(d)
        d2 = d[d != 0]
        if len(d2) == 0:
            assert p == 1.0; continue
        r = stats.rankdata(np.abs(d2)); tot = r.sum(); obs = r[d2 > 0].sum()
        ts = np.array([sum(rr for rr, s in zip(r, signs) if s) for signs in itertools.product([0, 1], repeat=len(d2))])
        brute = np.mean(np.abs(ts - tot / 2) >= abs(obs - tot / 2) - 1e-9)
        assert abs(p - brute) < 1e-9, (d, p, brute)
        if len(set(np.abs(d2))) == len(d2):
            assert abs(p - stats.wilcoxon(d2, method="exact").pvalue) < 1e-9
    assert exact_signed_rank_p([1.0])[0] == 1.0 and exact_signed_rank_p([0, 0, 0])[0] == 1.0
    print("demo OK: exact signed-rank p equals brute-force enumeration (200 random cases, with ties) and scipy's exact test (no ties); one differing problem gives p = 1.0")


def main(peratt=False):
    OUT.mkdir(parents=True, exist_ok=True)
    d = A.load(); pp = A.per_problem(d); f = A.per_problem_values(pp)
    md = ["# Exact-test analysis (generated by analysis/analyse_exact.py)\n",
          "Exact sign-flip permutation p-values for the signed-rank statistic (zero differences dropped, mid-ranks), exact McNemar. "
          "Holm over the four planned contrasts within each outcome and subset. `p_approx_old` = scipy's earlier large-sample p, "
          "kept for comparison only. Bootstrap CIs (in the csv files): 10,000 resamples over problems, seed %d.\n" % A.BOOT_SEED]
    allw, body = [], []
    for name, ex in SUBSETS.items():
        rng = np.random.default_rng(A.BOOT_SEED)
        w = all_wilcoxon(f, ex, rng); w.insert(0, "subset", name); allw.append(w)
        w.to_csv(OUT / f"wilcoxon_exact_{name}.csv", index=False)
        mc = mcnemar_tables(pp, ex); mc.to_csv(OUT / f"mcnemar_exact_{name}.csv", index=False)
        body.append(f"\n## Subset: {name} (excluded HumanEval problems: {ex or 'none'})\n")
        body.append("### 18 failing problems, planned contrasts, exact Wilcoxon\n```\n" +
                    fmt(w[w.planned].drop(columns=["subset", "planned", "ci_lo", "ci_hi", "T_plus"])) + "\n```\n")
        body.append("### Main run (seed 1), planned contrasts, exact McNemar\n```\n" + fmt(mc[mc.planned].drop(columns=["planned"])) + "\n```\n")
    big = pd.concat(allw, ignore_index=True); big.to_csv(OUT / "wilcoxon_exact_all_subsets.csv", index=False)
    cols = ["outcome", "pair", "n_nonzero", "p_approx_old", "p_exact", "p_holm_exact"]
    chg = big[big.planned & (np.abs(big.p_exact - big.p_approx_old) > 0.0005) & (big.subset == "all")][cols]
    chg.to_csv(OUT / "old_vs_exact_all.csv", index=False)
    md.append("\n## Planned contrasts whose p changes when the exact test replaces the approximation (all problems)\n```\n" + fmt(chg) + "\n```\n")
    md += body
    if peratt:
        dn = load_peratt()
        if dn is None:
            md.append("\n## Per-attempt-seed rerun\nNo results/peratt_failing_r*.csv yet: run agent/src/run_perattempt.py first.\n")
            print("no per-attempt-seed files found")
        else:
            runs, tests = peratt_comparison(d, dn)
            runs.to_csv(OUT / "peratt_vs_original_runs.csv", index=False); tests.to_csv(OUT / "peratt_vs_original_tests.csv", index=False)
            md.append(f"\n## Per-attempt-seed rerun vs original (B, C, E; {dn.seed.nunique()} repeat(s) found)\n```\n" + fmt(runs) + "\n```\n```\n" + fmt(tests) + "\n```\n")
    (OUT / "summary_exact.md").write_text("\n".join(md))
    print((OUT / "summary_exact.md").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--peratt", action="store_true"); ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    demo() if a.demo else main(a.peratt)
