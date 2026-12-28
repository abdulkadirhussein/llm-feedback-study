"""Ch9 analysis. Run from the dissertation folder: python analysis/analyse.py
Inputs: results/full_all_s1.csv (164 problems, seed 1), results/full_failing_s2..s5.csv.
Outputs: results/analysis/*.csv, summary.md, figures/*.png. Plan: decisions.md 2026-11-16 and 2026-11-26."""
import re, json, itertools, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "results" / "analysis"
(OUT / "figures").mkdir(parents=True, exist_ok=True)
CONDS = list("ABCDE"); K = 5; BOOT_SEED = 2026; NBOOT = 10000
PLANNED = [("A", "B"), ("B", "C"), ("C", "E"), ("D", "E")]
ALLPAIRS = list(itertools.combinations(CONDS, 2))
FAILING18 = [10, 26, 33, 39, 75, 93, 95, 115, 120, 121, 127, 129, 130, 132, 134, 141, 145, 163]
FAIL_IDS = [f"HumanEval/{i}" for i in FAILING18]

def extract_code(reply):  # same rule as agent/src/executor.py
    m = re.search(r"```(?:python)?\s*\n(.*?)```", str(reply), re.DOTALL)
    return m.group(1) if m else str(reply)
def norm(code):  # whitespace normalisation: collapse runs of spaces and blank lines, keep comments
    lines = [re.sub(r"[ \t]+", " ", l).strip() for l in code.splitlines()]
    return "\n".join(l for l in lines if l)

def load():
    s1 = pd.read_csv(RES / "full_all_s1.csv")
    parts = [s1] + [pd.read_csv(RES / f"full_failing_s{s}.csv") for s in (2, 3, 4, 5)]
    d = pd.concat(parts, ignore_index=True)
    d["code"] = d["llm_response"].map(lambda r: norm(extract_code(r)))
    return d

def per_problem(d):
    """One row per (seed, condition, problem) with the per-problem quantities of Section 3.6."""
    rows = []
    for (seed, c, t), g in d.groupby(["seed", "condition", "task_id"]):
        g = g.sort_values("attempt"); p = g.passed.to_numpy(); a = g.assertions_passed.to_numpy()
        e = g.error_type.fillna("").to_numpy(); code = g.code.to_numpy(); L = len(g)
        s = int(g.attempt[g.passed == 1].min()) if p.any() else np.inf
        pairs = [j for j in range(L - 1) if p[j] == 0 and p[j + 1] == 0]
        rows.append(dict(seed=seed, condition=c, task_id=t, s=s, L=L,
            solved1=int(s <= 1), solved3=int(s <= 3), solved5=int(s <= 5),
            n_pairs=len(pairs), n_same_err=sum(e[j] == e[j + 1] for j in pairs),
            n_same_code=sum(code[j] == code[j + 1] for j in pairs),
            n_repairs=L - 1, n_regress=sum(a[j] < a[j - 1] for j in range(1, L))))
    return pd.DataFrame(rows)

def rate(x, num, den):
    return x[num].sum() / x[den].sum() if x[den].sum() > 0 else np.nan

def metric_table(pp):
    out = []
    for c in CONDS:
        x = pp[pp.condition == c]; solved = x[x.solved5 == 1]
        out.append(dict(condition=c, n=len(x), pass1=x.solved1.mean(), pass3=x.solved3.mean(), pass5=x.solved5.mean(),
            failure_rate=1 - x.solved5.mean(), mean_attempts_solved=solved.s.mean() if len(solved) else np.nan,
            ST=rate(x, "n_same_err", "n_pairs"), IST=rate(x, "n_same_code", "n_pairs"),
            RR=rate(x, "n_regress", "n_repairs"), both_failed_pairs=int(x.n_pairs.sum())))
    return pd.DataFrame(out)

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1, run)
    return adj

def cohen_h(p1, p2): return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))

def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))

def boot_ci(stat, n, rng):
    """percentile bootstrap over problems; stat(idx) returns the statistic for resampled indices."""
    vals = np.array([stat(rng.integers(0, n, n)) for _ in range(NBOOT)])
    vals = vals[~np.isnan(vals)]
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if len(vals) else (np.nan, np.nan)

# ---------- main run: McNemar on all 164 problems (seed 1) ----------
def main_run(pp):
    m = pp[pp.seed == 1]; rng = np.random.default_rng(BOOT_SEED)
    tabs = {}
    for k in (3, 5):
        piv = m.pivot(index="task_id", columns="condition", values=f"solved{k}")[CONDS]
        rows = []
        for a, b in ALLPAIRS:
            x, y = piv[a].to_numpy(), piv[b].to_numpy()
            bb, cc = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
            lo, hi = boot_ci(lambda i: x[i].mean() - y[i].mean(), len(x), rng)
            rows.append(dict(pair=f"{a}-{b}", planned=(a, b) in PLANNED, only_first=bb, only_second=cc,
                p_exact=mcnemar_exact(bb, cc), diff=x.mean() - y.mean(), ci_lo=lo, ci_hi=hi,
                cohen_h=cohen_h(x.mean(), y.mean())))
        t = pd.DataFrame(rows)
        t["p_holm_planned"] = np.nan
        idx = t.index[t.planned]; t.loc[idx, "p_holm_planned"] = holm(t.loc[idx, "p_exact"])
        tabs[k] = t
    return tabs

# ---------- repeats: per-problem values on the 18 failing problems, averaged over seeds ----------
def per_problem_values(pp):
    f = pp[pp.task_id.isin(FAIL_IDS)].copy()
    f["IST"] = np.where(f.n_pairs > 0, f.n_same_code / f.n_pairs.replace(0, np.nan), np.nan)
    f["ST"] = np.where(f.n_pairs > 0, f.n_same_err / f.n_pairs.replace(0, np.nan), np.nan)
    f["RR"] = np.where(f.n_repairs > 0, f.n_regress / f.n_repairs.replace(0, np.nan), np.nan)
    for v in (6, 7, 10):
        f[f"att{v}"] = np.where(np.isinf(f.s), v, f.s)
    return f

def avg_over_seeds(f, col):
    return f.groupby(["task_id", "condition"])[col].mean().unstack("condition")[CONDS]  # mean skips NaN

def wilcoxon_table(wide, name, rng):
    rows = []
    for a, b in ALLPAIRS:
        ok = wide[[a, b]].dropna(); x, y = ok[a].to_numpy(), ok[b].to_numpy(); d = x - y
        nz = int((d != 0).sum())
        if nz == 0: p = 1.0; W = np.nan
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); r = stats.wilcoxon(x, y, zero_method="wilcox"); p, W = r.pvalue, r.statistic
        lo, hi = boot_ci(lambda i: (x[i] - y[i]).mean(), len(x), rng) if len(x) else (np.nan, np.nan)
        rows.append(dict(outcome=name, pair=f"{a}-{b}", planned=(a, b) in PLANNED, n_problems=len(x), n_nonzero=nz,
            mean_first=x.mean() if len(x) else np.nan, mean_second=y.mean() if len(x) else np.nan,
            mean_diff=d.mean() if len(x) else np.nan, ci_lo=lo, ci_hi=hi, W=W, p=p))
    t = pd.DataFrame(rows); idx = t.index[t.planned]
    t["p_holm_planned"] = np.nan; t.loc[idx, "p_holm_planned"] = holm(t.loc[idx, "p"])
    return t

def figures(mt, f, solve):
    pal = {"A": "#0072B2", "B": "#E69F00", "C": "#009E73", "D": "#CC79A7", "E": "#D55E00"}
    mk = dict(A="o", B="s", C="^", D="D", E="v")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    # 1 pass@k, main run
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for i, c in enumerate(CONDS):  # small horizontal offsets so overlapping conditions (A/D, B/C) stay visible
        r = mt[mt.condition == c].iloc[0]; dx = (i - 2) * .09
        ax.plot([1 + dx, 3 + dx, 5 + dx], [r.pass1 * 100, r.pass3 * 100, r.pass5 * 100], marker=mk[c], color=pal[c], label=c, lw=1.8, ms=5)
    ax.set_ylim(85, 100)  # axis not truncated near the data: the conditions differ by at most 4 of 164 problems
    ax.set_xticks([1, 3, 5]); ax.set_xlabel("k (sequential attempts)"); ax.set_ylabel("% of 164 problems solved within k")
    ax.legend(title="Condition", frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(.5, 1.0), fontsize=8, title_fontsize=8); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "fig1_passk_main_run.png", dpi=200); plt.close(fig)
    # 2 solve rate per problem, 18 failing problems
    fig, ax = plt.subplots(figsize=(6, 3.8)); m = solve.mean()
    ax.bar(range(5), [m[c] * 100 for c in CONDS], color=[pal[c] for c in CONDS], width=.55)
    rng = np.random.default_rng(1)
    for i, c in enumerate(CONDS):
        ax.scatter(i + rng.uniform(-.15, .15, len(solve)), solve[c] * 100, s=14, color="white", edgecolor="#333", lw=.7, zorder=3)
    ax.set_xticks(range(5)); ax.set_xticklabels(CONDS); ax.set_xlabel("Condition")
    ax.set_ylabel("% of seeds solved (per problem)"); ax.set_title("18 failing problems, seeds 1-5 (bars: mean; dots: problems)", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "fig2_solve_rate_failing18.png", dpi=200); plt.close(fig)
    # 3 IST and RR per condition (main run)
    fig, axs = plt.subplots(1, 2, figsize=(7, 3.4))
    for ax, col, lab in zip(axs, ["IST", "RR"], ["Identical-code stuckness (IST)", "Regression rate (RR)"]):
        ax.bar(range(5), [mt.set_index("condition").loc[c, col] * 100 for c in CONDS], color=[pal[c] for c in CONDS], width=.55)
        ax.set_xticks(range(5)); ax.set_xticklabels(CONDS); ax.set_ylabel("%"); ax.set_title(lab, fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "fig3_process_metrics_main_run.png", dpi=200); plt.close(fig)

def main():
    d = load(); pp = per_problem(d); rng = np.random.default_rng(BOOT_SEED)
    pp.replace(np.inf, np.nan).to_csv(OUT / "per_problem_seed_condition.csv", index=False)
    mt = metric_table(pp[pp.seed == 1]); mt.to_csv(OUT / "main_run_metrics.csv", index=False)
    mc = main_run(pp)
    for k, t in mc.items(): t.to_csv(OUT / f"main_run_mcnemar_pass{k}.csv", index=False)
    f = per_problem_values(pp)
    solve = avg_over_seeds(f, "solved5"); solve.to_csv(OUT / "failing18_solve_rates.csv")
    wil = [wilcoxon_table(solve, "solve_rate", rng)]
    for col in ["att6", "att7", "att10", "IST", "ST", "RR"]:
        wil.append(wilcoxon_table(avg_over_seeds(f, col), col, rng))
    w = pd.concat(wil); w.to_csv(OUT / "failing18_wilcoxon.csv", index=False)
    # repeats-only descriptive table (pooled over seeds only for description, NOT for tests)
    rep = f.groupby("condition").agg(solved_runs=("solved5", "sum"), runs=("solved5", "size")).reindex(CONDS)
    rep["mean_solve_rate"] = solve.mean(); rep.to_csv(OUT / "failing18_descriptive.csv")
    figures(mt, f, solve)
    fmt = lambda t: t.to_markdown(index=False, floatfmt=".3f") if hasattr(t, "to_markdown") else t.to_string(index=False)
    try: import tabulate  # noqa
    except ImportError: fmt = lambda t: t.to_string(index=False, float_format=lambda v: f"{v:.3f}")
    with open(OUT / "summary.md", "w") as fh:
        fh.write("# Analysis summary (generated by analysis/analyse.py)\n\nBootstrap: 10,000 resamples over problems, seed %d. Holm applied to the 4 planned contrasts within each outcome. Exploratory pairs: unadjusted p.\n\n" % BOOT_SEED)
        fh.write("## Main run, seed 1, 164 problems\n```\n" + fmt(mt) + "\n```\n")
        for k in (5, 3): fh.write(f"\n### McNemar exact, pass@{k}\n```\n" + fmt(mc[k]) + "\n```\n")
        fh.write("\n## 18 failing problems, seeds 1-5 (per-problem values averaged over seeds)\n```\n" + fmt(rep.reset_index()) + "\n```\n")
        for o in w.outcome.unique(): fh.write(f"\n### Wilcoxon: {o}\n```\n" + fmt(w[w.outcome == o].drop(columns="outcome")) + "\n```\n")
    print((OUT / "summary.md").read_text())

if __name__ == "__main__":
    main()
