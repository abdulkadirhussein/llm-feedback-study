"""Independent recount of the Ch9 numbers, written from the raw CSVs and the definitions in methodology 3.6/3.8
(deliberately NOT importing analyse.py). Run from the dissertation folder with scipy+pandas:
  python analysis/independent_recount.py
Writes results/analysis/recount_check.md. Bootstrap uses its own seed, so CIs agree only to Monte Carlo error."""
import re, itertools, warnings
import numpy as np, pandas as pd
from scipy import stats
R = "results/"
F18 = [10,26,33,39,75,93,95,115,120,121,127,129,130,132,134,141,145,163]; F18 = [f"HumanEval/{i}" for i in F18]
C5 = list("ABCDE"); PLAN = [("A","B"),("B","C"),("C","E"),("D","E")]
d = pd.concat([pd.read_csv(R+"full_all_s1.csv")]+[pd.read_csv(R+f"full_failing_s{s}.csv") for s in (2,3,4,5)], ignore_index=True)
def code(r):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", str(r), re.S); t = m.group(1) if m else str(r)
    return "\n".join(l for l in (re.sub(r"[ \t]+"," ",x).strip() for x in t.splitlines()) if l)
d["code"] = d.llm_response.map(code)
rows = []
for (seed,c,t),g in d.groupby(["seed","condition","task_id"]):
    g = g.sort_values("attempt"); f = (g.passed==0).to_numpy(); a = g.assertions_passed.to_numpy()
    e = g.error_type.fillna("").to_numpy(); k = g.code.to_numpy(); L = len(g)
    s = int(g.attempt[g.passed==1].min()) if (g.passed==1).any() else None
    pairs = [j for j in range(L-1) if f[j] and f[j+1]]
    rows.append(dict(seed=seed,c=c,t=t,s=s,L=L,np_=len(pairs),same_code=sum(k[j]==k[j+1] for j in pairs),
        same_err=sum(e[j]==e[j+1] for j in pairs),rep=L-1,reg=sum(a[j+1]<a[j] for j in range(L-1))))
pp = pd.DataFrame(rows)
def holm(p):
    p = np.asarray(p,float); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for i,ix in enumerate(o): run = max(run,(m-i)*p[ix]); out[ix] = min(1,run)
    return out
rng = np.random.default_rng(7)
def boot(x,y):
    n = len(x); idx = rng.integers(0,n,(10000,n)); m = (x[idx]-y[idx]).mean(1); return np.percentile(m,[2.5,97.5])
out = ["# Independent recount (analysis/independent_recount.py)\n"]
# --- main run
m = pp[(pp.seed==1)&pp.t.isin(set(d[d.seed==1].task_id))]
solved = {k: m[m.c==c].set_index("t").s.map(lambda v: v is not None and not pd.isna(v) and v<=k) for c in C5 for k in (1,3,5) for k in [k]} if False else None
tab = {}
for c in C5:
    g = m[m.c==c].set_index("t"); tab[c] = {k:(g.s.notna()&(g.s<=k)) for k in (1,3,5)}
out.append("## Main run, seed 1: solved counts (of 164)\n| cond | @1 | @3 | @5 |\n|---|---|---|---|")
for c in C5: out.append(f"| {c} | "+" | ".join(str(int(tab[c][k].sum())) for k in (1,3,5))+" |")
for k in (5,3):
    out.append(f"\n### Exact McNemar pass@{k}\n| pair | only first | only second | p | Holm (planned) |\n|---|---|---|---|---|")
    ps = []; rr = []
    for a,b in itertools.combinations(C5,2):
        x,y = tab[a][k],tab[b][k]; b1 = int((x&~y).sum()); c1 = int((~x&y).sum())
        p = 1.0 if b1+c1==0 else stats.binomtest(min(b1,c1),b1+c1,.5).pvalue; rr.append((a,b,b1,c1,p))
    hp = dict(zip([(a,b) for a,b,*_ in rr if (a,b) in PLAN], holm([r[4] for r in rr if (r[0],r[1]) in PLAN])))
    for a,b,b1,c1,p in rr: out.append(f"| {a}-{b} | {b1} | {c1} | {p:.3f} | {hp.get((a,b),float('nan')):.3f} |")
# --- main-run process metrics
out.append("\n## Main run process metrics\n| cond | IST | ST | RR | both-failed pairs |\n|---|---|---|---|---|")
for c in C5:
    g = m[m.c==c]; out.append(f"| {c} | {g.same_code.sum()/g.np_.sum():.3f} | {g.same_err.sum()/g.np_.sum():.3f} | {g.reg.sum()/g.rep.sum():.3f} | {g.np_.sum()} |")
# --- repeats
f = pp[pp.t.isin(F18)].copy()
f["IST"]=np.where(f.np_>0,f.same_code/f.np_.replace(0,np.nan),np.nan); f["ST"]=np.where(f.np_>0,f.same_err/f.np_.replace(0,np.nan),np.nan)
f["RR"]=np.where(f.rep>0,f.reg/f.rep.replace(0,np.nan),np.nan); f["solve"]=(f.s.notna()&(f.s<=5)).astype(float)
for v in (6,7,10): f[f"att{v}"]=f.s.fillna(v)
out.append("\n## 18 failing problems, seeds 1-5: solved runs of 90\n"+", ".join(f"{c} {int(f[f.c==c].solve.sum())}" for c in C5))
out.append(f"Runs solved at attempt 1 (per condition): "+", ".join(f"{c} {int((f[f.c==c].s==1).sum())}" for c in C5))
out.append("\nPooled (not independent): "+"; ".join(f"{c}: IST {f[f.c==c].same_code.sum()/f[f.c==c].np_.sum():.3f}, ST {f[f.c==c].same_err.sum()/f[f.c==c].np_.sum():.3f}, RR {f[f.c==c].reg.sum()/f[f.c==c].rep.sum():.3f}, pairs {f[f.c==c].np_.sum()}" for c in C5))
ref = pd.read_csv(R+"analysis/failing18_wilcoxon.csv")
out.append("\n## Wilcoxon on seed-averaged per-problem values: recount vs analyse.py (planned contrasts; first minus second)\n| outcome | pair | n | diff (recount) | diff (analyse) | p (recount) | p (analyse) | Holm (recount) | Holm (analyse) | CI (recount) | CI (analyse) |\n|---|---|---|---|---|---|---|---|---|---|---|")
mx = 0
for oc,name in [("solve","solve_rate"),("att6","att6"),("att7","att7"),("att10","att10"),("IST","IST"),("ST","ST"),("RR","RR")]:
    w = f.groupby(["t","c"])[oc].mean().unstack("c")[C5]; res = []
    for a,b in PLAN:
        ok = w[[a,b]].dropna(); x,y = ok[a].to_numpy(),ok[b].to_numpy(); dd = x-y
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); p = 1.0 if (dd!=0).sum()==0 else stats.wilcoxon(x,y,zero_method="wilcox").pvalue
        res.append((a,b,len(x),dd.mean(),p,boot(x,y)))
    h = holm([r[4] for r in res])
    for (a,b,n,df,p,ci),hh in zip(res,h):
        q = ref[(ref.outcome==name)&(ref.pair==f"{a}-{b}")].iloc[0]; mx = max(mx,abs(p-q.p),abs(df-q.mean_diff),abs(hh-q.p_holm_planned))
        out.append(f"| {name} | {a}-{b} | {n} | {df:+.3f} | {q.mean_diff:+.3f} | {p:.3f} | {q.p:.3f} | {hh:.3f} | {q.p_holm_planned:.3f} | [{ci[0]:.3f}, {ci[1]:.3f}] | [{q.ci_lo:.3f}, {q.ci_hi:.3f}] |")
out.append(f"\nLargest absolute disagreement in diff / p / Holm across these rows: {mx:.4f}")
# --- feedback lengths and cost (main run)
s1 = d[d.seed==1]; r = s1[s1.attempt>1]
cc = r[r.condition=="C"]; ratio = cc.feedback_actual_len/cc.feedback_target_len
out.append("\n## Feedback length, main run, repair messages (attempt>1)\n"+"; ".join(f"{c}: n={int((r.condition==c).sum())}" for c in C5))
out.append(f"C target mean {cc.feedback_target_len.mean():.1f}, actual mean {cc.feedback_actual_len.mean():.1f}; within +-10%: {int(((ratio>=.9)&(ratio<=1.1)).sum())}/60; too long (>1.1) {int((ratio>1.1).sum())}; too short (<0.9) {int((ratio<.9).sum())}; mean signed error {100*(ratio-1).mean():+.1f}%")
dl = r[r.condition=="D"].feedback_completion_tokens.mean(); el = r[r.condition=="E"].feedback_completion_tokens.mean(); cl = cc.feedback_actual_len.mean()
out.append(f"D mean {dl:.1f} ({100*(dl/cl-1):+.1f}% vs C); E mean {el:.1f} ({100*(el/cl-1):+.1f}% vs C); E vs B-target {100*(el/cc.feedback_target_len.mean()-1):+.1f}%")
fa = s1[s1.passed==0]; out.append(f"Failing attempts {len(fa)}, AssertionError {int((fa.error_type=='AssertionError').sum())}")
open(R+"analysis/recount_check.md","w").write("\n".join(out)+"\n"); print("\n".join(out))
