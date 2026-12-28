"""Total token cost per condition (methodology 3.6): generator prompt+completion tokens for every attempt plus the
feedback-call tokens (rephrasing/critic) for C, D, E. Run from the dissertation folder: python analysis/token_cost.py
Writes results/analysis/token_cost.csv and prints a summary. Repair-phase cost = attempts 2+ (generator) + all feedback-call tokens."""
import pandas as pd
R = "results/"; C5 = list("ABCDE")
F18 = [f"HumanEval/{i}" for i in [10,26,33,39,75,93,95,115,120,121,127,129,130,132,134,141,145,163]]
d = pd.concat([pd.read_csv(R+"full_all_s1.csv")]+[pd.read_csv(R+f"full_failing_s{s}.csv") for s in (2,3,4,5)], ignore_index=True)
for c in ["prompt_tokens","completion_tokens","feedback_prompt_tokens","feedback_completion_tokens"]: d[c] = d[c].fillna(0)
d["gen"] = d.prompt_tokens + d.completion_tokens; d["fb"] = d.feedback_prompt_tokens + d.feedback_completion_tokens
d["repair_gen"] = d.gen.where(d.attempt > 1, 0)
g = d.groupby(["seed","condition","task_id"]).agg(gen=("gen","sum"), fb=("fb","sum"), repair_gen=("repair_gen","sum"),
    solved=("passed","max"), first=("attempt", lambda a: 0), n=("attempt","max")).reset_index()
g["att1"] = d[d.attempt==1].set_index(["seed","condition","task_id"]).passed.reindex(pd.MultiIndex.from_frame(g[["seed","condition","task_id"]])).to_numpy()
g["total"] = g.gen + g.fb; g["repair_cost"] = g.repair_gen + g.fb
rows = []
for label, sub in [("main run, seed 1, 164 problems", g[g.seed==1]), ("18 failing problems, seeds 1-5 (90 runs)", g[g.task_id.isin(F18)])]:
    for c in C5:
        s = sub[sub.condition==c]; rep = s[(s.att1==0)&(s.solved==1)]; att = s[s.att1==0]
        rows.append(dict(set=label, condition=c, runs=len(s), total_tokens=int(s.total.sum()), mean_per_run=round(s.total.mean(),1),
            generator_tokens=int(s.gen.sum()), feedback_call_tokens=int(s.fb.sum()),
            runs_failing_attempt1=len(att), repaired=len(rep),
            repair_cost_tokens=int(att.repair_cost.sum()), repair_tokens_per_success=round(att.repair_cost.sum()/len(rep),0) if len(rep) else float("nan")))
t = pd.DataFrame(rows); t.to_csv(R+"analysis/token_cost.csv", index=False); print(t.to_string(index=False))
