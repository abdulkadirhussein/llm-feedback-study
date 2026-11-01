"""Check assertion counting on all 164 problems. Run from agent/:  python src/validate_assertions.py
Every canonical solution must pass ALL its counted assertions."""
from executor import count_assertions, assertion_total
from test_one import load_problems

bad, totals = [], []
for p in load_problems():
    total = assertion_total(p)
    passed, seen = count_assertions(p, p["canonical_solution"])
    totals.append(total)
    if total == 0 or passed != total or seen != total:
        bad.append((p["task_id"], passed, seen, total))

print(f"problems: {len(totals)}  min total: {min(totals)}  max total: {max(totals)}  "
      f"mean: {sum(totals)/len(totals):.1f}")
print("PROBLEMS WITH ISSUES:", bad if bad else "none")
