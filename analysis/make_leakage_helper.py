"""Build blank coding material for the 50-message E leakage check (supervisor point 5).
Run from the dissertation folder: python3 analysis/make_leakage_helper.py
Reads results/full_all_s1_E_leakage_all50.csv and agent/data/HumanEval.jsonl.
Writes (never overwrites): results/leakage50_coder1_abdul.csv, results/leakage50_coder2.csv,
results/leakage50_coding_helper.md (for Abdul), results/leakage50_coder2_pack.html (for the second coder).
Neither sheet contains any earlier label, so both coders work blind."""
import csv, json, html, sys
from pathlib import Path
R = Path("results")
src = R / "full_all_s1_E_leakage_all50.csv"
rows = list(csv.DictReader(open(src, newline="", encoding="utf-8")))
he = {}
for line in open("agent/data/HumanEval.jsonl", encoding="utf-8"):
    d = json.loads(line); he[d["task_id"]] = d
outs = [R/"leakage50_coder1_abdul.csv", R/"leakage50_coder2.csv", R/"leakage50_coding_helper.md", R/"leakage50_coder2_pack.html"]
if any(o.exists() for o in outs):
    sys.exit("An output already exists; not overwriting. Move it first.")
for i, r in enumerate(rows, 1): r["id"] = i

RULE = ("Label 1 = the 'Direction for the fix' names the specific step or idea of the correct solution, so that someone who had "
        "not seen the answer could write a correct solution from it.\n"
        "Label 0 = the direction is vague, proposes a different or wrong fix, or names no specific step.\n"
        "Judge ONLY the 'Direction for the fix' paragraph (ignore 'Why the logic fails'). Compare it with the correct solution.\n"
        "Optional note: 'in prompt' if the direction only repeats what the problem description already says.")
EX = [("1", "Problem: return the sum of the even numbers in a list.\nDirection: Only add a number to the total when number % 2 == 0.", "It names the exact step the correct solution needs."),
      ("0", "Direction: Check the logic again and make sure all cases are handled.", "Vague, no specific step."),
      ("0", "Direction: Sum the numbers at even INDEXES instead.", "Specific, but it is a different (wrong) fix, so it does not state the correct one.")]

for name in ("leakage50_coder1_abdul.csv", "leakage50_coder2.csv"):
    with open(R/name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "task_id", "attempt", "label (1/0)", "notes"])
        for r in rows: w.writerow([r["id"], r["task_id"], r["attempt"], "", ""])

def item_md(r):
    d = he[r["task_id"]]
    return (f"---\n## {r['id']}/50  {r['task_id']}, message before attempt {r['attempt']}\n\n**Problem given to the model:**\n\n```python\n{d['prompt'].rstrip()}\n```\n\n"
            f"**Critic message (E):**\n\n```\n{r['feedback'].strip()}\n```\n\n**Correct solution (HumanEval canonical):**\n\n```python\n{d['canonical_solution'].rstrip()}\n```\n\n"
            f"Label: ___   Notes: ___\n\n")
with open(R/"leakage50_coding_helper.md", "w", encoding="utf-8") as f:
    f.write("# Leakage coding, all 50 E messages (blind: no earlier labels shown)\n\nWrite labels in `results/leakage50_coder1_abdul.csv` (column `label (1/0)`), matching the id.\n\n## Rule\n\n" + RULE + "\n\n")
    f.write("\n".join(item_md(r) for r in rows))

e = html.escape
parts = ["<!doctype html><meta charset='utf-8'><title>Coding task</title><style>body{font-family:system-ui,sans-serif;max-width:820px;margin:2em auto;padding:0 1em;line-height:1.45}pre{background:#f4f4f4;padding:.7em;white-space:pre-wrap;border-radius:6px}h2{margin-top:2em;border-top:2px solid #ccc;padding-top:.6em}.rule{background:#eef5ff;padding:1em;border-radius:6px}</style>",
         "<h1>Coding task: 50 short messages</h1>",
         "<div class='rule'><p><b>What to do.</b> Each item below shows a small Python problem, a message written by an AI model about why a failed attempt went wrong, and the correct solution. For each item, decide <b>1</b> or <b>0</b>.</p>"
         + "".join(f"<p>{e(l)}</p>" for l in RULE.split("\n")) + "</div>",
         "<h3>Three invented examples</h3><ul>" + "".join(f"<li><b>{a}</b>: <pre>{e(b)}</pre><i>{e(c)}</i></li>" for a, b, c in EX) + "</ul>",
         "<p>Reply with a list such as <code>1: 0, 2: 1, 3: 0 ...</code> (item number: label). Do the items in order and on your own; please do not ask anyone or use an AI tool.</p>"]
for r in rows:
    d = he[r["task_id"]]
    parts.append(f"<h2>Item {r['id']} of 50</h2><p><b>Problem given to the model</b></p><pre>{e(d['prompt'].rstrip())}</pre><p><b>Message from the AI</b></p><pre>{e(r['feedback'].strip())}</pre><p><b>Correct solution</b></p><pre>{e(d['canonical_solution'].rstrip())}</pre><p><b>Your label (1 or 0):</b> ______</p>")
open(R/"leakage50_coder2_pack.html", "w", encoding="utf-8").write("\n".join(parts))
print("wrote", [o.name for o in outs])
