"""Data check for a full-run CSV (plan.md, Ch8). Run from agent/:
  python src/check_data.py results/full_all_s1.csv                     # main run (set inferred from the name)
  python src/check_data.py results/full_failing_s2.csv                 # a repeat on the 18 failing problems
  python src/check_data.py results/full_all_s1.csv --leakage-sample 25 # also write the E-leakage hand-coding sheet
ERRORS mean the data cannot be trusted as it is; WARNINGS are things to look at. Exit code 1 if any error.
The summary at the end is a sanity check, NOT the analysis."""
import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from agent import frame, FEEDBACK, MAX_ATTEMPTS
from logger import COLUMNS
from run_full import FAILING_SET

TAIL = "\n\nTry again. Return only the code."
CONDS = sorted(FEEDBACK)


def _int(r, col):
    try:
        return int(r[col])
    except (ValueError, TypeError):
        return None


def _key(k):
    return int(k[0].split("/")[1]), k[1]


def check(path, numbers, seed=None, with_tokens=True, conditions=None):
    """Return (errors, warnings, report_lines) for one CSV. conditions: the conditions the file should hold
    (default: all five); the per-attempt-seed rerun only holds B, C and E."""
    conds = list(conditions) if conditions else CONDS
    errors, warns, report = [], [], []
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            return [f"columns differ from the logger's: {reader.fieldnames}"], [], []
        rows = list(reader)
    expected_tasks = {f"HumanEval/{n}" for n in numbers}
    groups = defaultdict(list)
    totals = defaultdict(set)

    # --- row level ---
    for r in rows:
        label = f"{r['task_id']} {r['condition']} attempt {r['attempt']}"
        groups[(r["task_id"], r["condition"])].append(r)
        if r["condition"] not in FEEDBACK:
            errors.append(f"{label}: unknown condition")
        if r["task_id"] not in expected_tasks:
            errors.append(f"{label}: task not in the expected problem set")
        if r["passed"] not in ("0", "1"):
            errors.append(f"{label}: passed is {r['passed']!r}")
        ap, at = _int(r, "assertions_passed"), _int(r, "assertions_total")
        if ap is None or at is None or at <= 0 or not 0 <= ap <= at:
            errors.append(f"{label}: assertions {r['assertions_passed']!r}/{r['assertions_total']!r} not valid")
        else:
            totals[r["task_id"]].add(at)
            if r["passed"] == "1" and ap != at:
                warns.append(f"{label}: passed but only {ap}/{at} counted assertions passed")
        if not r["llm_response"].strip():
            errors.append(f"{label}: empty model response")
        if seed is not None and r["seed"] != str(seed):
            errors.append(f"{label}: seed {r['seed']!r}, expected {seed}")
        if r["passed"] == "0" and not r["error_type"]:
            warns.append(f"{label}: failed but no error_type")
        if r["passed"] == "1" and r["error_type"]:
            warns.append(f"{label}: passed but error_type is {r['error_type']!r}")
        for col in ("prompt_tokens", "completion_tokens"):
            v = _int(r, col)
            if v is None or v <= 0:
                warns.append(f"{label}: {col} is {r[col]!r}")
    for task, s in totals.items():
        if len(s) > 1:
            errors.append(f"{task}: assertions_total changes between rows ({sorted(s)}); it must be fixed per problem")

    # --- problem x condition level ---
    for (task, cond), rs in sorted(groups.items(), key=lambda kv: _key(kv[0])):
        label = f"{task} {cond}"
        nums = [_int(r, "attempt") for r in rs]
        if nums != list(range(1, len(rs) + 1)):
            errors.append(f"{label}: attempts are {nums}, expected 1..{len(rs)} in order (duplicate, gap or disorder)")
            continue
        if len(rs) > MAX_ATTEMPTS:
            errors.append(f"{label}: {len(rs)} attempts, maximum is {MAX_ATTEMPTS}")
        passes = [r["passed"] == "1" for r in rs]
        if any(passes[:-1]):
            errors.append(f"{label}: attempts continue after a pass")
        if not passes[-1] and len(rs) < MAX_ATTEMPTS:
            errors.append(f"{label}: stopped after {len(rs)} failed attempts (incomplete)")
        for i, r in enumerate(rs):
            fb, here = r["feedback_sent"], f"{label} attempt {i + 1}"
            fpt, fct = _int(r, "feedback_prompt_tokens"), _int(r, "feedback_completion_tokens")
            if i == 0:
                if fb:
                    errors.append(f"{here}: attempt 1 has feedback")
            else:
                if not fb.endswith(TAIL):
                    errors.append(f"{here}: feedback is not inside the standard frame")
                if cond == "A" and fb != frame("That solution is incorrect."):
                    errors.append(f"{here}: condition A feedback differs from the frozen wording")
            if i == 0 or cond in ("A", "B"):
                if (fpt, fct) != (0, 0):
                    errors.append(f"{here}: extra feedback tokens {fpt}/{fct}, expected 0/0")
            elif not (fpt and fct and fpt > 0 and fct > 0):
                warns.append(f"{here}: no critic/rephrase token counts ({fpt}/{fct})")
            c_cols = [r["feedback_target_len"], r["feedback_actual_len"], r["feedback_length_ok"]]
            if cond == "C" and i > 0:
                if not all(c_cols) or r["feedback_length_ok"] not in ("0", "1"):
                    errors.append(f"{here}: condition C length-match info missing")
            elif any(c_cols):
                errors.append(f"{here}: length-match columns filled outside condition C")

    # --- coverage ---
    expected = {(t, c) for t in expected_tasks for c in conds}
    missing, extra = sorted(expected - set(groups), key=_key), sorted(set(groups) - expected, key=_key)
    if missing:
        errors.append(f"{len(missing)} problem x condition pairs missing, e.g. {[f'{t} {c}' for t, c in missing[:6]]}")
    if extra:
        errors.append(f"{len(extra)} unexpected pairs, e.g. {[f'{t} {c}' for t, c in extra[:6]]}")

    # --- attempt 1 must be identical across conditions (same prompt, same seed): also a determinism test ---
    first = defaultdict(dict)
    for (task, cond), rs in groups.items():
        if rs and rs[0]["attempt"] == "1":
            first[task][cond] = rs[0]["llm_response"]
    differing = sorted((t for t, d in first.items() if len(set(d.values())) > 1), key=lambda t: int(t.split("/")[1]))
    if differing:
        warns.append(f"attempt 1 differs across conditions for {len(differing)} of {len(first)} problems "
                     f"(e.g. {differing[:5]}): with one seed it should be identical. Seeding may not be fully "
                     f"deterministic; investigate before trusting paired comparisons.")
    else:
        report.append(f"Attempt 1 identical across conditions for all {len(first)} problems (seeding behaves deterministically).")

    # --- sanity summary (not the analysis) ---
    def within(rs, k):
        return any(r["passed"] == "1" and int(r["attempt"]) <= k for r in rs)
    solved1 = {}
    report.append("Sanity summary (problems solved within k attempts):")
    for c in conds:
        gs = [rs for (t, cc), rs in groups.items() if cc == c]
        solved1[c] = sum(within(g, 1) for g in gs)
        report.append(f"  {c}: {len(gs)} problems | k=1: {solved1[c]} | k=3: {sum(within(g, 3) for g in gs)} "
                      f"| k=5: {sum(within(g, 5) for g in gs)}")
    if len(set(solved1.values())) > 1:
        warns.append(f"attempt-1 solved counts differ across conditions: {solved1}")

    # --- feedback length per condition (open point 3 of decisions.md, 2026-11-09) ---
    if with_tokens:
        try:
            from lengths import count_tokens
            report.append("Mean feedback length in tokens (message without the frame):")
            for c in [x for x in "BCDE" if x in conds]:
                msgs = [r["feedback_sent"][:-len(TAIL)] for (t, cc), rs in groups.items() if cc == c
                        for r in rs[1:] if r["feedback_sent"].endswith(TAIL)]
                if msgs:
                    report.append(f"  {c}: {sum(count_tokens(m) for m in msgs) / len(msgs):.0f} (n={len(msgs)})")
            c_rows = [r for (t, cc), rs in groups.items() if cc == "C" for r in rs[1:] if r["feedback_length_ok"]]
            if c_rows:
                ok = sum(r["feedback_length_ok"] == "1" for r in c_rows)
                report.append(f"  C within +/-10% of B's length: {ok} of {len(c_rows)} messages")
        except (Exception, SystemExit) as e:
            report.append(f"(token lengths skipped: {e})")

    # --- environment record ---
    info_path = path.with_name(path.stem + "_info.json")
    if not info_path.exists():
        warns.append(f"no {info_path.name}: versions are not recorded for this run")
    else:
        entries = json.loads(info_path.read_text())
        last = entries[-1]
        model = last.get("model")
        digest = model.get("digest") if isinstance(model, dict) else model
        report.append(f"Environment: Ollama {last.get('ollama_version')}, model digest {str(digest)[:19]}, "
                      f"git {str(last.get('git_commit'))[:8]}, Python {last.get('python')}, {len(entries)} start(s) logged.")
        if any(e.get("git_dirty") for e in entries):
            warns.append("the run started with uncommitted changes in agent/: the commit hash does not identify the exact code")
        def sig(e):
            m = e.get("model")
            return (e.get("ollama_version"), m.get("digest") if isinstance(m, dict) else m,
                    e.get("git_commit"), e.get("python"), json.dumps(e.get("packages"), sort_keys=True))
        if len({sig(e) for e in entries}) > 1:
            warns.append("software, model or code changed between restarts of this run (see the info file)")
    return errors, warns, report


def write_leakage_sheet(path, n=25, rng_seed=2026, out_name=None):
    """Random sample of E feedback messages for hand-coding 'does the direction state the fix?'."""
    path = Path(path)
    out = path.with_name(out_name or (path.stem + "_E_leakage_sample.csv"))
    if out.exists():
        return f"{out.name} already exists; not overwriting your hand-coding."
    with open(path, newline="", encoding="utf-8") as f:
        msgs = [r for r in csv.DictReader(f) if r["condition"] == "E" and r["feedback_sent"].endswith(TAIL)]
    sample = random.Random(rng_seed).sample(msgs, min(n, len(msgs)))
    sample.sort(key=lambda r: (int(r["task_id"].split("/")[1]), int(r["attempt"])))
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "attempt", "feedback", "direction_states_the_fix (1/0)", "notes"])
        for r in sample:
            w.writerow([r["task_id"], r["attempt"], r["feedback_sent"][:-len(TAIL)], "", ""])
    return f"Wrote {len(sample)} messages to {out}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv_path")
    p.add_argument("--set", dest="set_name", choices=["all", "failing"], help="default: from the file name")
    p.add_argument("--seed", type=int, help="default: from the file name (..._s<seed>.csv)")
    p.add_argument("--leakage-sample", type=int, metavar="N", help="also write N E messages for hand-coding")
    p.add_argument("--leakage-out", help="file name for the leakage sheet (default <csv>_E_leakage_sample.csv); use with N >= all messages to code every E message")
    a = p.parse_args(argv)
    name = Path(a.csv_path).name
    set_name = a.set_name or ("failing" if "failing" in name else "all")
    m = re.search(r"_s(\d+)", name)
    seed = a.seed if a.seed is not None else (int(m.group(1)) if m else None)
    numbers = list(range(164)) if set_name == "all" else FAILING_SET
    errors, warns, report = check(a.csv_path, numbers, seed)
    print(f"Data check: {a.csv_path} (set={set_name}, seed={seed})")
    for line in report:
        print(line)
    for title, items in (("ERRORS", errors), ("WARNINGS", warns)):
        print(f"\n{title}: {len(items)}")
        for item in items[:15]:
            print("  -", item)
        if len(items) > 15:
            print(f"  ... and {len(items) - 15} more")
    if a.leakage_sample:
        print("\n" + write_leakage_sheet(a.csv_path, a.leakage_sample, out_name=a.leakage_out))
    print("\nRESULT:", "FAILED" if errors else "OK (no errors)" + (", check the warnings" if warns else ""))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
