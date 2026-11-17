"""Tests for run_full.py and check_data.py with a fake model (no Ollama). Run from agent/:  python src/test_run_full.py"""
import csv
import json
import re
import tempfile
from pathlib import Path

import agent
import lengths
import run_full
from agent import INITIAL_PROMPT
from check_data import check, write_leakage_sheet
from run_full import run, FAILING_SET
from test_one import load_problems

run_full.environment_info = lambda: {"python": "test", "ollama_version": "test", "model": {"digest": "sha256:test"},
                                     "git_commit": "abc", "git_dirty": False, "packages": {}}
agent.count_tokens = lengths.count_tokens = lambda text: len(text.split())  # fake tokenizer (no download)
PROBLEMS = load_problems()
WRONG = "```python\ndef nothing():\n    pass\n```"


def fake_chat(messages):
    """Generator: problem 10 is solved at attempt 3, others never. Other calls (critic, rephrase) get filler."""
    first = messages[0]["content"]
    if first.startswith(INITIAL_PROMPT):
        p = next(p for p in PROBLEMS if p["prompt"] in first)
        if p["task_id"] == "HumanEval/10" and len(messages) >= 5:
            text = "```python\n" + p["prompt"] + p["canonical_solution"] + "\n```"
        else:
            text = WRONG
    else:
        m = re.search(r"about (\d+) words", first)
        text = " ".join(["word"] * int(m.group(1))) if m else "The code does the wrong thing."
    return {"text": text, "prompt_tokens": 10, "completion_tokens": 5}


def rows_of(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rewrite(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


quiet = lambda *a: None
with tempfile.TemporaryDirectory() as tmp:
    # 1. a normal run on the first 2 failing problems, all 5 conditions, seed 2
    path = run("failing", 2, list("ABCDE"), limit=2, run_id="t", chat_fn=fake_chat, results_dir=tmp, log=quiet)
    rows = rows_of(path)
    assert {r["seed"] for r in rows} == {"2"}
    assert {(r["task_id"], r["condition"]) for r in rows} == {(f"HumanEval/{n}", c) for n in FAILING_SET[:2] for c in "ABCDE"}
    p10 = [r for r in rows if r["task_id"] == "HumanEval/10" and r["condition"] == "A"]
    assert [r["passed"] for r in p10] == ["0", "0", "1"], "stops at the first pass"
    errors, warns, report = check(path, FAILING_SET[:2], seed=2)
    assert errors == [], errors
    info = json.loads((Path(tmp) / "t_info.json").read_text())
    assert len(info) == 1 and info[0]["seed"] == 2
print("1 OK: full run writes seeded rows, stops at a pass, passes the data check, writes the info file")

with tempfile.TemporaryDirectory() as tmp:
    # 2. resume after a simulated crash in the middle of a pair
    path = run("failing", 2, list("ABCDE"), limit=2, run_id="t", chat_fn=fake_chat, results_dir=tmp, log=quiet)
    full = rows_of(path)
    rewrite(path, full[:-3])                      # last pair cut off mid-way
    calls = []
    run("failing", 2, list("ABCDE"), limit=2, run_id="t", chat_fn=lambda m: (calls.append(1), fake_chat(m))[1],
        results_dir=tmp, log=quiet)
    again = rows_of(path)
    assert len(again) == len(full) and calls, "unfinished pair redone, nothing duplicated"
    assert [(r["task_id"], r["condition"], r["attempt"]) for r in again] == \
           [(r["task_id"], r["condition"], r["attempt"]) for r in full]
    assert (Path(tmp) / "t.bak.csv").exists()
    assert check(path, FAILING_SET[:2], seed=2)[0] == []
    calls.clear()
    run("failing", 2, list("ABCDE"), limit=2, run_id="t", chat_fn=lambda m: (calls.append(1), fake_chat(m))[1],
        results_dir=tmp, log=quiet)
    assert not calls, "a finished run is not repeated"
    assert len(json.loads((Path(tmp) / "t_info.json").read_text())) == 3
print("2 OK: resume redoes only the unfinished pair, keeps a .bak copy, skips finished pairs, logs each start")

with tempfile.TemporaryDirectory() as tmp:
    # 3. a different seed must not be mixed into an existing file
    run("failing", 2, list("A"), limit=1, run_id="t", chat_fn=fake_chat, results_dir=tmp, log=quiet)
    try:
        run("failing", 3, list("A"), limit=1, run_id="t", chat_fn=fake_chat, results_dir=tmp, log=quiet)
        raise AssertionError("should have refused")
    except SystemExit as e:
        assert "seed" in str(e)
print("3 OK: refuses to mix seeds in one file")

with tempfile.TemporaryDirectory() as tmp:
    # 4. the data check catches damage
    path = run("failing", 2, list("ABCDE"), limit=2, run_id="t", chat_fn=fake_chat, results_dir=tmp, log=quiet)
    good = rows_of(path)
    def damaged(mutate):
        rows = [dict(r) for r in good]
        mutate(rows)                      # mutates the list in place; return value ignored
        bad = Path(tmp) / "bad.csv"
        rewrite(bad, rows)
        return check(bad, FAILING_SET[:2], seed=2, with_tokens=False)
    def set_cols(pred, **cols):
        def f(rows):
            hit = [r for r in rows if pred(r)][:1]
            for r in hit:
                r.update(cols)
            assert hit
        return f
    e, w, _ = damaged(lambda rs: rs.append(dict(rs[0])))
    assert any("attempts are" in x for x in e), "duplicate row"
    e, w, _ = damaged(lambda rs: rs.pop(3))
    assert any("attempts are" in x or "stopped after" in x or "missing" in x for x in e), "missing row"
    e, w, _ = damaged(set_cols(lambda r: True, seed="9"))
    assert any("seed" in x for x in e), "wrong seed"
    e, w, _ = damaged(set_cols(lambda r: r["attempt"] == "2", feedback_sent="hi"))
    assert any("frame" in x for x in e), "feedback outside the frame"
    e, w, _ = damaged(set_cols(lambda r: r["condition"] == "E" and r["attempt"] == "1", llm_response="different code"))
    assert any("attempt 1 differs" in x for x in w), "determinism warning"
    e, w, _ = damaged(set_cols(lambda r: r["task_id"] == "HumanEval/26" and r["condition"] == "A" and r["attempt"] == "1", passed="1"))
    assert any("after a pass" in x for x in e), "attempts after a pass"
    e, w, _ = damaged(lambda rs: rs.__setitem__(slice(None), [r for r in rs if r["task_id"] != "HumanEval/26"]))
    assert any("missing" in x for x in e), "missing problem"
    assert not check(path, FAILING_SET[:2], seed=2, with_tokens=False)[0]
print("4 OK: data check flags duplicates, gaps, wrong seed, broken frame, attempts after a pass, missing problems; warns on non-identical attempt 1")

with tempfile.TemporaryDirectory() as tmp:
    # 5. leakage sheet: written once, never overwritten
    path = run("failing", 2, list("ABCDE"), limit=2, run_id="t", chat_fn=fake_chat, results_dir=tmp, log=quiet)
    msg = write_leakage_sheet(path, 5)
    sheet = Path(tmp) / "t_E_leakage_sample.csv"
    assert sheet.exists() and 1 < len(rows_of(sheet)) <= 5
    assert "already exists" in write_leakage_sheet(path, 5)
print("5 OK: leakage sheet written once and not overwritten")
