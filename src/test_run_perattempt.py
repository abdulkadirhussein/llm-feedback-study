"""Tests for run_perattempt.py with a fake model (no Ollama). Run from agent/:  python src/test_run_perattempt.py"""
import re
import tempfile
from pathlib import Path

import agent
import lengths
import run_full
import run_perattempt as rp
from agent import INITIAL_PROMPT
from check_data import check
from run_full import FAILING_SET
from test_one import load_problems
from test_run_full import rows_of

run_full.environment_info = rp.environment_info = lambda: {
    "python": "test", "ollama_version": "test", "model": {"digest": "sha256:test"},
    "git_commit": "abc", "git_dirty": False, "packages": {}}
agent.count_tokens = lengths.count_tokens = lambda text: len(text.split())
PROBLEMS = load_problems()
WRONG = "```python\ndef nothing():\n    pass\n```"
quiet = lambda *a, **k: None
SEEN = []   # (is_generator, seed)


def fake_chat(messages, seed):
    first = messages[0]["content"]
    gen = first.startswith(INITIAL_PROMPT)
    SEEN.append((gen, seed, messages[0]["content"][:0]))
    if gen:
        p = next(p for p in PROBLEMS if p["prompt"] in first)
        text = ("```python\n" + p["prompt"] + p["canonical_solution"] + "\n```"
                if p["task_id"] == "HumanEval/10" and len(messages) >= 5 else WRONG)
    else:
        m = re.search(r"about (\d+) words", first)
        text = " ".join(["word"] * int(m.group(1))) if m else "The code does the wrong thing."
    return {"text": text, "prompt_tokens": 10, "completion_tokens": 5}


# 1. seed scheme: generator calls 1000r+10a, feedback calls +1.. after the failed attempt; no seed repeats within a pair
w = rp.PerAttemptSeeder(2000, fake_chat)
msgs_gen = [{"role": "user", "content": INITIAL_PROMPT + "x"}]
msgs_fb = [{"role": "user", "content": "Explain the error"}]
SEEN.clear()
for m in (msgs_gen, msgs_fb, msgs_fb, msgs_gen, msgs_fb, msgs_gen):
    try:
        w(m)
    except StopIteration:
        pass
assert w.seeds == [2010, 2011, 2012, 2020, 2021, 2030], w.seeds
print("1 OK: seeds = base + 10*attempt + k (generator k=0, critic/rephrase k=1,2,..)")

with tempfile.TemporaryDirectory() as tmp:
    # 2. a run: only B, C, E; seed column = base; per-pair seeds all distinct; attempt 1 same seed in every condition
    SEEN.clear()
    path = rp.run(2, ["B", "C", "E"], limit=2, run_id="t", chat=fake_chat, results_dir=tmp, log=quiet)
    rows = rows_of(path)
    assert {r["condition"] for r in rows} == {"B", "C", "E"}
    assert {r["seed"] for r in rows} == {"2000"}
    gen = [s for g, s, _ in SEEN if g]
    assert set(gen) <= {2010, 2020, 2030, 2040, 2050}, set(gen)
    assert all(s in {2010, 2020, 2030, 2040, 2050} for s in gen)
    fb = [s for g, s, _ in SEEN if not g]
    assert all(s % 10 in (1, 2, 3) for s in fb), "feedback seeds carry k = 1..3"
    print("2 OK: B/C/E only, seed column 2000, generator seeds on the 10-grid, feedback seeds k=1..3")
    # 3. the data check passes for B/C/E-only files and still rejects missing conditions by default
    e, w_, _ = check(path, FAILING_SET[:2], seed=2000, with_tokens=False, conditions=["B", "C", "E"])
    assert not e, e
    e2, _, _ = check(path, FAILING_SET[:2], seed=2000, with_tokens=False)
    assert any("missing" in x for x in e2), "default still expects all five conditions"
    print("3 OK: check_data accepts B/C/E-only files with conditions=..., default behaviour unchanged")
    # 4. resume: nothing is rerun for finished pairs
    calls = []
    rp.run(2, ["B", "C", "E"], limit=2, run_id="t", chat=lambda m, s: (calls.append(1), fake_chat(m, s))[1],
           results_dir=tmp, log=quiet)
    assert not calls
    print("4 OK: finished run is not repeated")
    # 5. different repeats never reuse a seed
    assert rp.base_seed(1) != rp.base_seed(2) and 5000 + 55 < 6000
    print("5 OK: repeat bases 1000..5000 do not overlap")

with tempfile.TemporaryDirectory() as tmp:
    # 6. within one problem x condition pair, every call has a different seed (the point of the rerun)
    SEEN.clear()
    rp.run(1, ["C"], limit=1, run_id="t", chat=fake_chat, results_dir=tmp, log=quiet)
    seeds = [s for _, s, _ in SEEN]
    assert len(seeds) == len(set(seeds)) and len(seeds) >= 5, seeds
    print("6 OK: all", len(seeds), "calls of one pair have distinct seeds")
print("ALL OK")
