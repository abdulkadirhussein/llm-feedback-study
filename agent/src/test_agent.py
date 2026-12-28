"""Test the loop logic with a fake model (no Ollama needed). Run from agent/:  python src/test_agent.py"""
import csv
import tempfile

import agent
from agent import run_problem, get_feedback, MAX_ATTEMPTS, C_MAX_TRIES, clean_traceback
from executor import run_code
from logger import AttemptLogger
from test_one import load_problems

p = load_problems()[5]
WRONG = "```python\ndef intersperse(numbers, delimeter):\n    return numbers\n```"
RIGHT = ("```python\ndef intersperse(numbers, delimeter):\n    if not numbers:\n        return []\n"
         "    out = [numbers[0]]\n    for n in numbers[1:]:\n        out.extend([delimeter, n])\n"
         "    return out\n```")


def fake_model(replies):
    seen = []
    def chat_fn(messages):
        seen.append([dict(m) for m in messages])
        return {"text": replies[min(len(seen) - 1, len(replies) - 1)],
                "prompt_tokens": 10, "completion_tokens": 5}
    return chat_fn, seen


def read(logger):
    with open(logger.path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


with tempfile.TemporaryDirectory() as tmp:
    # 1. Wrong first, right second -> solved at attempt 2, stops, history grows correctly
    log = AttemptLogger("t1", results_dir=tmp)
    chat_fn, seen = fake_model([WRONG, RIGHT])
    assert run_problem(p, "A", log, chat_fn=chat_fn) == 2
    rows = read(log)
    assert [r["attempt"] for r in rows] == ["1", "2"], rows
    assert [r["passed"] for r in rows] == ["0", "1"]
    assert rows[0]["feedback_sent"] == "" and rows[1]["feedback_sent"] != ""
    assert len(seen[0]) == 1 and len(seen[1]) == 3          # user | user,assistant,user
    assert seen[1][-1]["content"] == rows[1]["feedback_sent"]
    assert seen[1][1]["role"] == "assistant" and seen[1][1]["content"] == WRONG
    print("1 OK: repaired on attempt 2, history and feedback logged correctly")

    # 2. Right first time -> one attempt, no feedback
    log = AttemptLogger("t2", results_dir=tmp)
    chat_fn, seen = fake_model([RIGHT])
    assert run_problem(p, "A", log, chat_fn=chat_fn) == 1 and len(read(log)) == 1
    print("2 OK: solved at attempt 1, stopped")

    # 3. Never right -> exactly MAX_ATTEMPTS rows, returns None
    log = AttemptLogger("t3", results_dir=tmp)
    chat_fn, seen = fake_model([WRONG])
    assert run_problem(p, "A", log, chat_fn=chat_fn) is None
    assert len(read(log)) == MAX_ATTEMPTS == 5
    print("3 OK: gave up after exactly", MAX_ATTEMPTS, "attempts")

# 4. Unknown conditions fail loudly instead of silently running as A
try:
    get_feedback("Z", p, {}, "")
    raise SystemExit("4 FAILED: condition Z should not exist")
except ValueError:
    print("4 OK: unknown conditions raise ValueError")

# --- Conditions B-E, tested with fake models (no Ollama needed) ---
wrong_code = "def intersperse(numbers, delimeter):\n    return numbers\n"
res = run_code(p, wrong_code)
assert "run.py" in res["traceback"]
FRAME_END = "Try again. Return only the code."
agent.count_tokens = lambda text: len(text.split())  # fake tokenizer: 1 word = 1 token (no download)


def words(n):
    return " ".join(["word"] * n)


def fixed_chat(text, ptok=10, ctok=5):
    calls = []
    def chat_fn(messages):
        calls.append(messages)
        return {"text": text, "prompt_tokens": ptok, "completion_tokens": ctok}
    return chat_fn, calls


# 5. A: constant text, no extra cost
fb = get_feedback("A", p, res, wrong_code)
assert "incorrect" in fb["text"] and fb["text"].endswith(FRAME_END)
assert fb["prompt_tokens"] == fb["completion_tokens"] == 0
print("5 OK: A is the constant frame, zero extra tokens")

# 6. B: raw traceback, temp path hidden, same frame, no model call
chat_fn, calls = fixed_chat("unused")
fb = get_feedback("B", p, res, wrong_code, chat_fn)
assert "AssertionError" in fb["text"] and "run.py" not in fb["text"]
assert "solution.py" in fb["text"] and fb["text"].endswith(FRAME_END) and not calls
print("6 OK: B sends the traceback, hides the temp path, makes no model call")

# 7. C: matches B's length in tokens; rescales its word request after a miss; flags failures
target = agent.count_tokens(clean_traceback(res["traceback"]))
chat_fn, calls = fixed_chat(words(target))
fb = get_feedback("C", p, res, wrong_code, chat_fn)
assert len(calls) == 1 and fb["prompt_tokens"] == 10 and fb["completion_tokens"] == 5
assert f"about {round(target * 0.75)} words" in calls[0][0]["content"]
assert fb["target_len"] == target and fb["actual_len"] == target and fb["length_ok"] is True
chat_fn, calls = fixed_chat(words(target * 3))
fb = get_feedback("C", p, res, wrong_code, chat_fn)
assert len(calls) == C_MAX_TRIES and fb["prompt_tokens"] == 10 * C_MAX_TRIES
assert fb["length_ok"] is False and fb["actual_len"] == target * 3 and fb["text"].endswith(FRAME_END)
assert calls[1][0]["content"] != calls[0][0]["content"]  # word request was rescaled after the miss
print("7 OK: C matches length in tokens, rescales after a miss, flags failures, sums tokens")

# 8. D and E: critic sees the problem, code and traceback; E asks for the 3 parts; tokens counted
for cond, marker in (("D", "one or two sentences"), ("E", "Direction for the fix")):
    chat_fn, calls = fixed_chat("The code returns its input unchanged.", 40, 12)
    fb = get_feedback(cond, p, res, wrong_code, chat_fn)
    sent = calls[0][0]["content"]
    assert marker in sent and "intersperse" in sent and "return numbers" in sent
    assert "AssertionError" in sent and "run.py" not in sent
    assert fb["text"].startswith("The code returns") and fb["text"].endswith(FRAME_END)
    assert fb["prompt_tokens"] == 40 and fb["completion_tokens"] == 12 and len(calls) == 1
print("8 OK: D and E get identical inputs, differ only in instruction, tokens counted")

# 9. Whole loop under D: gen -> critic -> gen; critic tokens land on the attempt-2 row
with tempfile.TemporaryDirectory() as tmp:
    log = AttemptLogger("t9", results_dir=tmp)
    chat_fn, seen = fake_model([WRONG, "Critic says: you never insert the delimiter.", RIGHT])
    assert run_problem(p, "D", log, chat_fn=chat_fn) == 2
    rows = read(log)
    assert rows[0]["feedback_prompt_tokens"] == "0" and rows[1]["feedback_length_ok"] == ""
    assert rows[1]["feedback_prompt_tokens"] == "10" and rows[1]["feedback_completion_tokens"] == "5"
    assert "never insert the delimiter" in rows[1]["feedback_sent"]
    assert seen[2][-1]["content"] == rows[1]["feedback_sent"]
print("9 OK: loop works under D, critic tokens logged on the attempt that used the feedback")

# 10. Whole loop under C: length-match info lands on the attempt that received the feedback
with tempfile.TemporaryDirectory() as tmp:
    log = AttemptLogger("t10", results_dir=tmp)
    ok_len = agent.count_tokens(clean_traceback(res["traceback"]))
    chat_fn, seen = fake_model([WRONG, words(ok_len), RIGHT])
    assert run_problem(p, "C", log, chat_fn=chat_fn) == 2
    rows = read(log)
    assert rows[0]["feedback_target_len"] == "" and rows[0]["feedback_length_ok"] == ""
    assert rows[1]["feedback_length_ok"] == "1" and rows[1]["feedback_actual_len"] == rows[1]["feedback_target_len"]
print("10 OK: loop works under C, length-match info logged")

# 11. Seed: llm.chat sends the seed to Ollama only when given; the logger records it
import llm
sent = []
class _Resp:
    def raise_for_status(self): pass
    def json(self): return {"message": {"content": "x"}, "prompt_eval_count": 1, "eval_count": 1}
_orig_post = llm.requests.post
llm.requests.post = lambda url, json=None, timeout=None: (sent.append(json), _Resp())[1]
try:
    llm.chat([{"role": "user", "content": "hi"}])
    llm.chat([{"role": "user", "content": "hi"}], seed=3)
finally:
    llm.requests.post = _orig_post
assert "seed" not in sent[0]["options"] and sent[1]["options"]["seed"] == 3
assert sent[1]["options"]["temperature"] == llm.TEMPERATURE
with tempfile.TemporaryDirectory() as tmp:
    log = AttemptLogger("t11", results_dir=tmp, seed=4)
    chat_fn, _ = fake_model([RIGHT])
    assert run_problem(p, "A", log, chat_fn=chat_fn) == 1
    assert read(log)[0]["seed"] == "4"
    log2 = AttemptLogger("t11b", results_dir=tmp)
    run_problem(p, "A", log2, chat_fn=chat_fn)
    assert read(log2)[0]["seed"] == ""
print("11 OK: seed reaches Ollama options only when set, and is logged per row")
