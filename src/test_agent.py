"""Test the loop logic with a fake model (no Ollama needed). Run from agent/:  python src/test_agent.py"""
import csv
import tempfile

from agent import run_problem, get_feedback, MAX_ATTEMPTS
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

# 4. Unbuilt conditions fail loudly instead of silently running as A
try:
    get_feedback("B", p, {}, "")
    raise SystemExit("4 FAILED: condition B should not be built yet")
except NotImplementedError:
    print("4 OK: unbuilt conditions raise NotImplementedError")
