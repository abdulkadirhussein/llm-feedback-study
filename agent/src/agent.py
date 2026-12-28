"""Agent loop: generate -> execute -> (feedback -> regenerate) up to MAX_ATTEMPTS attempts in total.

Run dev trials from agent/:  python src/agent.py <run_id> <condition> <problem numbers...> [--seed N]
  e.g.  python src/agent.py dev1 A 5 50 120 --seed 1
With --seed N every model call in the run (generator, critic, rephrase) uses seed N, so the run can be
repeated exactly; the seed is logged in a column. Without it the run is unseeded.
Dev trials write to results/dev/<run_id>.csv (safe to delete). Real runs will write to results/.

Conditions (decisions.md, 2026-11-04):
  A  no information            B  raw traceback
  C  neutral rephrasing of B, length-matched to B in tokens (no new insight)
  D  minimal LLM critic        E  structured LLM critic
Every condition is sent inside the identical frame() below, so only the content differs.
"""
import re
import sys

from llm import chat
from lengths import count_tokens
from executor import extract_code, run_code
from logger import AttemptLogger, RESULTS_DIR
from test_one import load_problems

MAX_ATTEMPTS = 5  # attempts in total: 1 initial + up to 4 repairs (decisions.md, 2026-11-01)
INITIAL_PROMPT = "Complete this Python function. Return only the code.\n\n"

LENGTH_TOLERANCE = 0.10  # condition C must be within +/-10% of B's length (in tokens)
C_MAX_TRIES = 3          # rephrase attempts before keeping the closest length
WORDS_PER_TOKEN = 0.75   # first guess for the word count to request; rescaled after each miss

C_INSTRUCTION = (
    "Rewrite the following error message in plain English. Describe only what the message "
    "literally says. Do not diagnose the cause, do not comment on the code's logic and do not "
    "suggest a fix. Write about {words} words."
)
D_INSTRUCTION = (
    "You are reviewing code that failed its tests. In one or two sentences, say what is wrong "
    "with the code. Do not write any code and do not give the corrected solution."
)
E_INSTRUCTION = (
    "You are reviewing code that failed its tests. Reply in exactly three parts, labelled:\n"
    "Error type: <the kind of error>\n"
    "Why the logic fails: <what the code does wrong>\n"
    "Direction for the fix: <what to change, in words>\n"
    "Do not write any code and do not give the corrected solution."
)
# D and E receive exactly the same inputs; only the instruction above differs.
CRITIC_INPUT = (
    "Problem:\n{prompt}\n\nSubmitted code:\n```python\n{code}\n```\n\nError message:\n{error}"
)


def frame(content):
    """Identical wrapper for every condition, so only `content` differs between them."""
    return f"{content}\n\nTry again. Return only the code."


def clean_traceback(tb):
    """Hide the temp-file name so B/C/D/E never see the sandbox path (line numbers are kept)."""
    return re.sub(r'File "[^"]*run\.py"', 'File "solution.py"', tb)


def _feedback(text, prompt_tokens=0, completion_tokens=0,
              target_len=None, actual_len=None, length_ok=None):
    return {"text": text, "prompt_tokens": prompt_tokens or 0,
            "completion_tokens": completion_tokens or 0,
            "target_len": target_len, "actual_len": actual_len, "length_ok": length_ok}


# --- Feedback conditions. Each takes (problem, result, code, chat_fn) and returns a dict
# {"text", "prompt_tokens", "completion_tokens"}; the tokens are the extra critic/rephrase cost. ---
def feedback_A(problem, result, code, chat_fn):
    """Condition A: no information, just 'incorrect' (wording is frozen at the pilot)."""
    return _feedback(frame("That solution is incorrect."))


def feedback_B(problem, result, code, chat_fn):
    """Condition B: the raw traceback, exactly what a user would see."""
    return _feedback(frame(clean_traceback(result["traceback"])))


def feedback_C(problem, result, code, chat_fn):
    """Condition C: B's traceback rephrased in neutral words, length-matched to B IN TOKENS
    (Qwen tokenizer, within +/-LENGTH_TOLERANCE). The model cannot count tokens, so we ask for a
    number of words and rescale that request after each miss. Up to C_MAX_TRIES tries; keeps the
    closest and flags length_ok=False if none lands in tolerance."""
    source = clean_traceback(result["traceback"])
    target = max(count_tokens(source), 1)
    want_words = max(round(target * WORDS_PER_TOKEN), 1)
    best, best_gap, best_len, ptok, ctok = None, None, None, 0, 0
    for _ in range(C_MAX_TRIES):
        prompt = C_INSTRUCTION.format(words=want_words) + "\n\nError message:\n" + source
        reply = chat_fn([{"role": "user", "content": prompt}])
        ptok += reply["prompt_tokens"] or 0
        ctok += reply["completion_tokens"] or 0
        text = reply["text"].strip()
        actual = count_tokens(text)
        gap = abs(actual - target) / target
        if best is None or gap < best_gap:
            best, best_gap, best_len = text, gap, actual
        if gap <= LENGTH_TOLERANCE:
            break
        want_words = max(round(want_words * target / max(actual, 1)), 1)
    return _feedback(frame(best), ptok, ctok, target_len=target, actual_len=best_len,
                     length_ok=best_gap <= LENGTH_TOLERANCE)


def _critic(instruction, problem, result, code, chat_fn):
    prompt = instruction + "\n\n" + CRITIC_INPUT.format(
        prompt=problem["prompt"], code=code.strip(),
        error=clean_traceback(result["traceback"]))
    reply = chat_fn([{"role": "user", "content": prompt}])
    return _feedback(frame(reply["text"].strip()),
                     reply["prompt_tokens"], reply["completion_tokens"])


def feedback_D(problem, result, code, chat_fn):
    """Condition D: minimal LLM critic (one or two sentences)."""
    return _critic(D_INSTRUCTION, problem, result, code, chat_fn)


def feedback_E(problem, result, code, chat_fn):
    """Condition E: structured LLM critic (error type, why it fails, direction; no answer)."""
    return _critic(E_INSTRUCTION, problem, result, code, chat_fn)


FEEDBACK = {"A": feedback_A, "B": feedback_B, "C": feedback_C,
            "D": feedback_D, "E": feedback_E}


def get_feedback(condition, problem, result, code, chat_fn=chat):
    if condition not in FEEDBACK:
        raise ValueError(f"Unknown condition {condition!r}; expected one of {sorted(FEEDBACK)}.")
    return FEEDBACK[condition](problem, result, code, chat_fn)


def run_problem(problem, condition, logger, chat_fn=chat, max_attempts=MAX_ATTEMPTS):
    """Run one problem under one condition. Logs every attempt.
    Returns the attempt number that passed, or None if it never passed."""
    messages = [{"role": "user", "content": INITIAL_PROMPT + problem["prompt"]}]
    feedback, fb_ptok, fb_ctok = "", 0, 0  # feedback received BEFORE this attempt
    fb_len = {}  # condition C length-match info for that feedback

    for attempt in range(1, max_attempts + 1):
        reply = chat_fn(messages)
        code = extract_code(reply["text"])
        result = run_code(problem, code)

        logger.log(
            task_id=problem["task_id"], condition=condition, attempt=attempt,
            passed=result["passed"],
            assertions_passed=result["assertions_passed"],
            assertions_total=result["assertions_total"],
            error_type=result["error_type"], feedback_sent=feedback,
            llm_response=reply["text"],
            prompt_tokens=reply["prompt_tokens"],
            completion_tokens=reply["completion_tokens"],
            feedback_prompt_tokens=fb_ptok, feedback_completion_tokens=fb_ctok,
            feedback_target_len=fb_len.get("target_len"),
            feedback_actual_len=fb_len.get("actual_len"),
            feedback_length_ok=fb_len.get("length_ok"),
        )

        if result["passed"]:
            return attempt
        if attempt == max_attempts:
            break

        fb = get_feedback(condition, problem, result, code, chat_fn)
        feedback, fb_ptok, fb_ctok = fb["text"], fb["prompt_tokens"], fb["completion_tokens"]
        fb_len = fb
        messages.append({"role": "assistant", "content": reply["text"]})
        messages.append({"role": "user", "content": feedback})
    return None


if __name__ == "__main__":
    args = sys.argv[1:]
    seed = None
    if "--seed" in args:
        i = args.index("--seed")
        seed = int(args[i + 1])
        del args[i:i + 2]
    if len(args) < 3:
        sys.exit("Usage: python src/agent.py <run_id> <condition> <problem numbers...> [--seed N]")
    run_id, condition = args[0], args[1]
    numbers = [int(n) for n in args[2:]]
    problems = load_problems()
    logger = AttemptLogger(run_id, results_dir=RESULTS_DIR / "dev", seed=seed)
    chat_fn = lambda messages: chat(messages, seed=seed)  # same seed on every call in the run
    for n in numbers:
        problem = problems[n]
        solved_at = run_problem(problem, condition, logger, chat_fn=chat_fn)
        status = f"solved at attempt {solved_at}" if solved_at else "NOT solved"
        print(f"{problem['task_id']}: {status}")
    print(f"Log: {logger.path}")
