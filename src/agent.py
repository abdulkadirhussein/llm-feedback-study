"""Agent loop: generate -> execute -> (feedback -> regenerate) up to MAX_ATTEMPTS attempts in total.

Run dev trials from agent/:  python src/agent.py <run_id> <condition> <problem numbers...>
  e.g.  python src/agent.py dev1 A 5 50 120
Dev trials write to results/dev/<run_id>.csv (safe to delete). Real runs will write to results/.
"""
import sys

from llm import chat
from executor import extract_code, run_code
from logger import AttemptLogger, RESULTS_DIR
from test_one import load_problems

MAX_ATTEMPTS = 5  # attempts in total: 1 initial + up to 4 repairs (decisions.md, 2026-11-01)
INITIAL_PROMPT = "Complete this Python function. Return only the code.\n\n"


# --- Feedback conditions. Each takes (problem, result, code) and returns the feedback text. ---
def feedback_A(problem, result, code):
    """Condition A: no information, just 'incorrect, try again' (placeholder wording)."""
    return "That solution is incorrect. Try again. Return only the code."


FEEDBACK = {"A": feedback_A}  # B, C, D, E are added in Ch5


def get_feedback(condition, problem, result, code):
    if condition not in FEEDBACK:
        raise NotImplementedError(f"Condition {condition} is not built yet (Ch5).")
    return FEEDBACK[condition](problem, result, code)


def run_problem(problem, condition, logger, chat_fn=chat, max_attempts=MAX_ATTEMPTS):
    """Run one problem under one condition. Logs every attempt.
    Returns the attempt number that passed, or None if it never passed."""
    messages = [{"role": "user", "content": INITIAL_PROMPT + problem["prompt"]}]
    feedback = ""  # feedback received BEFORE this attempt (empty on attempt 1)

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
        )

        if result["passed"]:
            return attempt
        if attempt == max_attempts:
            break

        feedback = get_feedback(condition, problem, result, code)
        messages.append({"role": "assistant", "content": reply["text"]})
        messages.append({"role": "user", "content": feedback})
    return None


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit("Usage: python src/agent.py <run_id> <condition> <problem numbers...>")
    run_id, condition = sys.argv[1], sys.argv[2]
    numbers = [int(n) for n in sys.argv[3:]]
    problems = load_problems()
    logger = AttemptLogger(run_id, results_dir=RESULTS_DIR / "dev")
    for n in numbers:
        problem = problems[n]
        solved_at = run_problem(problem, condition, logger)
        status = f"solved at attempt {solved_at}" if solved_at else "NOT solved"
        print(f"{problem['task_id']}: {status}")
    print(f"Log: {logger.path}")
