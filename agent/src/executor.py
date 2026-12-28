"""Sandboxed executor: runs model-written code against HumanEval tests in a timed subprocess.

Two runs per attempt:
  1. The ORIGINAL tests -> pass/fail, error type, raw traceback (what feedback B sends).
  2. An INSTRUMENTED copy of the tests where every assert is wrapped so all of them run
     and are counted -> assertions passed / total (feeds the regression-rate metric).
"""
import ast
import re
import subprocess
import sys
import tempfile
from pathlib import Path

TIMEOUT = 10  # seconds per subprocess
MARK = "@@ASSERT@@"

_totals = {}  # task_id -> assertion total, measured once from the canonical solution


def extract_code(reply):
    """Return the first fenced code block, or the raw reply if there is no fence."""
    match = re.search(r"```(?:python)?\s*\n(.*?)```", reply, re.DOTALL)
    return match.group(1) if match else reply


def _run_script(script):
    """Run a script in a fresh temp dir. Returns (returncode, stdout, stderr, timed_out)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "run.py"
        path.write_text(script)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(path)],
                capture_output=True, text=True, timeout=TIMEOUT, cwd=tmp,
            )
            return proc.returncode, proc.stdout, proc.stderr, False
        except subprocess.TimeoutExpired as e:
            out = e.stdout or ""
            if isinstance(out, bytes):
                out = out.decode(errors="replace")
            return None, out, "", True


def _build_script(problem, model_code, test_source):
    return (
        problem["prompt"] + "\n\n"       # prompt first, so helper functions exist
        + model_code + "\n\n"            # model code second, later definitions win
        + test_source + "\n\n"
        + f"check({problem['entry_point']})\n"
    )


def _instrument(test_source):
    """Wrap every assert in try/except that prints a 1 (pass) or 0 (fail) marker.
    Constant `assert True` lines are left alone (they always pass and would inflate counts)."""
    class Wrap(ast.NodeTransformer):
        def visit_Assert(self, node):
            if isinstance(node.test, ast.Constant) and node.test.value is True:
                return node
            template = ast.parse(
                "try:\n    pass\n"
                f"    print('{MARK} 1', flush=True)\n"
                "except Exception:\n"
                f"    print('{MARK} 0', flush=True)\n"
            ).body[0]
            template.body[0] = node
            return template

    tree = Wrap().visit(ast.parse(test_source))
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def count_assertions(problem, model_code):
    """Returns (passed, seen): asserts passed and asserts that ran before the script ended."""
    script = _build_script(problem, model_code, _instrument(problem["test"]))
    _, stdout, _, _ = _run_script(script)
    marks = [line.split()[-1] for line in stdout.splitlines() if line.startswith(MARK)]
    return marks.count("1"), len(marks)


def assertion_total(problem):
    """Total countable asserts for a problem, measured once from the canonical solution."""
    task = problem["task_id"]
    if task not in _totals:
        _, seen = count_assertions(problem, problem["canonical_solution"])
        _totals[task] = seen
    return _totals[task]


def run_code(problem, model_code):
    """Run prompt + model code + tests.
    Returns dict: passed, error_type, traceback, assertions_passed, assertions_total."""
    returncode, _, stderr, timed_out = _run_script(
        _build_script(problem, model_code, problem["test"])
    )
    assertions_passed, _ = count_assertions(problem, model_code)
    assertions_total = assertion_total(problem)

    if timed_out:
        return {"passed": False, "error_type": "Timeout",
                "traceback": f"Execution timed out after {TIMEOUT} seconds.",
                "assertions_passed": assertions_passed, "assertions_total": assertions_total}
    if returncode == 0:
        return {"passed": True, "error_type": None, "traceback": "",
                "assertions_passed": assertions_passed, "assertions_total": assertions_total}
    stderr = stderr.strip()
    last_line = stderr.splitlines()[-1] if stderr else ""
    error_type = last_line.split(":")[0].strip() or "UnknownError"
    return {"passed": False, "error_type": error_type, "traceback": stderr,
            "assertions_passed": assertions_passed, "assertions_total": assertions_total}
