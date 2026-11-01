"""Sandboxed executor: runs model-written code against HumanEval tests in a timed subprocess."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

TIMEOUT = 10  # seconds


def extract_code(reply):
    """Return the first fenced code block, or the raw reply if there is no fence."""
    match = re.search(r"```(?:python)?\s*\n(.*?)```", reply, re.DOTALL)
    return match.group(1) if match else reply


def run_code(problem, model_code):
    """Run prompt + model code + tests. Returns dict: passed, error_type, traceback."""
    script = (
        problem["prompt"] + "\n\n"       # prompt first, so helper functions exist
        + model_code + "\n\n"            # model code second, later definitions win
        + problem["test"] + "\n\n"
        + f"check({problem['entry_point']})\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "run.py"
        path.write_text(script)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(path)],
                capture_output=True, text=True, timeout=TIMEOUT, cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "error_type": "Timeout",
                    "traceback": f"Execution timed out after {TIMEOUT} seconds."}
    if proc.returncode == 0:
        return {"passed": True, "error_type": None, "traceback": ""}
    stderr = proc.stderr.strip()
    last_line = stderr.splitlines()[-1] if stderr else ""
    error_type = last_line.split(":")[0].strip() or "UnknownError"
    return {"passed": False, "error_type": error_type, "traceback": stderr}
