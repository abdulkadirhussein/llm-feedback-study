"""Attempt logger: appends one CSV row per attempt to the top-level results/ folder.
Rows are flushed to disk immediately, so a crash mid-run loses nothing."""
import csv
import os
from datetime import datetime, timezone
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"

COLUMNS = [
    "timestamp", "run_id", "task_id", "condition", "attempt",
    "passed", "assertions_passed", "assertions_total", "error_type",
    "feedback_sent", "llm_response", "prompt_tokens", "completion_tokens",
    "feedback_prompt_tokens", "feedback_completion_tokens",
    "feedback_target_len", "feedback_actual_len", "feedback_length_ok",
    "seed",
]


class AttemptLogger:
    def __init__(self, run_id, results_dir=RESULTS_DIR, seed=None):
        self.run_id = run_id
        self.seed = seed
        results_dir = Path(results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)
        self.path = results_dir / f"{run_id}.csv"
        if not self.path.exists() or self.path.stat().st_size == 0:
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=COLUMNS).writeheader()

    def log(self, task_id, condition, attempt, passed, assertions_passed, assertions_total,
            error_type, feedback_sent, llm_response, prompt_tokens, completion_tokens,
            feedback_prompt_tokens=0, feedback_completion_tokens=0,
            feedback_target_len=None, feedback_actual_len=None, feedback_length_ok=None):
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "run_id": self.run_id,
            "task_id": task_id,
            "condition": condition,
            "attempt": attempt,
            "passed": int(bool(passed)),
            "assertions_passed": assertions_passed,
            "assertions_total": assertions_total,
            "error_type": error_type or "",
            "feedback_sent": feedback_sent or "",
            "llm_response": llm_response,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "feedback_prompt_tokens": feedback_prompt_tokens,
            "feedback_completion_tokens": feedback_completion_tokens,
            "feedback_target_len": "" if feedback_target_len is None else feedback_target_len,
            "feedback_actual_len": "" if feedback_actual_len is None else feedback_actual_len,
            "feedback_length_ok": "" if feedback_length_ok is None else int(bool(feedback_length_ok)),
            "seed": "" if self.seed is None else self.seed,
        }
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=COLUMNS).writerow(row)
            f.flush()
            os.fsync(f.fileno())
