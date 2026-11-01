"""Check the logger round-trips awkward text. Run from agent/:  python src/test_logger.py
Writes to a temporary folder, NOT to results/."""
import csv
import tempfile

from logger import AttemptLogger, COLUMNS

tricky = 'line one, with a comma\nline two with "quotes"\n```python\nx = 1\n```'

with tempfile.TemporaryDirectory() as tmp:
    log = AttemptLogger("test_run", results_dir=tmp)
    log.log("HumanEval/5", "A", 1, False, 1, 3, "AssertionError", "", tricky, 125, 140)
    log.log("HumanEval/5", "A", 2, True, 3, 3, None, "incorrect, try again", tricky, 150, 130)
    AttemptLogger("test_run", results_dir=tmp)  # reopening must not duplicate the header

    with open(log.path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

assert list(rows[0].keys()) == COLUMNS, "columns wrong"
assert len(rows) == 2, f"expected 2 rows, got {len(rows)}"
assert rows[0]["llm_response"] == tricky, "multi-line text did not round-trip"
assert rows[0]["passed"] == "0" and rows[1]["passed"] == "1"
assert rows[1]["feedback_sent"] == "incorrect, try again"
assert rows[1]["error_type"] == ""
print("logger OK:", len(rows), "rows, text round-trips, header written once")
