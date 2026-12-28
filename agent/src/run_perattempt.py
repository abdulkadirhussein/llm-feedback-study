"""Per-attempt-seed rerun of conditions B, C and E on the 18 pre-specified failing problems
(supervisor feedback of 10 Dec 2026, point 4; decisions.md 2026-12-10).

WHY: in the original runs every model call in a run used ONE seed at temperature 0.2. That can itself push
the model to repeat its last answer, so the identical-code stuckness (IST) gap might be partly an artefact.
Here every call gets its OWN seed, so repeated answers cannot come from a shared random stream.

SEED SCHEME (per call):  seed = 1000 * repeat + 10 * attempt + k
  repeat  = 1..5 (the repeat number; five repeats, as in the original design)
  attempt = the generator attempt, 1..5
  k       = 0 for the generator call of that attempt; 1, 2, 3 for the critic / rephrase calls that follow
            that (failed) attempt (condition C may need up to 3 rephrase tries; D and E use k = 1)
Attempt 1 has the same seed in every condition (same prompt), so 'attempt 1 identical across conditions'
still holds and still tests determinism. Base seeds (1000, 2000, ...) never coincide with the original
seeds 1-5. The logged 'seed' column holds the base (1000 * repeat).

Run from agent/ (commit agent/ first: the info file records whether the code was dirty):
  python src/run_perattempt.py --repeat 1 --limit 1     # smoke test -> results/smoke_peratt_failing_r1.csv
  python src/run_perattempt.py --repeat 1               # one repeat: 18 problems x B, C, E (54 pairs)
  python src/run_perattempt.py --all-repeats            # repeats 1-5 one after the other
  python src/run_perattempt.py --check 1                # data check of results/peratt_failing_r1.csv
Output: results/peratt_failing_r<R>.csv and ..._info.json. RESUMABLE: run the SAME command again after an
interruption; finished problem x condition pairs are skipped, a half-finished pair is redone (old file kept
as *.bak.csv). Add --conditions A B C D E to include the other conditions.
Analysis: python analysis/analyse_exact.py --peratt   (from the dissertation folder).
"""
import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import llm
from agent import run_problem, FEEDBACK, MAX_ATTEMPTS, INITIAL_PROMPT
from logger import AttemptLogger, RESULTS_DIR
from run_full import FAILING_SET, preflight, environment_info, write_info, prepare_resume
from test_one import load_problems

DEFAULT_CONDITIONS = ["B", "C", "E"]
N_REPEATS = 5
SEED_SCHEME = ("seed = 1000*repeat + 10*attempt + k; k = 0 generator call, 1-3 critic/rephrase calls "
               "after that attempt")


def base_seed(repeat):
    return 1000 * repeat


class PerAttemptSeeder:
    """Wraps a chat function for ONE problem x condition pair so that every call gets its own seed.
    A generator call is recognised by its first message starting with INITIAL_PROMPT; any other call
    (critic, rephrase) belongs to the attempt that just failed."""

    def __init__(self, base, chat):
        self.base, self.chat = base, chat
        self.attempt, self.k, self.seeds = 0, 0, []

    def __call__(self, messages):
        if messages[0]["content"].startswith(INITIAL_PROMPT):
            self.attempt += 1
            self.k = 0
        else:
            self.k += 1
        seed = self.base + 10 * self.attempt + self.k
        self.seeds.append(seed)
        return self.chat(messages, seed)


def run(repeat, conditions, limit=None, run_id=None, chat=None, results_dir=RESULTS_DIR, log=print):
    """chat(messages, seed) -> {"text", "prompt_tokens", "completion_tokens"}; default: the Ollama wrapper."""
    problems = load_problems()
    numbers = list(FAILING_SET)[:limit] if limit else list(FAILING_SET)
    base = base_seed(repeat)
    if run_id is None:
        run_id = f"{'smoke_' if limit else ''}peratt_failing_r{repeat}"
    if chat is None:
        preflight()
        chat = lambda messages, seed: llm.chat(messages, seed=seed)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    path = Path(results_dir) / f"{run_id}.csv"
    done = prepare_resume(path, base, MAX_ATTEMPTS)
    logger = AttemptLogger(run_id, results_dir=results_dir, seed=base)

    env = environment_info()
    info_path = write_info(results_dir, run_id, {
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": base,
        "repeat": repeat, "seed_scheme": SEED_SCHEME, "set": "failing", "problems": len(numbers),
        "conditions": conditions, "pairs_already_done": len(done), **env})
    if env.get("git_dirty"):
        log("WARNING: agent/ has uncommitted changes. For the real run, commit first, so the commit hash "
            "in the info file identifies exactly the code that was used.")
    log(f"Run {run_id}: repeat {repeat} (base seed {base}, per-attempt seeds), {len(numbers)} problems x "
        f"{len(conditions)} conditions ({len(done)} pairs already done). Log: {path}")

    total = len(numbers) * len(conditions)
    start, ran, skipped, idx = time.time(), 0, 0, 0
    try:
        for n in numbers:
            problem = problems[n]
            for cond in conditions:
                idx += 1
                if (problem["task_id"], cond) in done:
                    skipped += 1
                    continue
                t0 = time.time()
                seeder = PerAttemptSeeder(base, chat)  # fresh counters for every pair
                solved_at = run_problem(problem, cond, logger, chat_fn=seeder)
                ran += 1
                status = f"solved at attempt {solved_at}" if solved_at else "NOT solved"
                log(f"[{idx}/{total}] {problem['task_id']} {cond}: {status} "
                    f"({time.time() - t0:.0f}s; {(time.time() - start) / 60:.1f} min elapsed)")
    except KeyboardInterrupt:
        log("Interrupted. Run the same command again to resume; the unfinished pair is redone.")
        raise SystemExit(130)
    log(f"Done: {ran} pairs run, {skipped} skipped (already complete), {(time.time() - start) / 60:.1f} min. "
        f"Next:  python src/run_perattempt.py --check {repeat}")
    return path


def check_file(repeat, conditions):
    from check_data import check
    path = Path(RESULTS_DIR) / f"peratt_failing_r{repeat}.csv"
    errors, warns, report = check(path, FAILING_SET, seed=base_seed(repeat), conditions=conditions)
    print(f"Data check: {path.name} (repeat {repeat}, base seed {base_seed(repeat)}, conditions {conditions})")
    for line in report:
        print(line)
    for title, items in (("ERRORS", errors), ("WARNINGS", warns)):
        print(f"\n{title}: {len(items)}")
        for item in items[:15]:
            print("  -", item)
    print("\nRESULT:", "FAILED" if errors else "OK (no errors)" + (", check the warnings" if warns else ""))
    return 1 if errors else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--repeat", type=int, choices=range(1, N_REPEATS + 1), metavar="R", help="run repeat R (1-5)")
    g.add_argument("--all-repeats", action="store_true", help="run repeats 1-5 in order")
    g.add_argument("--check", type=int, choices=range(1, N_REPEATS + 1), metavar="R", help="data-check repeat R")
    p.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS)
    p.add_argument("--limit", type=int, help="only the first N problems; writes to a smoke_* file")
    a = p.parse_args(argv)
    bad = [c for c in a.conditions if c not in FEEDBACK]
    if bad:
        p.error(f"unknown condition(s) {bad}; expected from {sorted(FEEDBACK)}")
    if a.check:
        return check_file(a.check, a.conditions)
    for r in ([a.repeat] if a.repeat else range(1, N_REPEATS + 1)):
        run(r, a.conditions, a.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
