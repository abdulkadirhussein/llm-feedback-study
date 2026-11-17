"""Full run: every condition on a problem set under ONE seed, written to results/ (not results/dev/).

Run from agent/:
  python src/run_full.py --seed 1 --set all        # main run: 164 problems x A-E, seed 1
  python src/run_full.py --seed 2 --set failing    # repeat on the 18 pre-specified failing problems
                                                   # (also seeds 3, 4, 5; seed 1 comes from the main run)
  python src/run_full.py --seed 1 --set failing --limit 1   # smoke test -> results/smoke_failing_s1.csv

Output: results/full_<set>_s<seed>.csv (one row per attempt) and results/full_<set>_s<seed>_info.json
(versions, model digest, git commit; one entry per start/restart).
Problems run in order, all five conditions per problem, so a partial run is balanced across conditions.
RESUMABLE: if it stops (Ctrl-C, sleep, crash), run the SAME command again. Finished problem x condition
pairs are skipped; a half-finished pair is dropped and redone (the old file is copied to *.bak.csv first).
Every model call uses the seed (decisions.md, 2026-11-16). Check the output with src/check_data.py.
"""
import argparse
import csv
import json
import platform
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import requests

import llm
from agent import run_problem, FEEDBACK, MAX_ATTEMPTS
from logger import AttemptLogger, COLUMNS, RESULTS_DIR
from test_one import load_problems

# The 18 problems that failed at attempt 1 in the unseeded scan_A (decisions.md, 2026-11-16, part 2).
FAILING_SET = [10, 26, 33, 39, 75, 93, 95, 115, 120, 121, 127, 129, 130, 132, 134, 141, 145, 163]
AGENT_DIR = Path(__file__).resolve().parents[1]


def problem_numbers(set_name, n_problems):
    return list(range(n_problems)) if set_name == "all" else list(FAILING_SET)


def _get(path):
    base = llm.URL.rsplit("/api/", 1)[0]
    return requests.get(base + path, timeout=5).json()


def preflight():
    """Real runs only: Ollama must be running and the model tag installed."""
    try:
        _get("/api/version")
        tags = _get("/api/tags").get("models", [])
    except Exception as e:
        sys.exit(f"Ollama is not reachable ({e.__class__.__name__}). Open the Ollama app "
                 f"(or run `ollama serve`) and try again.")
    names = {m.get("name") for m in tags} | {m.get("model") for m in tags}
    if llm.MODEL not in names:
        sys.exit(f"Model {llm.MODEL} is not installed. Run:  ollama pull {llm.MODEL}")


def _git(*args):
    try:
        out = subprocess.run(["git", "--no-optional-locks", "-C", str(AGENT_DIR), *args],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def environment_info():
    """Everything the methodology has to state about the software (decisions.md, open item 'versions')."""
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "model_tag": llm.MODEL, "temperature": llm.TEMPERATURE, "max_attempts": MAX_ATTEMPTS}
    packages = {}
    for name in ("requests", "transformers", "tokenizers", "numpy"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    info["packages"] = packages
    try:
        info["ollama_version"] = _get("/api/version").get("version")
    except Exception as e:
        info["ollama_version"] = f"unavailable ({e.__class__.__name__})"
    try:
        tags = _get("/api/tags").get("models", [])
        m = [x for x in tags if llm.MODEL in (x.get("name"), x.get("model"))]
        info["model"] = ({k: m[0].get(k) for k in ("name", "digest", "size", "modified_at", "details")}
                         if m else "model tag not found in the Ollama model list")
    except Exception as e:
        info["model"] = f"unavailable ({e.__class__.__name__})"
    info["git_commit"] = _git("rev-parse", "HEAD")
    porcelain = _git("status", "--porcelain")
    info["git_dirty"] = None if porcelain is None else bool(porcelain)
    return info


def write_info(results_dir, run_id, entry):
    path = Path(results_dir) / f"{run_id}_info.json"
    entries = json.loads(path.read_text()) if path.exists() else []
    entries.append(entry)
    path.write_text(json.dumps(entries, indent=2))
    return path


def prepare_resume(path, seed, max_attempts):
    """Return the set of finished (task_id, condition) pairs. Half-finished pairs are removed from the
    file (a copy of the old file is kept as <name>.bak.csv) so they are redone cleanly."""
    if not path.exists() or path.stat().st_size == 0:
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            sys.exit(f"{path.name} has different columns than the logger writes; refusing to append to it.")
        rows = list(reader)
    other_seeds = {r["seed"] for r in rows} - {str(seed)}
    if other_seeds:
        sys.exit(f"{path.name} already holds rows with seed {sorted(other_seeds)}, not {seed}. "
                 f"Refusing to mix seeds in one file.")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["task_id"], r["condition"])].append(r)
    done, partial = set(), set()
    for key, rs in groups.items():
        in_order = [int(r["attempt"]) for r in rs] == list(range(1, len(rs) + 1))
        finished = rs[-1]["passed"] == "1" or len(rs) == max_attempts
        (done if in_order and finished else partial).add(key)
    if partial:
        shutil.copyfile(path, path.with_name(path.stem + ".bak" + path.suffix))
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            for r in rows:
                if (r["task_id"], r["condition"]) not in partial:
                    writer.writerow(r)
    return done


def run(set_name, seed, conditions, limit=None, run_id=None, chat_fn=None,
        results_dir=RESULTS_DIR, log=print):
    problems = load_problems()
    numbers = problem_numbers(set_name, len(problems))
    if limit:
        numbers = numbers[:limit]
    if run_id is None:
        run_id = f"{'smoke' if limit else 'full'}_{set_name}_s{seed}"
    if chat_fn is None:
        preflight()
        chat_fn = lambda messages: llm.chat(messages, seed=seed)  # same seed on every call
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    path = Path(results_dir) / f"{run_id}.csv"
    done = prepare_resume(path, seed, MAX_ATTEMPTS)
    logger = AttemptLogger(run_id, results_dir=results_dir, seed=seed)

    env = environment_info()
    info_path = write_info(results_dir, run_id, {
        "started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seed": seed,
        "set": set_name, "problems": len(numbers), "conditions": conditions,
        "pairs_already_done": len(done), **env})
    if env.get("git_dirty"):
        log("WARNING: agent/ has uncommitted changes. For the real run, commit first, so the commit hash "
            "in the info file identifies exactly the code that was used.")
    log(f"Run {run_id}: seed {seed}, {len(numbers)} problems x {len(conditions)} conditions "
        f"({len(done)} pairs already done). Log: {path}  Info: {info_path.name}")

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
                solved_at = run_problem(problem, cond, logger, chat_fn=chat_fn)
                ran += 1
                status = f"solved at attempt {solved_at}" if solved_at else "NOT solved"
                log(f"[{idx}/{total}] {problem['task_id']} {cond}: {status} "
                    f"({time.time() - t0:.0f}s; {(time.time() - start) / 60:.1f} min elapsed)")
    except KeyboardInterrupt:
        log("Interrupted. Run the same command again to resume; the unfinished pair is redone.")
        raise SystemExit(130)
    log(f"Done: {ran} pairs run, {skipped} skipped (already complete), {(time.time() - start) / 60:.1f} min. "
        f"Next:  python src/check_data.py {path}")
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, required=True, help="seed used for every model call in this run")
    p.add_argument("--set", dest="set_name", choices=["all", "failing"], default="all")
    p.add_argument("--conditions", nargs="+", default=sorted(FEEDBACK))
    p.add_argument("--limit", type=int, help="only the first N problems; writes to a smoke_* file")
    p.add_argument("--run-id", help="override the output name (default full_<set>_s<seed>)")
    a = p.parse_args(argv)
    bad = [c for c in a.conditions if c not in FEEDBACK]
    if bad:
        p.error(f"unknown condition(s) {bad}; expected from {sorted(FEEDBACK)}")
    run(a.set_name, a.seed, a.conditions, a.limit, a.run_id)


if __name__ == "__main__":
    main()
