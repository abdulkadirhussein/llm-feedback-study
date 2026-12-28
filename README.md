# Critic-generated feedback for LLM self-correction

Code and logs for the MSc dissertation *Evaluating Critic-Generated Feedback Strategies for LLM
Self-Correction in Autonomous Code Generation* (Abdulkadir Hussein, Aston University).

Five feedback conditions (A none, B traceback, C length-matched rewording, D minimal critic,
E structured critic) on HumanEval with Qwen2.5-Coder-7B-Instruct (q8_0) running in Ollama 0.40.16.

## Layout
- `agent/` agent loop, executor, logger, run scripts, tests; prompts are in `agent/src/agent.py`
- `analysis/` analysis scripts
- `results/` main run (seed 1), repeats (seeds 2-5), per-attempt-seed rerun (`peratt_*`),
  first-attempt scan (`dev/scan_A.csv`), leakage labels and analysis outputs

## Running
    pip install -r requirements.txt
    ollama pull qwen2.5-coder:7b-instruct-q8_0
    cd agent && python src/run_full.py --seed 1 --set all
    cd .. && python analysis/analyse.py && python analysis/analyse_exact.py

The run scripts skip problems already logged: move the CSVs in `results/` aside to rerun from scratch.

Model-written code is executed in a subprocess with a timeout only. Run it on a machine you trust it on.
Package versions for each run are recorded in the `_info.json` files.

## Dataset
`agent/data/HumanEval.jsonl` is from https://github.com/openai/human-eval (MIT licence, (c) OpenAI).
