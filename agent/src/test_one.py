"""First model call: send one HumanEval problem to the model and print the reply.
Run from the agent/ folder:  python src/test_one.py [problem number]
"""
import json
import sys
from pathlib import Path

from llm import chat

DATA = Path(__file__).resolve().parent.parent / "data" / "HumanEval.jsonl"


def load_problems():
    with open(DATA) as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    problem = load_problems()[index]
    messages = [
        {"role": "user",
         "content": "Complete this Python function. Return only the code.\n\n" + problem["prompt"]},
    ]
    print(f"Problem: {problem['task_id']}\n")
    result = chat(messages)
    print(result["text"])
    print(f"\n[tokens: prompt={result['prompt_tokens']}, completion={result['completion_tokens']}]")
