"""Model -> executor on one problem. Run from agent/:  python src/try_problem.py [problem number]"""
import sys

from llm import chat
from executor import extract_code, run_code
from test_one import load_problems

index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
problem = load_problems()[index]
messages = [{"role": "user",
             "content": "Complete this Python function. Return only the code.\n\n" + problem["prompt"]}]

print(f"Problem: {problem['task_id']}")
reply = chat(messages)
code = extract_code(reply["text"])
result = run_code(problem, code)

print(f"Passed: {result['passed']}")
print(f"Error type: {result['error_type']}")
if result["traceback"]:
    print("Traceback (last 5 lines):")
    print("\n".join(result["traceback"].splitlines()[-5:]))
print(f"[tokens: prompt={reply['prompt_tokens']}, completion={reply['completion_tokens']}]")
