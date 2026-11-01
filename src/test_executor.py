"""Sanity checks for the executor. Run from agent/:  python src/test_executor.py"""
from executor import run_code, extract_code
from test_one import load_problems

p = load_problems()[5]

# 1. The correct solution must pass
print("canonical:", run_code(p, p["canonical_solution"])["passed"])          # expect True

# 2. A wrong answer must fail with AssertionError
wrong = "def intersperse(numbers, delimeter):\n    return numbers\n"
r = run_code(p, wrong)
print("wrong:", r["passed"], r["error_type"])                                # expect False AssertionError

# 3. An infinite loop must time out
loop = "def intersperse(numbers, delimeter):\n    while True:\n        pass\n"
r = run_code(p, loop)
print("loop:", r["passed"], r["error_type"])                                 # expect False Timeout

# 4. A syntax error must be caught
r = run_code(p, "def intersperse(:\n")
print("syntax:", r["passed"], r["error_type"])                               # expect False SyntaxError

# 5. Fence extraction
print("fence:", repr(extract_code("text\n```python\nx = 1\n```\nmore")))     # expect 'x = 1\n'

# 6. Assertion counting: canonical passes all, wrong passes fewer, syntax error passes none
r = run_code(p, p["canonical_solution"])
print("counts canonical:", r["assertions_passed"], "/", r["assertions_total"])   # expect N / N
r = run_code(p, wrong)
print("counts wrong:", r["assertions_passed"], "/", r["assertions_total"])       # expect < N
r = run_code(p, "def intersperse(:\n")
print("counts syntax:", r["assertions_passed"], "/", r["assertions_total"])      # expect 0 / N
