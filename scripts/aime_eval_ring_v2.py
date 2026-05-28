import re, json, time
from vllm import LLM, SamplingParams

# Load problems from the original results
with open("/workspace/results/ring-mini-2.0/aime_2024.json") as f:
    orig = json.load(f)

PROBLEMS = [{"id": r["id"], "problem": None, "answer": r["answer"]} for r in orig["results"]]

# Reload problems from ling's file since it has the text
with open("/workspace/results/ling-mini-2.0/aime_2024.json") as f:
    ling = json.load(f)
for i, r in enumerate(ling["results"]):
    PROBLEMS[i]["problem"] = r.get("problem", None)

# If problems weren't saved, use the prompt template
PROMPT = """Solve the following math competition problem. Think step by step, then give your final answer as a single integer between 0 and 999.

Problem: {problem}

Show your work, then write your final answer on its own line in the format:
ANSWER: <number>"""

def extract_answer(text):
    # Strip thinking tags first
    if "</think>" in text:
        text = text.split("</think>")[-1]
    
    patterns = [
        r'ANSWER:\s*(\d+)',
        r'\\boxed\{(\d+)\}',
        r'answer is\s*[\$\\]*(\d+)',
        r'answer:\s*(\d+)',
        r'final answer[:\s]*(\d+)',
        r'= (\d+)\s*$',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
        if match:
            return int(match.group(1))
    numbers = re.findall(r'\b(\d+)\b', text)
    if numbers:
        return int(numbers[-1])
    return None

llm = LLM(model="inclusionAI/Ring-mini-2.0", trust_remote_code=True, dtype="bfloat16",
          download_dir="/workspace/hf_cache/hub", gpu_memory_utilization=0.85,
          max_model_len=16384, enforce_eager=True)

params = SamplingParams(max_tokens=8192, temperature=0.0)

# Rebuild prompts from ling's saved data
with open("/workspace/results/ling-mini-2.0/aime_2024.json") as f:
    ling_data = json.load(f)

prompts = []
for r in ling_data["results"]:
    # Extract problem text from the response metadata or reconstruct
    prompts.append(PROMPT.format(problem=r["id"]))

# Actually we need the real problems - pull from the eval script
import importlib.util
spec = importlib.util.spec_from_file_location("aime", "/workspace/scripts/aime_eval.py")
mod = importlib.util.module_from_spec(spec)

# Just hardcode loading from the original script
import sys
sys.path.insert(0, "/workspace/scripts")
from aime_eval import AIME_2024, PROMPT_TEMPLATE

prompts = [PROMPT_TEMPLATE.format(problem=p["problem"]) for p in AIME_2024]

print(f"Running Ring-mini-2.0 AIME eval with 8192 max tokens...")
start = time.time()
outputs = llm.generate(prompts, params)
elapsed = time.time() - start
print(f"Generation took {elapsed:.1f}s ({elapsed/30:.1f}s per problem)\n")

correct = 0
results = []
for i, (prob, out) in enumerate(zip(AIME_2024, outputs)):
    response = out.outputs[0].text
    predicted = extract_answer(response)
    is_correct = predicted == prob["answer"]
    if is_correct:
        correct += 1
    status = "Y" if is_correct else "X"
    think_closed = "</think>" in response
    print(f"{status} {prob['id']}: predicted={predicted}, actual={prob['answer']}, think_closed={think_closed}, tokens={len(response.split())}")
    results.append({"id": prob["id"], "answer": prob["answer"], "predicted": predicted,
                    "correct": is_correct, "think_closed": think_closed, "response": response})

accuracy = correct / 30
print(f"\nAIME 2024 (Ring-mini-2.0, 8192 tokens): {correct}/30 = {accuracy*100:.1f}%")
print(f"AIME I: {sum(1 for r in results[:15] if r['correct'])}/15")
print(f"AIME II: {sum(1 for r in results[15:] if r['correct'])}/15")
print(f"Think closed: {sum(1 for r in results if r['think_closed'])}/30")

with open("/workspace/results/ring-mini-2.0/aime_2024_v2.json", "w") as f:
    json.dump({"model": "inclusionAI/Ring-mini-2.0", "benchmark": "AIME_2024",
               "max_tokens": 8192, "accuracy": accuracy, "correct": correct,
               "total": 30, "results": results}, f, indent=2)
print("Saved to /workspace/results/ring-mini-2.0/aime_2024_v2.json")
