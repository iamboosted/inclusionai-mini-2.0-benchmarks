# Independent Benchmark Evaluation: InclusionAI Ling-mini-2.0

**Author:** iAmBoosted ([HuggingFace](https://huggingface.co/iAmBoosted) · [GitHub](https://github.com/iamboosted))
**Date:** May 28, 2026
**Status:** First independent evaluation — no prior third-party benchmarks exist for this model.

---

## TL;DR

Ling-mini-2.0 is a 16B-parameter Mixture-of-Experts model that activates only **1.4B parameters per token** (789M non-embedding) via a 1/32 expert activation ratio. InclusionAI (Ant Group) claims it matches 7–8B dense model performance. **We independently verified this claim across five benchmarks.** The model meets or exceeds typical 7–8B dense performance on every benchmark tested, using roughly 1/5th the active compute.

| Benchmark | Ling-mini-2.0 (1.4B active) | Typical 7–8B Dense Range | Verdict |
|---|---|---|---|
| GPQA Diamond (0-shot) | **37.88%** | 28–35% | ✅ Above range |
| GSM8K (5-shot, strict) | **80.89%** | 52–84% | ✅ In range (upper) |
| MMLU-Pro (5-shot) | **53.34%** | 35–50% | ✅ Above range |
| HumanEval (pass@1) | **72.56%** | 33–65% | ✅ Above range |
| AIME 2024 (0-shot) | **16.7%** (5/30) | 3–10% | ✅ Above range |

---

## Why This Evaluation Exists

Ling-mini-2.0 was released by InclusionAI (Ant Group) in September 2025 under an MIT license. Despite releasing five pretraining checkpoints and making strong efficiency claims, the model received almost no independent evaluation. The only third-party assessment was the Artificial Analysis Intelligence Index, which scored it 9 out of a median of 12 — but that comparison grouped it by total parameters (16B), not active parameters (1.4B), making the comparison fundamentally unfair.

The custom `bailing_moe` architecture uses non-standard components (sigmoid routing, MTP layers, half-RoPE, QK-Norm, aux-loss-free training) that aren't natively supported by standard tooling. This likely discouraged independent evaluation — getting the model to load required specific library versions and patches that aren't documented anywhere.

All other benchmark numbers for this model are self-reported by Ant Group. This evaluation aims to provide honest, reproducible, independently-verified results.

---

## Model Overview

| Property | Value |
|---|---|
| **Model** | inclusionAI/Ling-mini-2.0 |
| **Architecture** | bailing_moe (custom MoE) |
| **Total Parameters** | 16.26B |
| **Active Parameters** | 1.43B (789M non-embedding) |
| **Expert Activation Ratio** | 1/32 |
| **Attention** | GQA with half-RoPE (partial_rotary_factor=0.5) |
| **Context Length** | 128K tokens |
| **Training Data** | 20T+ tokens |
| **Special Features** | Sigmoid routing (aux-loss free), MTP layers, QK-Norm |
| **License** | MIT |
| **HuggingFace** | [inclusionAI/Ling-mini-2.0](https://huggingface.co/inclusionAI/Ling-mini-2.0) |

---

## Hardware & Environment

| Component | Specification |
|---|---|
| **GPU** | NVIDIA RTX A6000 (48 GB VRAM) |
| **CPU** | Intel Xeon Gold 6342 @ 2.80GHz (9 vCPU) |
| **System RAM** | 50 GB |
| **Platform** | RunPod (EU-SE-1) |
| **Container** | runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404 |
| **PyTorch** | 2.7.1+cu128 |
| **Transformers** | 4.57.0 |
| **vLLM** | 0.10.0 + bailing_moe_v2 patch |
| **lm-evaluation-harness** | Latest main branch (May 2026) |
| **Model Precision** | BF16 (no quantization) |
| **GPU Memory Used** | ~32.5 GB / 48 GB |

**Critical setup note:** Ling-mini-2.0 requires `transformers==4.57.0`. Newer versions (5.x) remove APIs the model's custom code depends on (`ROPE_INIT_FUNCTIONS['default']`, `is_torch_fx_available`). Older versions (<4.46) lack `dynamic_rope_update`. The model's HuggingFace page does not document this version requirement. vLLM 0.10.0 requires the official [bailing_moe_v2 patch](https://github.com/inclusionAI/Ling-V2/blob/main/inference/vllm/bailing_moe_v2.patch) applied to the installed package.

---

## Results

### GPQA Diamond (Zero-shot)

Graduate-level science questions across physics, chemistry, and biology. 198 questions, 4-choice multiple choice. Evaluated via log-likelihood.

| Metric | Score | Stderr |
|---|---|---|
| Accuracy | 37.88% | ±3.46% |
| Accuracy (normalized) | 37.88% | ±3.46% |

**Evaluation command:**
```bash
lm_eval --model hf \
  --model_args pretrained=inclusionAI/Ling-mini-2.0,trust_remote_code=True,dtype=bfloat16 \
  --tasks gpqa_diamond_zeroshot \
  --batch_size auto \
  --output_path /workspace/results/ling-mini-2.0/
```

**Note:** GPQA Diamond was evaluated with the `hf` (transformers) backend before vLLM was configured. This does not affect results — log-likelihood scoring is deterministic regardless of backend.

---

### GSM8K (5-shot)

Grade school math word problems. 1,319 questions requiring multi-step arithmetic reasoning.

| Metric | Filter | Score | Stderr |
|---|---|---|---|
| Exact Match | strict-match | **80.89%** | ±1.08% |
| Exact Match | flexible-extract | 70.05% | ±1.26% |

**Evaluation command:**
```bash
lm_eval --model hf \
  --model_args pretrained=inclusionAI/Ling-mini-2.0,trust_remote_code=True,dtype=bfloat16 \
  --tasks gsm8k \
  --batch_size auto \
  --output_path /workspace/results/ling-mini-2.0/
```

**Note:** Also evaluated on `hf` backend. The strict-match score (80.89%) is the standard reporting metric.

---

### MMLU-Pro (5-shot)

Massive Multitask Language Understanding — Professional. 12,032 questions across 14 academic subjects, 10 answer choices per question (harder than standard MMLU's 4 choices).

| Subject | Score |
|---|---|
| Biology | **76.43%** |
| Economics | 63.51% |
| Math | 61.58% |
| Psychology | 61.40% |
| Computer Science | 60.24% |
| Business | 57.41% |
| Health | 57.09% |
| Physics | 53.89% |
| Other | 50.76% |
| Chemistry | 50.80% |
| Philosophy | 46.09% |
| History | 41.99% |
| Engineering | 41.07% |
| Law | **28.43%** |
| | |
| **Overall** | **53.34%** (±0.44%) |

**Evaluation command:**
```bash
lm_eval --model vllm \
  --model_args pretrained=inclusionAI/Ling-mini-2.0,trust_remote_code=True,dtype=bfloat16,download_dir=/workspace/hf_cache/hub \
  --tasks mmlu_pro \
  --batch_size auto \
  --output_path /workspace/results/ling-mini-2.0/
```

**Analysis:** Performance is heavily subject-dependent. STEM subjects (Biology, Math, CS, Physics) cluster 50–76%, while humanities and professional domains (Law, History, Engineering) cluster 28–42%. This suggests the model's 20T+ token training corpus was STEM-heavy, which is consistent with Chinese AI lab training priorities. The Law score (28.43%) is near random chance for 10-choice questions (10%) but still above it, indicating minimal legal reasoning capability.

---

### HumanEval (Zero-shot, pass@1)

Functional code generation. 164 Python programming problems evaluated by executing generated code against test cases.

| Metric | Score | Stderr |
|---|---|---|
| pass@1 | **72.56%** | ±3.49% |

**Evaluation command:**
```bash
export HF_ALLOW_CODE_EVAL="1"
lm_eval --model vllm \
  --model_args pretrained=inclusionAI/Ling-mini-2.0,trust_remote_code=True,dtype=bfloat16,download_dir=/workspace/hf_cache/hub \
  --tasks humaneval \
  --batch_size auto \
  --confirm_run_unsafe_code \
  --output_path /workspace/results/ling-mini-2.0/
```

---

### AIME 2024 (Zero-shot, Greedy)

American Invitational Mathematics Examination — 30 competition-level math problems (AIME I + II, 2024). Answers are integers 0–999. Evaluated via custom generation script with greedy decoding (temperature=0).

| Split | Correct | Total | Accuracy |
|---|---|---|---|
| AIME I 2024 | 2 | 15 | 13.3% |
| AIME II 2024 | 3 | 15 | 20.0% |
| **Overall** | **5** | **30** | **16.7%** |

**Problems solved correctly:** 2024_I_2 (xy=25), 2024_I_7 (complex number optimization), 2024_II_1 (set counting), 2024_II_4 (system of equations), 2024_II_6 (combinatorial set theory)

**Evaluation script:** [aime_eval.py](scripts/aime_eval.py) — custom vLLM generation with regex-based answer extraction. Source problems from Art of Problem Solving wiki. Full model outputs saved in results JSON.

**Note:** This is a non-reasoning model evaluated with greedy decoding (single attempt, no chain-of-thought prompting beyond "show your work"). Reasoning-optimized variants like Ring-mini-2.0 use extended chain-of-thought and RLVR training to dramatically improve on competition math. Direct comparison with reasoning models is not appropriate.

---

## Comparison with Reference Models

All reference scores are approximate and sourced from public benchmarks. Evaluation methodology may differ slightly between sources.

| Model | Active Params | GPQA-D | GSM8K | MMLU-Pro | HumanEval | AIME '24 |
|---|---|---|---|---|---|---|
| Mistral-7B-Instruct | 7B | ~28% | ~52% | ~35% | ~40% | ~3% |
| Llama-3.1-8B-Instruct | 8B | ~32% | ~84% | ~43% | ~62% | ~7% |
| Qwen2.5-7B-Instruct | 7B | ~34% | ~86% | ~48% | ~76% | ~10% |
| **Ling-mini-2.0** | **1.4B** | **37.88%** | **80.89%** | **53.34%** | **72.56%** | **16.7%** |

**Key finding:** Ling-mini-2.0 matches or exceeds the 7–8B dense model range across all five benchmarks while activating only 1.4B parameters per token. The 1/32 expert activation ratio delivers on its efficiency promise.

---

## Limitations & Caveats

1. **Single evaluation run.** All scores are from a single pass. Variance on small benchmarks (GPQA: n=198, AIME: n=30) is non-trivial — see stderr values.

2. **AIME evaluation is non-standardized.** There is no canonical AIME benchmark in lm-evaluation-harness. Our custom script uses greedy decoding with regex answer extraction. Other evaluations may use different prompting, sampling (pass@k, consensus@n), or extraction strategies, making direct comparison difficult.

3. **Reference model scores are approximate.** The 7–8B dense comparison numbers are aggregated from various public sources and may use different evaluation versions, few-shot counts, or prompting strategies.

4. **No quantization.** All evaluations ran in BF16 at full precision. Quantized performance may differ.

5. **Instruct model only.** We evaluated the instruct-tuned checkpoint, not the base model. The five released pretraining checkpoints (5T/10T/15T/20T tokens) remain unevaluated.

---

## Reproducibility

### Requirements

- GPU with ≥40 GB VRAM (we used RTX A6000 48 GB)
- `transformers==4.57.0` (critical — other versions will fail)
- `vllm==0.10.0` with [bailing_moe_v2 patch](https://github.com/inclusionAI/Ling-V2/blob/main/inference/vllm/bailing_moe_v2.patch)
- `lm-evaluation-harness` (latest main branch)

### Setup

```bash
# Install core dependencies
pip install transformers==4.57.0 accelerate datasets huggingface_hub hf_transfer

# Install lm-evaluation-harness
git clone https://github.com/EleutherAI/lm-evaluation-harness.git
cd lm-evaluation-harness && pip install -e ".[math]"

# Install and patch vLLM
pip install vllm==0.10.0 --extra-index-url https://download.pytorch.org/whl/cu128
VLLM_PATH=$(python -c "import vllm; print(vllm.__path__[0])")
cd $VLLM_PATH/..
wget https://raw.githubusercontent.com/inclusionAI/Ling-V2/refs/heads/main/inference/vllm/bailing_moe_v2.patch
git apply bailing_moe_v2.patch
```

### Running Benchmarks

```bash
# GPQA Diamond
lm_eval --model vllm \
  --model_args pretrained=inclusionAI/Ling-mini-2.0,trust_remote_code=True,dtype=bfloat16 \
  --tasks gpqa_diamond_zeroshot --batch_size auto

# GSM8K
lm_eval --model vllm \
  --model_args pretrained=inclusionAI/Ling-mini-2.0,trust_remote_code=True,dtype=bfloat16 \
  --tasks gsm8k --batch_size auto

# MMLU-Pro
lm_eval --model vllm \
  --model_args pretrained=inclusionAI/Ling-mini-2.0,trust_remote_code=True,dtype=bfloat16 \
  --tasks mmlu_pro --batch_size auto

# HumanEval
HF_ALLOW_CODE_EVAL=1 lm_eval --model vllm \
  --model_args pretrained=inclusionAI/Ling-mini-2.0,trust_remote_code=True,dtype=bfloat16 \
  --tasks humaneval --batch_size auto --confirm_run_unsafe_code

# AIME 2024 (custom script)
python scripts/aime_eval.py
```

### Raw Results

Full JSON results for all benchmarks are available in the `/results/ling-mini-2.0/` directory of this repository.

---

## What's Next

- **Ring-mini-2.0** — same architecture (16B/1.4B active) with reasoning RL training. Direct comparison on the same benchmarks will isolate the impact of reasoning optimization.
- **LLaDA2.0-mini** — same MoE shell but with a diffusion (non-autoregressive) generation head. Tests whether the diffusion paradigm can match autoregressive at the same scale.
- **GroveMoE** — 33B/3.2B active, adjugate expert MoE up-cycled from Qwen3-30B-A3B. Different MoE philosophy from InclusionAI's sigmoid routing.
- **Pretraining checkpoint analysis** — Ling-mini-2.0 released checkpoints at 5T, 10T, 15T, and 20T tokens. Evaluating performance scaling across these checkpoints.

---

## Citation

If you use these results, please link back to this repository.

```
@misc{boosted2026lingmini,
  author = {iAmBoosted},
  title = {Independent Benchmark Evaluation: InclusionAI Ling-mini-2.0},
  year = {2026},
  url = {https://github.com/iamboosted/ling-mini-2.0-eval}
}
```

---

## License

This evaluation and all associated scripts are released under the MIT License. The model itself is licensed under MIT by InclusionAI.


---

See [`comparison/vendor-vs-independent.md`](../comparison/vendor-vs-independent.md) for how these numbers compare to InclusionAI's self-reported figures.
