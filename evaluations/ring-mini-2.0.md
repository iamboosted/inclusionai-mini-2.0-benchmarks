# Independent Benchmark Evaluation: InclusionAI Ring-mini-2.0

**Author:** iAmBoosted ([HuggingFace](https://huggingface.co/iAmBoosted) · [GitHub](https://github.com/iamboosted))
**Date:** May 28, 2026
**Status:** First independent evaluation — companion to the [Ling-mini-2.0 evaluation](ling-mini-2.0-eval.md).

---

> **Correction (June 2026).** Re-examination of the raw outputs shows the apparent
> Ring-vs-Ling regressions below are evaluation artifacts and noise, not capability
> differences. The AIME 10.0% is invalid: at 8192 tokens, 14/30 responses never closed
> `</think>`, the median response was ~19k characters, all correct answers came from runs
> that finished, and early "ANSWER:" blurts corrupt extraction on truncated runs (n=30).
> HumanEval 65.24% ±3.73% is within ~1.4 stderr of Ling's 72.56% — not significant. GPQA is
> loglikelihood, where reasoning gives no benefit by construction. GSM8K and MMLU-Pro overall
> are within noise. The one finding with signal is the MMLU-Pro per-subject pattern (STEM up,
> knowledge down). The earlier conclusions that reasoning RL "degrades code generation and
> competition math" and that 1.4B is "below a reasoning threshold" are retracted.

## TL;DR

Ring-mini-2.0 is the reasoning-optimized variant of Ling-mini-2.0, sharing the same 16B/1.4B-active MoE architecture but trained with Long-CoT SFT, RLVR (Reinforcement Learning with Verifiable Rewards), and RLHF. We benchmarked it on the same five tasks as Ling-mini-2.0 to isolate the impact of reasoning optimization. The results show one real signal — a STEM-vs-knowledge tradeoff inside MMLU-Pro — while the apparent code and competition-math regressions turn out to be evaluation artifacts and noise (see correction above).

| Benchmark | Ring-mini-2.0 | Ling-mini-2.0 | Delta | Notes |
|---|---|---|---|---|
| GPQA Diamond (0-shot) | **37.88%** | 37.88% | 0.00% | Loglikelihood — no generation, no reasoning advantage |
| GSM8K (5-shot, strict) | 79.76% | **80.89%** | -1.13% | Within margin of error |
| MMLU-Pro (5-shot) | **54.52%** | 53.34% | +1.18% | STEM subjects up, humanities down (see breakdown) |
| HumanEval (pass@1) | 65.24% | **72.56%** | -7.32% | Within ~1.4 stderr — not significant (n=164) |
| AIME 2024 (0-shot) | 10.0% (3/30) | **16.7%** (5/30) | -6.7% | Invalid: 14/30 truncated at 8192 tok; see below |

**Key finding:** At 1.4B active parameters, reasoning RL training produces a measurable STEM-vs-knowledge shift inside MMLU-Pro (Math/Chemistry/Physics up ~8–10%, knowledge subjects down ~4–6%). The apparent losses on code (HumanEval) and competition math (AIME) are *not* supported: the HumanEval gap is within noise, and the AIME run is invalidated by reasoning-chain truncation (see the AIME section). No net capability regression can be claimed from this data.

---

## Model Overview

| Property | Ring-mini-2.0 | Ling-mini-2.0 (reference) |
|---|---|---|
| **Architecture** | bailing_moe (identical) | bailing_moe |
| **Total / Active Params** | 16B / 1.4B (identical) | 16B / 1.4B |
| **Expert Activation Ratio** | 1/32 (identical) | 1/32 |
| **Post-training** | Long-CoT SFT + RLVR + RLHF | Standard instruct SFT |
| **Reasoning Mode** | Chain-of-thought with `<think>` tags | Direct response |
| **License** | MIT | MIT |
| **HuggingFace** | [inclusionAI/Ring-mini-2.0](https://huggingface.co/inclusionAI/Ring-mini-2.0) | [inclusionAI/Ling-mini-2.0](https://huggingface.co/inclusionAI/Ling-mini-2.0) |

---

## Hardware & Environment

Identical to the Ling-mini-2.0 evaluation for fair comparison.

| Component | Specification |
|---|---|
| **GPU** | NVIDIA RTX A6000 (48 GB VRAM) |
| **Platform** | RunPod (EU-SE-1) |
| **PyTorch** | 2.7.1+cu128 |
| **Transformers** | 4.57.0 |
| **vLLM** | 0.10.0 + bailing_moe_v2 patch |
| **Model Precision** | BF16 (no quantization) |
| **GPU Memory Used** | ~30.3 GiB / 48 GB |

**vLLM configuration note:** Ring-mini-2.0 required `gpu_memory_utilization=0.85`, `max_model_len=4096`, and `enforce_eager=True` for loglikelihood-based benchmarks (GPQA Diamond). Without these flags, vLLM's KV cache pre-allocation consumed too much VRAM, causing OOM during prompt logprobs computation. These flags reduce KV cache reservation but do not affect model weights, precision, or inference logic. Generation-based benchmarks (MMLU-Pro, HumanEval) were run with the same flags for consistency. Ling-mini-2.0's GPQA and GSM8K were originally evaluated on the `hf` (transformers) backend; the vLLM configuration difference is documented here for full transparency.

---

## Results

### GPQA Diamond (Zero-shot)

| Metric | Score | Stderr |
|---|---|---|
| Accuracy | 37.88% | ±3.46% |
| Accuracy (normalized) | 37.88% | ±3.46% |

Identical to Ling-mini-2.0. This benchmark uses loglikelihood scoring (selecting the most probable answer choice), not generation. Ring's chain-of-thought capability provides no advantage in this evaluation mode.

---

### GSM8K (5-shot)

| Metric | Filter | Score | Stderr |
|---|---|---|---|
| Exact Match | strict-match | 79.76% | ±1.11% |
| Exact Match | flexible-extract | 80.67% | ±1.09% |

Marginally below Ling's 80.89% strict match. The difference (1.13%) is within the margin of error. GSM8K problems are straightforward enough that chain-of-thought reasoning provides no measurable benefit at this scale.

---

### MMLU-Pro (5-shot)

| Subject | Ring | Ling | Delta |
|---|---|---|---|
| Math | **71.72%** | 61.58% | **+10.14%** |
| Chemistry | **60.78%** | 50.80% | **+9.98%** |
| Physics | **61.82%** | 53.89% | **+7.93%** |
| Economics | **63.74%** | 63.51% | +0.23% |
| Psychology | **62.03%** | 61.40% | +0.63% |
| Computer Science | 57.32% | **60.24%** | -2.92% |
| Business | **58.17%** | 57.41% | +0.76% |
| Philosophy | 45.09% | **46.09%** | -1.00% |
| Other | 45.89% | **50.76%** | -4.87% |
| History | 40.42% | **41.99%** | -1.57% |
| Engineering | 36.53% | **41.07%** | **-4.54%** |
| Health | 50.98% | **57.09%** | **-6.11%** |
| Biology | 70.85% | **76.43%** | **-5.58%** |
| Law | 26.43% | **28.43%** | -2.00% |
| | | | |
| **Overall** | **54.52%** | 53.34% | **+1.18%** |

**Analysis:** The reasoning RL training produced a clear pattern: subjects requiring quantitative/logical reasoning (Math, Chemistry, Physics) improved significantly (+8–10%), while knowledge-intensive subjects (Biology, Health, Engineering) degraded (-4–6%). This suggests RLVR training sharpened the model's reasoning circuits at the expense of factual recall capacity. At 1.4B active parameters, this appears to be a zero-sum tradeoff — the model cannot simultaneously improve reasoning and maintain knowledge breadth.

---

### HumanEval (Zero-shot, pass@1)

| Metric | Score | Stderr |
|---|---|---|
| pass@1 | 65.24% | ±3.73% |

Down 7.32% from Ling's 72.56% — but with stderr ±3.73% at n=164, this gap is roughly 1.4 standard errors (p≈0.15) and is not statistically significant. No code-generation regression can be claimed. Runs used raw completion with no chat template, and per-sample generations were not retained, so the failure distribution cannot be inspected post hoc.

---

### AIME 2024 — Methodology Deep Dive

This section requires extended discussion because the initial evaluation produced invalid results, and the corrected results carry important caveats.

#### The Problem: `<think>` Tag Truncation

Ring-mini-2.0 generates chain-of-thought reasoning wrapped in `<think>...</think>` tags before producing a final answer. Our initial AIME evaluation used `max_tokens=2048`, which proved catastrophically insufficient:

- **30/30 responses were truncated** at the 2048-token limit
- Only 11/30 managed to close their `</think>` tag before truncation
- 0/30 had enough remaining tokens for a proper final answer
- The answer extraction regex grabbed intermediate numbers from the reasoning chain or garbage tokens
- **Initial result: 1/30 = 3.3%** (invalid)

#### The Fix

We re-evaluated with `max_tokens=8192` and modified the answer extraction to strip content inside `<think>...</think>` tags before searching for the answer:

```python
def extract_answer(text):
    if "</think>" in text:
        text = text.split("</think>")[-1]  # Only look after thinking ends
    # ... standard regex extraction
```

#### Corrected Results

| Split | Correct | Total | Accuracy |
|---|---|---|---|
| AIME I 2024 | 2 | 15 | 13.3% |
| AIME II 2024 | 1 | 15 | 6.7% |
| **Overall** | **3** | **30** | **10.0%** |

Even at 8192 tokens, **14/30 responses still truncated** (did not close the `</think>` tag). Average response length was ~4000 tokens. Some problems generated 5000-6000+ tokens of reasoning without converging.

**Problems solved correctly:** 2024_I_2 (logarithmic equation, xy=25), 2024_I_3 (game theory, Bob's strategy, 809), 2024_II_6 (combinatorial set theory, 55)

**Notable:** Ring solved 2024_I_3 (answer: 809), a game-theoretic counting problem that Ling missed entirely. This demonstrates that the reasoning capability *exists* but is unreliable.

#### Comparison with Ling-mini-2.0

| Model | Max Tokens | AIME Score | Truncated |
|---|---|---|---|
| Ling-mini-2.0 | 2048 | **5/30 = 16.7%** | 0/30 |
| Ring-mini-2.0 | 2048 | 1/30 = 3.3% (invalid) | 30/30 |
| Ring-mini-2.0 | 8192 | 3/30 = 10.0% | 14/30 |

**Interpretation:** This score does not measure Ring's competition-math ability. At 8192 tokens, 14 of 30 responses never closed their `</think>` block, the median response was ~19,000 characters, and all 3 correct answers came from runs that actually finished reasoning. Half the responses also emit an early "ANSWER:" guess that the extractor can pick up when the chain is truncated. With n=30 and the model needing well beyond 8192 tokens to converge, this is an evaluation-budget failure, not a capability result. A valid measurement would need a far larger token budget (and ideally multiple samples); InclusionAI's own generation-mode AIME 2025 figure of 74.06 pass@1 is far higher.

---

## Overall Assessment

Ring-mini-2.0's RLVR training produced a **measurable STEM-vs-knowledge shift** within MMLU-Pro: Math, Chemistry, and Physics up ~8–10%, knowledge-heavy subjects (Biology, Health, Engineering) down ~4–6%, for a net overall change within noise. That tradeoff is the one finding this run supports.

The other apparent differences do not hold up: the HumanEval gap is within ~1.4 standard errors of Ling, and the AIME run is invalidated by reasoning-chain truncation (14/30 unclosed at 8192 tokens). This evaluation did not give the reasoning variant a fair test on code or competition math — a proper comparison needs generation-mode scoring with a much larger token budget. No claim that reasoning RL is net-negative at this scale is warranted from this data.

---

## Reproducibility

Identical setup to the Ling-mini-2.0 evaluation. All commands used `--model vllm` with:

```
pretrained=inclusionAI/Ring-mini-2.0,trust_remote_code=True,dtype=bfloat16,download_dir=/workspace/hf_cache/hub,gpu_memory_utilization=0.85,max_model_len=4096,enforce_eager=True
```

AIME evaluation used a custom script with `max_tokens=8192` and `<think>` tag-aware answer extraction. Full scripts and raw JSON results available in this repository.

---

## What's Next

- **LLaDA2.0-mini** — Same 16B/1.4B MoE architecture with a diffusion (non-autoregressive) generation head. Tests whether the generation paradigm matters when the underlying MoE structure is identical.
- **GroveMoE** — Different MoE philosophy (adjugate experts, up-cycled from Qwen3). Requires A100 80GB.
- **Ling vs Ring on vLLM (rerun)** — Ling's GPQA and GSM8K scores were obtained on the `hf` backend. A vLLM rerun with identical parameters would confirm cross-backend consistency.

---

## Citation

```
@misc{boosted2026ringmini,
  author = {iAmBoosted},
  title = {Independent Benchmark Evaluation: InclusionAI Ring-mini-2.0},
  year = {2026},
  url = {https://github.com/iamboosted/ring-mini-2.0-eval}
}
```


---

See [`comparison/vendor-vs-independent.md`](../comparison/vendor-vs-independent.md) for how these numbers compare to InclusionAI's self-reported figures.
