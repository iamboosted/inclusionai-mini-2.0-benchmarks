# InclusionAI self-reported vs. independent results

**Author:** iAmBoosted ([HuggingFace](https://huggingface.co/iAmBoosted) · [GitHub](https://github.com/iamboosted))

This document compares InclusionAI's own published benchmark numbers against the
independent results in this repository.

> **Read this first.** Every "InclusionAI" number on this page is the vendor's
> **self-reported** figure, taken directly from their HuggingFace model cards. None
> of the vendor numbers were produced here. The "Independent" numbers are the only
> ones this repository actually generated.

---

## Benchmark coverage

The two parties barely tested the same things. InclusionAI's published suite leans
almost entirely into competition math, code contests, and agentic reasoning — the
tasks that flatter a reasoning model — while this independent run covers broad
general-capability benchmarks. Only **two** benchmarks overlap at all.

![Benchmark coverage: vendor self-reported vs independent](../assets/benchmark-coverage.svg)

| Benchmark | InclusionAI — Ling | InclusionAI — Ring | Independent — Ling | Independent — Ring |
|---|:---:|:---:|:---:|:---:|
| MMLU-Pro | ● | — | ● | ● |
| GPQA Diamond | — | ● | ● | ● |
| GSM8K | — | — | ● | ● |
| HumanEval | — | — | ● | ● |
| AIME 2024 | — | — | ● | ● |
| AIME 2025 | ● | ● | — | — |
| LiveCodeBench | ● | ● | — | — |
| CodeForces | ● | ● | — | — |
| HMMT 2025 | ● | — | — | — |
| Humanity's Last Exam | ● | — | — | — |
| ARC-AGI-v1 | — | ● | — | — |

`●` = tested by that party · `—` = not tested.

---

## Head-to-head (the only two comparable cells)

| Model | Benchmark | InclusionAI (self-reported) | Independent (this work) | Δ | Like-for-like? |
|---|---|:---:|:---:|:---:|---|
| Ling-mini-2.0 | MMLU-Pro | 65.1 | 53.34 | −11.76 | Roughly. Both 5-shot, non-reasoning. The gap most likely reflects prompt-template, CoT-formatting, and answer-extraction differences (vendor's in-house harness vs. `lm-evaluation-harness` on a custom architecture) rather than any single source being "wrong." |
| Ring-mini-2.0 | GPQA-Diamond | 68.24 (pass@1) | 37.88 (loglikelihood) | −30.36 | **No.** The vendor evaluated by *generation / pass@1*, letting the model reason through its `<think>` chain. This run used *loglikelihood* scoring, which gives a reasoning model no benefit from reasoning. The gap is largely an evaluation-mode artifact, not a capability difference. The benchmark name matches exactly ("GPQA-diamond" on both sides) — only the eval mode differs. |

### The takeaway

A single benchmark number is close to meaningless without its evaluation
methodology. The same model on the same benchmark (Ring on GPQA-Diamond) swings
**~30 points** depending purely on whether you let it reason. This is the core
reason independent, methodology-transparent evaluation matters: the eval mode is
often a larger lever than the model itself.

---

## InclusionAI's full self-reported panel (reference only — not verified here)

These are the vendor's complete published numbers, included for context. They are
**not** independently reproduced in this repository, and most use benchmarks or
versions not run here (e.g. AIME 2025 vs. the AIME 2024 set used here).

**Ling-mini-2.0** (from the [model card](https://huggingface.co/inclusionAI/Ling-mini-2.0)):
LiveCodeBench (2408–2505) 34.8 · CodeForces 59.5 · AIME 2025 47.0 · HMMT 2025 35.8 · MMLU-Pro 65.1 · HLE 6.0

**Ring-mini-2.0** (from the [model card](https://huggingface.co/inclusionAI/Ring-mini-2.0)):
Average 61.96 · AIME 2025 (pass@1) 74.06 · LiveCodeBench (2408–2505, pass@1) 62.56 · CodeForces (elo) 84.80 · GPQA-Diamond (pass@1) 68.24 · ARC-AGI-v1 (pass@1) 20.12
