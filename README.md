# LightMem Raw Context vs Online-Only vs Offline-Updated Memory on LoCoMo

This repository contains a small-scale diagnostic experiment on LightMem-style long-term conversational memory.

The project compares three information-access modes on LoCoMo using the same answering model:

1. **Raw Context + DeepSeek**
2. **Online-Only LightMem Memory + DeepSeek**
3. **Offline-Updated LightMem Memory + DeepSeek**

The goal is not to fully reproduce the original LightMem paper. Instead, this project focuses on a controlled diagnostic comparison of three memory-access modes under the same benchmark subset, answering model, and judge model.

## Main Result

The current experiment uses 5 LoCoMo conversations:

```text
conv26, conv30, conv41, conv42, conv43
```

| Mode | Sample Files | Questions | Scored | Accuracy | Avg Judge Score | Input Tokens | Output Tokens | Total Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw Context | 5 | 762 | 697 | 63.41% | 0.6341 | 16,454,306 | 120,602 | 16,574,908 |
| Online-Only Memory | 5 | 762 | 760 | 67.11% | 0.6711 | 1,693,290 | 207,661 | 1,900,951 |
| Offline-Updated Memory | 5 | 762 | 761 | 67.41% | 0.6741 | 1,693,290 + 1,701,114 = 3,394,404 | 207,661 + 204,510 = 412,171 | 1,900,951 + 1,905,624 = 3,806,575 |

The table is computed directly from `sample_*.json` files under:

```text
LightMem-main/experiments/locomo/results/comparison/
```

Accuracy counts judge scores of `1.0` as correct. Partially correct scores contribute to the average judge score but not to binary accuracy.

For the offline-updated setting, token usage is displayed as:

```text
online-only evaluation tokens + offline-updated evaluation tokens = combined total
```

The combined offline token count does not include memory-construction tokens unless they are already present inside the `sample_*.json` files.

## Key Observation

On the current 5-conversation subset, **online-only memory and offline-updated memory achieve almost identical judged accuracy**:

```text
Online-Only Memory:       67.11%
Offline-Updated Memory:   67.41%
Difference:               +0.30 percentage points
```

This suggests that, under the current subset and evaluation setting, the marginal benefit of offline update is very small.

This should be treated as a preliminary diagnostic observation, not as a general claim that offline update is unnecessary. Possible explanations include:

1. Online insertion already preserves most information needed by these questions.
2. Offline update may make only conservative changes under the default update policy.
3. Online-only and offline-updated retrieval may return highly similar memories.
4. The current 5-conversation subset may not contain enough cases where offline update is expected to help.

## Motivation

LightMem-style systems aim to compress and organize long interaction histories into retrievable memory. However, the final memory performance can come from multiple stages.

This project asks a narrower diagnostic question:

> Under the same LoCoMo subset, answering model, and judge model, how much additional benefit does offline update provide over online memory insertion alone?

The experiment therefore compares:

```text
Raw Context
vs.
Online-Only Memory
vs.
Offline-Updated Memory
```

## Experimental Setup

### Benchmark

The experiment uses **LoCoMo**, a long-term conversational memory benchmark. The current run evaluates a 5-conversation subset:

```text
conv26, conv30, conv41, conv42, conv43
```

### Models

| Role | Model |
|---|---|
| Answer generation | DeepSeek V4 Flash |
| Automatic judge | DeepSeek V4 Pro |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Compression model | microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank |

DeepSeek V4 Flash is used as the answering model for all three modes. DeepSeek V4 Pro is used only as the automatic judge.

### Compared Modes

| Mode | Description |
|---|---|
| Raw Context | The full raw conversation is directly provided to the answering model. |
| Online-Only Memory | LightMem memory after online insertion, before offline update. |
| Offline-Updated Memory | LightMem memory after online insertion and offline update. |

For the memory-based modes, this project uses the official LightMem LoCoMo pipeline:

```text
qdrant_pre_update/   -> Online-Only Memory
qdrant_post_update/  -> Offline-Updated Memory
```

The raw-context baseline does not use Qdrant. It directly provides the formatted conversation history to the answering model.



## Repository Structure

```text
.
├── README.md
├── EXPERIMENT_WORKFLOW.md
└── LightMem-main/
    ├── dataset/
    ├── experiments/locomo/
    │   └── results/comparison/
    └── src/lightmem/
```

Most experiment scripts and results are under:

```text
LightMem-main/experiments/locomo/
```

The final comparison table is stored under:

```text
LightMem-main/experiments/locomo/results/comparison/
```

## Uploading Notes

Due to GitHub's file size limits, large model files are not included in this repository. The required local models should be downloaded separately before reproducing the experiment.

All API keys and other private credentials have been removed from the public repository. Users should configure their own API keys locally through environment variables, local scripts, or private configuration files that are not committed to Git.

## Limitations

This is a small-scale diagnostic experiment.

Current limitations:

1. The experiment uses only 5 LoCoMo conversations.
2. The judge is an LLM judge, so the scores may contain evaluation noise.
3. Raw context uses far more input tokens than memory-based modes.
4. The current result does not prove that offline update is generally unnecessary.
5. Further analysis is needed to compare retrieved memories before and after offline update.

