# Experiment Workflow

This document summarizes the current workflow of the three-mode LoCoMo memory experiment. It is intentionally kept concise; the README contains the main result table and high-level interpretation.

## 1. Project Goal

This project compares three information-access modes for long-term conversational question answering:

1. **Raw Context + DeepSeek**
2. **Online-Only LightMem Memory + DeepSeek**
3. **Offline-Updated LightMem Memory + DeepSeek**

The core diagnostic question is:

> Under the same LoCoMo subset, answering model, and judge model, how much additional benefit does offline update provide over online memory insertion alone?

## 2. Current Experiment Scope

Current LoCoMo subset:

```text
conv26, conv30, conv41, conv42, conv43
```

Current models:

| Role | Model |
|---|---|
| Answer generation | DeepSeek V4 Flash |
| Automatic judge | DeepSeek V4 Pro |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Compression model | microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank |

## 3. Repository Layout

The current repository keeps the LightMem codebase under:

```text
LightMem-main/
```

The main experiment directory is:

```text
LightMem-main/experiments/locomo/
```

The final comparison outputs are stored under:

```text
LightMem-main/experiments/locomo/results/comparison/
```

## 4. Three Experimental Modes

### 4.1 Raw Context

Raw context directly feeds the full formatted conversation history to DeepSeek V4 Flash.

Pipeline:

```text
LoCoMo conversation
-> format raw conversation history
-> DeepSeek V4 Flash answers
-> DeepSeek V4 Pro judges
-> save sample_*.json
```

This mode does **not** use Qdrant.

### 4.2 Online-Only Memory

Online-only memory uses the LightMem memory state before offline update:

```text
qdrant_pre_update/
```

Pipeline:

```text
LoCoMo conversation
-> LightMem online insertion
-> qdrant_pre_update/
-> retrieve memories
-> DeepSeek V4 Flash answers
-> DeepSeek V4 Pro judges
-> save sample_*.json
```

### 4.3 Offline-Updated Memory

Offline-updated memory uses the LightMem memory state after offline update:

```text
qdrant_post_update/
```

Pipeline:

```text
LoCoMo conversation
-> LightMem online insertion
-> LightMem offline update
-> qdrant_post_update/
-> retrieve memories
-> DeepSeek V4 Flash answers
-> DeepSeek V4 Pro judges
-> save sample_*.json
```

## 5. Memory-Based Evaluation Command Pattern

The memory-based modes use the official `search_locomo.py` script.

Online-only mode:

```bash
python search_locomo.py \
  --dataset ../../dataset/locomo/locomo5.json \
  --qdrant-dir ./qdrant_pre_update \
  --output-dir ./results/online_only_memory/evaluation \
  --total-limit 60 \
  --retrieval-mode combined \
  --embedder huggingface \
  --embedding-model-path ../../models/all-MiniLM-L6-v2 \
  --llm-api-key "$DEEPSEEK_API_KEY" \
  --llm-base-url "$DEEPSEEK_BASE_URL" \
  --llm-model deepseek-v4-flash \
  --judge-api-key "$DEEPSEEK_API_KEY" \
  --judge-base-url "$DEEPSEEK_BASE_URL" \
  --judge-model deepseek-v4-pro
```

Offline-updated mode uses the same command except:

```text
--qdrant-dir ./qdrant_post_update
--output-dir ./results/offline_updated_memory/evaluation
```

## 6. Result Aggregation

The final statistics table is computed directly from `sample_*.json` files.

Input directories:

```text
results/raw_context/evaluation/
results/online_only_memory/evaluation/
results/offline_updated_memory/evaluation/
```

Output directory:

```text
results/comparison/
```

Expected output files:

```text
three_mode_stats_table.md
three_mode_stats_table.csv
three_mode_stats_table.json
```

The current final table is placed in:

```text
LightMem-main/experiments/locomo/results/comparison/
```

## 7. Current Result Summary

The current 5-conversation run shows:

| Mode | Questions | Scored | Accuracy | Avg Judge Score | Total Tokens |
|---|---:|---:|---:|---:|---:|
| Raw Context | 762 | 697 | 63.41% | 0.6341 | 16,574,908 |
| Online-Only Memory | 762 | 760 | 67.11% | 0.6711 | 1,900,951 |
| Offline-Updated Memory | 762 | 761 | 67.41% | 0.6741 | 3,806,575 |

The main observation is that online-only memory and offline-updated memory are almost identical in judged accuracy on the current subset.

This suggests that the marginal effect of offline update is small in this setting, although this should not be generalized without further analysis.

