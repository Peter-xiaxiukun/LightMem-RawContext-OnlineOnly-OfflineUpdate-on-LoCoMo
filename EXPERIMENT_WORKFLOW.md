# Experiment Workflow

## 0. Project Summary

This repository contains a small-scale diagnostic experiment on LightMem-style long-term conversational memory.

The experiment compares three information-access modes on LoCoMo:

1. Raw Context + DeepSeek
2. Online-Only LightMem Memory + DeepSeek
3. Offline-Updated LightMem Memory + DeepSeek

The goal is not to fully reproduce every result in the original LightMem paper. Instead, the goal is to conduct a focused three-mode diagnostic comparison under the same benchmark and the same answering model.

The main answering model is DeepSeek V4 Flash. The automatic judge is DeepSeek V4 Pro.

A cloud GPU server may be used for lightweight LightMem-related components, such as LLMLingua-style compression, embedding generation, Qdrant memory construction, retrieval, and offline memory update. The cloud GPU server is not used as the main answering LLM.

## 1. Core Research Question

The central question is:

> Under the same LoCoMo benchmark and the same answering LLM, how do raw context, online-only memory, and offline-updated memory compare in long-term conversational question answering?

This question is decomposed into five sub-questions:

1. How well does DeepSeek answer LoCoMo questions when the full raw conversation history is directly provided?
2. How much performance is preserved when the raw history is replaced by LightMem online-only memory?
3. Does LightMem offline update improve performance over online-only memory?
4. Does offline update ever harm performance by changing, merging, deleting, or abstracting useful memory incorrectly?
5. What is the trade-off among accuracy, token cost, runtime, and memory preprocessing cost across the three modes?

## 2. Why LoCoMo

LoCoMo is selected because it is a long-term conversational memory benchmark.

Each LoCoMo sample contains a long multi-session conversation, speaker information, timestamps, dialogue turns, and QA annotations. This makes it naturally aligned with LightMem-style memory construction, where memories are gradually built from long interaction history.

Using LoCoMo also reduces unnecessary experimental variation because LightMem already provides official LoCoMo evaluation scripts. This makes the project closer to a diagnostic extension of the official LightMem pipeline rather than a fully independent benchmark transfer.

## 3. Why DeepSeek

DeepSeek is used for cost control.

The main experiment requires repeated LLM calls across three settings. Using an expensive model for every step would make the experiment harder to scale. Therefore:

- DeepSeek V4 Flash is used for answer generation.
- DeepSeek V4 Pro is used for automatic judging.

This separation keeps the answering model fixed across all three modes while using a stronger model for evaluation.

The key principle is:

> The three experimental modes must use the same answering model. The judge model can be stronger, but it must be used consistently for all modes.

## 4. Three Experimental Modes

### 4.1 Mode 1: Raw Context + DeepSeek

In this mode, the original LoCoMo conversation history is directly provided to DeepSeek together with the question.

No LightMem memory construction is used.

Pipeline:

```text
LoCoMo conversation
        ↓
format raw context
        ↓
DeepSeek V4 Flash answers question
        ↓
DeepSeek V4 Pro judges answer
        ↓
save result
```

Purpose:

- Provides a non-memory baseline.
- Tests whether DeepSeek can answer correctly when raw information is directly available.
- Measures the token cost of directly using raw conversation history.
- Allows comparison against memory-based compression/retrieval modes.

Important note:

Raw context should not automatically be treated as a perfect upper bound. Very long raw context may contain noise, outdated facts, irrelevant turns, and long-range distractions. A memory system can sometimes outperform raw context if it retrieves a cleaner subset of relevant information.

### 4.2 Mode 2: Online-Only LightMem Memory + DeepSeek

In this mode, the LoCoMo conversation is processed by LightMem's online insertion stage.

Offline update is disabled at answer time.

The official LightMem LoCoMo pipeline saves the memory state before offline update as:

```text
qdrant_pre_update/
```

This directory should be used as the memory source for the online-only setting.

Pipeline:

```text
LoCoMo conversation
        ↓
LightMem online insertion
        ↓
qdrant_pre_update/
        ↓
retrieve relevant memories
        ↓
DeepSeek V4 Flash answers question
        ↓
DeepSeek V4 Pro judges answer
        ↓
save result
```

Purpose:

- Tests whether online memory insertion alone preserves enough useful information.
- Measures the performance of LightMem before offline consolidation.
- Provides the missing online-only diagnostic setting.
- Allows analysis of information loss during memory writing.

This mode is not merely an implementation detail. It is one of the three primary experimental modes.

### 4.3 Mode 3: Offline-Updated LightMem Memory + DeepSeek

In this mode, the LoCoMo conversation is first processed through LightMem online insertion. Then LightMem's offline update stage is applied.

The official LightMem LoCoMo pipeline saves the memory state after offline update as:

```text
qdrant_post_update/
```

This directory should be used as the memory source for the offline-updated setting.

Pipeline:

```text
LoCoMo conversation
        ↓
LightMem online insertion
        ↓
LightMem offline update
        ↓
qdrant_post_update/
        ↓
retrieve relevant memories
        ↓
DeepSeek V4 Flash answers question
        ↓
DeepSeek V4 Pro judges answer
        ↓
save result
```

Purpose:

- Tests the final LightMem-style memory setting after offline update.
- Measures whether offline update improves or harms performance relative to online-only memory.
- Allows comparison with the raw context baseline.

## 5. Experimental Matrix

| Mode | Memory Construction | Offline Update | Answering Model | Judge Model | Main Purpose |
|---|---|---:|---|---|---|
| Raw Context | No | No | DeepSeek V4 Flash | DeepSeek V4 Pro | Non-memory baseline |
| Online-Only Memory | LightMem online insertion | No | DeepSeek V4 Flash | DeepSeek V4 Pro | Test online insertion alone |
| Offline-Updated Memory | LightMem online insertion | Yes | DeepSeek V4 Flash | DeepSeek V4 Pro | Test full updated memory pipeline |

All three modes must use the same question set.

All three modes must use the same answer generation model.

All three modes must use the same judge prompt and judge model.

## 6. Repository Structure

Recommended structure:

```text
LightMem-RawContext-OnlineOnly-OfflineUpdate-on-LoCoMo/
├── README.md
├── EXPERIMENT_WORKFLOW.md
├── reproduction_plan.md
├── environment.md
├── data_notes.md
├── analysis.md
├── failure_cases.md
├── requirements.txt
├── .env.example
│
├── external/
│   └── LightMem/
│
├── scripts/
│   ├── setup_lightmem_env.sh
│   ├── download_models.sh
│   ├── build_locomo_memory.sh
│   ├── eval_raw_context.sh
│   ├── eval_online_only.sh
│   ├── eval_offline_updated.sh
│   └── compare_three_modes.sh
│
├── src/
│   ├── inspect_locomo.py
│   ├── run_raw_context_locomo.py
│   ├── compare_three_modes.py
│   ├── normalize_results.py
│   ├── analyze_failure_cases.py
│   └── utils/
│       ├── deepseek_client.py
│       ├── locomo_loader.py
│       ├── prompt_templates.py
│       ├── judge.py
│       ├── metrics.py
│       └── io_utils.py
│
├── prompts/
│   ├── raw_context_answer.txt
│   ├── memory_based_answer.txt
│   ├── judge_answer.txt
│   └── failure_case_analysis.txt
│
├── data/
│   └── locomo/
│       └── locomo10.json
│
├── results/
│   ├── raw_context/
│   ├── online_only_memory/
│   ├── offline_updated_memory/
│   └── comparison/
│
├── logs/
│   ├── memory_build/
│   ├── raw_context/
│   ├── online_only_memory/
│   └── offline_updated_memory/
│
└── notes/
    ├── lightmem_repo_understanding.md
    ├── locomo_data_notes.md
    ├── experiment_log.md
    └── known_issues.md
```

## 7. Environment Setup

### 7.1 Local Machine

The local machine is used for:

- editing code
- pushing commits
- reading result files
- writing analysis
- running lightweight inspection scripts

It does not need a GPU.

### 7.2 Cloud GPU Server

The cloud GPU server is used for:

- installing LightMem
- running LLMLingua-related preprocessing
- generating embeddings
- building Qdrant memory stores
- running LightMem online insertion
- running LightMem offline update
- running memory-based evaluation if convenient

The GPU server is not used as the main answering LLM.

### 7.3 Recommended Python Environment

Use Python 3.11 because the official LightMem source installation example uses Python 3.11.

Recommended setup:

```bash
conda create -n lightmem python=3.11 -y
conda activate lightmem
```

Then install LightMem from source:

```bash
mkdir -p external
git clone https://github.com/zjunlp/LightMem.git external/LightMem

cd external/LightMem
pip install -e .
```

### 7.4 API Keys

Create `.env` from `.env.example`.

`.env.example`:

```text
DEEPSEEK_API_KEY=your_deepseek_api_key_here
DEEPSEEK_BASE_URL=https://api.deepseek.com

ANSWER_MODEL=deepseek-v4-flash
JUDGE_MODEL=deepseek-v4-pro

LOCOMO_PATH=data/locomo/locomo10.json
```

Do not commit `.env`.

### 7.5 Required Local Models

LightMem requires local model paths for lightweight components.

The two important model types are:

1. LLMLingua / LLMLingua-2 model
2. Embedding model

Suggested models:

```text
microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank
sentence-transformers/all-MiniLM-L6-v2
```

These model paths should be configured in the LightMem LoCoMo scripts.

Example model directory:

```text
models/
├── llmlingua-2-bert-base-multilingual-cased-meetingbank/
└── all-MiniLM-L6-v2/
```

The exact path depends on the server.

## 8. Stage 1: Inspect Official LightMem LoCoMo Pipeline

Before changing any code, inspect the official LightMem files:

```text
external/LightMem/experiments/locomo/add_locomo.py
external/LightMem/experiments/locomo/search_locomo.py
external/LightMem/experiments/locomo/llm_judge.py
external/LightMem/experiments/locomo/prompts.py
external/LightMem/experiments/locomo/retrievers.py
external/LightMem/experiments/locomo/readme.md
```

Record findings in:

```text
notes/lightmem_repo_understanding.md
```

The notes should answer:

1. Where is the dataset path configured?
2. Where are API keys configured?
3. Where are LLM model names configured?
4. Where are LLMLingua and embedding model paths configured?
5. Where are output directories configured?
6. How is `qdrant_pre_update/` created?
7. How is `qdrant_post_update/` created?
8. How does `search_locomo.py` load Qdrant memory?
9. How does `search_locomo.py` call the answer model?
10. How does `llm_judge.py` evaluate answers?
11. What result format does `search_locomo.py` save?
12. What fields are available in `summary.json`?

Codex task:

```text
Read the official LightMem LoCoMo experiment files and summarize how add_locomo.py and search_locomo.py work. Focus on dataset loading, memory construction, qdrant_pre_update, qdrant_post_update, retrieval, LLM answering, judging, and output format. Write the summary into notes/lightmem_repo_understanding.md.
```

## 9. Stage 2: Inspect LoCoMo Data

Create:

```text
src/inspect_locomo.py
```

This script should:

1. Load `data/locomo/locomo10.json`.
2. Print number of samples.
3. Print top-level keys of the first sample.
4. Print conversation keys.
5. Count sessions per sample.
6. Count dialogue turns per sample.
7. Print QA annotation fields.
8. Count QA questions by category if category labels exist.
9. Save a small inspection report to `results/comparison/locomo_inspection.json`.

Expected output:

```text
results/comparison/locomo_inspection.json
notes/locomo_data_notes.md
```

Minimum fields to identify:

```text
sample_id
conversation
speaker_a
speaker_b
session_<num>
session_<num>_date_time
qa annotations
question
answer
question category/type
evidence, if available
```

Codex task:

```text
Implement src/inspect_locomo.py. It should load data/locomo/locomo10.json, inspect the structure, count sessions and dialogue turns, identify QA fields, count question types/categories, print representative examples, and save a JSON inspection summary to results/comparison/locomo_inspection.json.
```

## 10. Stage 3: Build LightMem Memory Stores

Use the official LightMem script:

```text
external/LightMem/experiments/locomo/add_locomo.py
```

Before running it, configure:

1. Dataset path
2. DeepSeek API key
3. DeepSeek base URL
4. Answer/memory model
5. LLMLingua model path
6. Embedding model path
7. Output directories
8. Number of parallel workers
9. Whether to use StructMem mode or plain LightMem mode

For the first experiment, use plain LightMem mode unless there is a strong reason to enable StructMem.

Recommended first run:

```bash
cd external/LightMem/experiments/locomo

CUDA_VISIBLE_DEVICES=0 python add_locomo.py
```

Expected outputs:

```text
qdrant_pre_update/
qdrant_post_update/
logs/
```

Interpretation:

```text
qdrant_pre_update/  = online-only memory state
qdrant_post_update/ = offline-updated memory state
```

Important rule:

Do not overwrite these directories without backing them up.

After memory construction, copy or symlink outputs into this repository's result folders:

```text
results/online_only_memory/qdrant_pre_update/
results/offline_updated_memory/qdrant_post_update/
```

Recommended script:

```text
scripts/build_locomo_memory.sh
```

Suggested content:

```bash
#!/usr/bin/env bash

set -e

cd external/LightMem/experiments/locomo

CUDA_VISIBLE_DEVICES=0 python add_locomo.py

mkdir -p ../../../results/online_only_memory
mkdir -p ../../../results/offline_updated_memory

cp -r qdrant_pre_update ../../../results/online_only_memory/
cp -r qdrant_post_update ../../../results/offline_updated_memory/
```

Codex task:

```text
Create scripts/build_locomo_memory.sh. It should run external/LightMem/experiments/locomo/add_locomo.py, then copy qdrant_pre_update and qdrant_post_update into this repository's results/online_only_memory and results/offline_updated_memory directories. Add safety checks so it does not silently overwrite existing outputs.
```

## 11. Stage 4: Evaluate Mode 2 Online-Only Memory

Use official `search_locomo.py`.

Input memory directory:

```text
qdrant_pre_update/
```

Recommended command:

```bash
cd external/LightMem/experiments/locomo

CUDA_VISIBLE_DEVICES=0 python search_locomo.py \
  --dataset ../../../data/locomo/locomo10.json \
  --qdrant-dir ./qdrant_pre_update \
  --output-dir ../../../results/online_only_memory/evaluation \
  --total-limit 60 \
  --retrieval-mode combined \
  --embedder huggingface \
  --embedding-model-path /path/to/models/all-MiniLM-L6-v2 \
  --llm-api-key $DEEPSEEK_API_KEY \
  --llm-base-url $DEEPSEEK_BASE_URL \
  --llm-model deepseek-v4-flash \
  --judge-api-key $DEEPSEEK_API_KEY \
  --judge-base-url $DEEPSEEK_BASE_URL \
  --judge-model deepseek-v4-pro
```

Expected outputs:

```text
results/online_only_memory/evaluation/sample_*.json
results/online_only_memory/evaluation/summary.json
```

This mode measures:

```text
LightMem online insertion only, without offline update.
```

Codex task:

```text
Create scripts/eval_online_only.sh. It should call external/LightMem/experiments/locomo/search_locomo.py using qdrant_pre_update as the memory source. It should use deepseek-v4-flash as the answer model and deepseek-v4-pro as the judge model. It should save outputs to results/online_only_memory/evaluation.
```

## 12. Stage 5: Evaluate Mode 3 Offline-Updated Memory

Use official `search_locomo.py`.

Input memory directory:

```text
qdrant_post_update/
```

Recommended command:

```bash
cd external/LightMem/experiments/locomo

CUDA_VISIBLE_DEVICES=0 python search_locomo.py \
  --dataset ../../../data/locomo/locomo10.json \
  --qdrant-dir ./qdrant_post_update \
  --output-dir ../../../results/offline_updated_memory/evaluation \
  --total-limit 60 \
  --retrieval-mode combined \
  --embedder huggingface \
  --embedding-model-path /path/to/models/all-MiniLM-L6-v2 \
  --llm-api-key $DEEPSEEK_API_KEY \
  --llm-base-url $DEEPSEEK_BASE_URL \
  --llm-model deepseek-v4-flash \
  --judge-api-key $DEEPSEEK_API_KEY \
  --judge-base-url $DEEPSEEK_BASE_URL \
  --judge-model deepseek-v4-pro
```

Expected outputs:

```text
results/offline_updated_memory/evaluation/sample_*.json
results/offline_updated_memory/evaluation/summary.json
```

This mode measures:

```text
LightMem online insertion + offline update.
```

Codex task:

```text
Create scripts/eval_offline_updated.sh. It should call external/LightMem/experiments/locomo/search_locomo.py using qdrant_post_update as the memory source. It should use deepseek-v4-flash as the answer model and deepseek-v4-pro as the judge model. It should save outputs to results/offline_updated_memory/evaluation.
```

## 13. Stage 6: Implement Mode 1 Raw Context Baseline

The official LightMem LoCoMo scripts already cover memory-based evaluation, but this project also needs a raw context baseline.

Create:

```text
src/run_raw_context_locomo.py
```

This script should:

1. Load `data/locomo/locomo10.json`.
2. Iterate through selected samples.
3. Convert each full conversation into a raw context string.
4. For each QA item, send raw context + question to DeepSeek V4 Flash.
5. Judge the answer using DeepSeek V4 Pro.
6. Save per-question results in a format compatible with the memory-based outputs.
7. Save aggregate metrics to `summary.json`.

### 13.1 Raw Context Formatting

The raw context should preserve:

1. Session order
2. Session timestamp
3. Speaker names
4. Dialogue turn order
5. Text content
6. Image captions if available

Suggested format:

```text
[Session 1 | 2023-xx-xx xx:xx]
Speaker A: ...
Speaker B: ...
Speaker A: ...
Image caption: ...

[Session 2 | 2023-xx-xx xx:xx]
Speaker B: ...
Speaker A: ...
```

### 13.2 Raw Context Answer Prompt

Save this prompt to:

```text
prompts/raw_context_answer.txt
```

Suggested prompt:

```text
You are answering a question based on a long-term conversation history.

Use only the information in the conversation history. If the answer cannot be determined from the conversation, say "I don't know."

Conversation history:
{raw_context}

Question:
{question}

Answer concisely. Do not include unnecessary explanation.
```

### 13.3 Raw Context Result Format

Each result file should contain:

```json
{
  "sample_id": "...",
  "question_id": "...",
  "question": "...",
  "reference_answer": "...",
  "category": "...",
  "mode": "raw_context",
  "answer_model": "deepseek-v4-flash",
  "judge_model": "deepseek-v4-pro",
  "raw_context_token_count_estimate": 0,
  "model_answer": "...",
  "judge_result": {
    "score": 1,
    "verdict": "correct",
    "reason": "..."
  },
  "usage": {
    "answer_input_tokens": 0,
    "answer_output_tokens": 0,
    "judge_input_tokens": 0,
    "judge_output_tokens": 0
  },
  "runtime_seconds": 0.0
}
```

### 13.4 Raw Context Summary Format

`results/raw_context/evaluation/summary.json` should contain:

```json
{
  "mode": "raw_context",
  "answer_model": "deepseek-v4-flash",
  "judge_model": "deepseek-v4-pro",
  "num_questions": 0,
  "overall_accuracy": 0.0,
  "accuracy_by_category": {},
  "total_answer_input_tokens": 0,
  "total_answer_output_tokens": 0,
  "total_judge_input_tokens": 0,
  "total_judge_output_tokens": 0,
  "total_runtime_seconds": 0.0
}
```

Codex task:

```text
Implement src/run_raw_context_locomo.py. It should load LoCoMo, format each conversation as raw context, answer QA items with DeepSeek V4 Flash, judge answers with DeepSeek V4 Pro, and save per-question JSON files plus summary.json under results/raw_context/evaluation. Match the result schema of memory-based evaluation as closely as possible.
```

## 14. Stage 7: Judge Design

The judge must be blind to the experimental mode.

The judge prompt must not reveal whether the answer came from:

```text
raw context
online-only memory
offline-updated memory
```

Save judge prompt to:

```text
prompts/judge_answer.txt
```

Suggested judge prompt:

```text
You are evaluating whether a candidate answer correctly answers a question according to the reference answer.

Question:
{question}

Reference answer:
{reference_answer}

Candidate answer:
{candidate_answer}

Evaluate semantic correctness. The candidate answer does not need to match the reference answer word-for-word. It is correct if it contains the same key information and does not contradict the reference answer.

Return only valid JSON with the following fields:

{
  "verdict": "correct" or "incorrect" or "partially_correct",
  "score": 1.0 for correct, 0.5 for partially_correct, 0.0 for incorrect,
  "reason": "brief explanation"
}
```

Rules:

1. Use the same judge prompt for all modes.
2. Use temperature 0 for judge calls.
3. Force JSON output if the API supports it.
4. Save the raw judge response.
5. Parse the judge response into structured fields.
6. If parsing fails, retry once.
7. If parsing fails again, mark the sample as `judge_parse_failed`.

Important note:

Using an LLM judge introduces evaluation noise. The final report should state that the first version uses DeepSeek V4 Pro as an automatic judge for cost-controlled evaluation, and future versions may add human checking or a second judge model for robustness.

## 15. Stage 8: Normalize Results

Because raw context evaluation and LightMem `search_locomo.py` may save outputs in slightly different formats, create a normalization script:

```text
src/normalize_results.py
```

This script should convert all three modes into one unified JSONL or CSV format.

Recommended normalized schema:

```json
{
  "sample_id": "...",
  "question_id": "...",
  "category": "...",
  "question": "...",
  "reference_answer": "...",
  "mode": "raw_context | online_only_memory | offline_updated_memory",
  "model_answer": "...",
  "judge_score": 1.0,
  "judge_verdict": "correct",
  "judge_reason": "...",
  "answer_input_tokens": 0,
  "answer_output_tokens": 0,
  "judge_input_tokens": 0,
  "judge_output_tokens": 0,
  "runtime_seconds": 0.0,
  "retrieved_memory_count": null,
  "retrieved_memory_tokens": null
}
```

Output:

```text
results/comparison/all_results.jsonl
results/comparison/all_results.csv
```

Codex task:

```text
Implement src/normalize_results.py. It should read outputs from results/raw_context/evaluation, results/online_only_memory/evaluation, and results/offline_updated_memory/evaluation, then produce results/comparison/all_results.jsonl and all_results.csv with a unified schema.
```

## 16. Stage 9: Compare Three Modes

Create:

```text
src/compare_three_modes.py
```

This script should read:

```text
results/comparison/all_results.csv
```

It should output:

```text
results/comparison/summary_three_modes.json
results/comparison/summary_three_modes.md
results/comparison/category_breakdown.csv
results/comparison/pairwise_transitions.csv
```

### 16.1 Overall Metrics

For each mode:

```text
num_questions
accuracy
average judge score
total answer input tokens
total answer output tokens
total judge input tokens
total judge output tokens
average runtime
total runtime
```

### 16.2 Category Breakdown

For each question category:

```text
category
raw_context_accuracy
online_only_accuracy
offline_updated_accuracy
raw_context_avg_score
online_only_avg_score
offline_updated_avg_score
num_questions
```

If LoCoMo categories follow the official naming, useful categories may include:

```text
single-hop
multi-hop
temporal
open-domain
```

Use the actual category names from the dataset or official scripts.

### 16.3 Pairwise Comparison

Compute:

```text
Raw Context vs Online-Only Memory
Raw Context vs Offline-Updated Memory
Online-Only Memory vs Offline-Updated Memory
```

For each pair:

```text
A correct, B correct
A correct, B wrong
A wrong, B correct
A wrong, B wrong
```

### 16.4 Three-Way Transition Patterns

For each question, build a correctness pattern:

```text
Raw / Online / Offline
```

Examples:

```text
1 / 1 / 1
1 / 1 / 0
1 / 0 / 1
1 / 0 / 0
0 / 1 / 1
0 / 1 / 0
0 / 0 / 1
0 / 0 / 0
```

Interpretation:

```text
1 / 1 / 1:
All modes succeed.

1 / 0 / 0:
Memory construction likely lost information.

1 / 0 / 1:
Offline update may recover information lost by online-only memory.

1 / 1 / 0:
Offline update may damage useful memory.

0 / 1 / 1:
Memory retrieval may reduce raw-context noise.

0 / 0 / 1:
Offline update may create useful abstraction or resolve conflicts.

0 / 1 / 0:
Offline update may harm an otherwise sufficient online memory.

0 / 0 / 0:
All modes fail; likely difficult question, judge issue, or model limitation.
```

Codex task:

```text
Implement src/compare_three_modes.py. It should compute overall metrics, category-level metrics, pairwise transition counts, and three-way correctness patterns. It should output JSON, CSV, and a readable Markdown summary.
```

## 17. Stage 10: Failure Case Analysis

Create:

```text
src/analyze_failure_cases.py
```

This script should identify representative cases for each pattern:

```text
Raw correct, Online wrong, Offline wrong
Raw correct, Online wrong, Offline correct
Raw correct, Online correct, Offline wrong
Raw wrong, Online correct, Offline correct
Raw wrong, Online wrong, Offline correct
Raw wrong, Online correct, Offline wrong
All wrong
All correct
```

For each case, save:

```json
{
  "sample_id": "...",
  "question_id": "...",
  "category": "...",
  "question": "...",
  "reference_answer": "...",
  "raw_context_answer": "...",
  "online_only_answer": "...",
  "offline_updated_answer": "...",
  "raw_judge": {},
  "online_judge": {},
  "offline_judge": {},
  "retrieved_online_memories": [],
  "retrieved_offline_memories": [],
  "hypothesis": ""
}
```

Output:

```text
results/comparison/failure_cases.json
results/comparison/failure_cases.md
```

### 17.1 Manual Analysis Questions

For each failure case, answer:

1. Did online insertion fail to store the key fact?
2. Did retrieval fail to retrieve the key memory?
3. Did DeepSeek fail even though the evidence was present?
4. Did offline update remove or distort a useful memory?
5. Did offline update merge related facts correctly?
6. Did raw context contain too much noise?
7. Was the reference answer ambiguous?
8. Did the judge make a questionable decision?

Codex task:

```text
Implement src/analyze_failure_cases.py. It should group samples by three-way correctness pattern and select representative examples. For each example, include questions, reference answers, all three model answers, judge decisions, and retrieved memories when available. Save both JSON and Markdown outputs.
```

## 18. Stage 11: Experimental Scale

### 18.1 Smoke Test

Before running the full experiment, run a tiny smoke test:

```text
1 LoCoMo conversation
5 QA questions
3 modes
15 answer calls
15 judge calls
```

Purpose:

- Verify API keys.
- Verify data loading.
- Verify LightMem memory building.
- Verify Qdrant paths.
- Verify result output format.
- Verify judge JSON parsing.
- Estimate cost.

### 18.2 Pilot Run

Then run a pilot experiment:

```text
2-3 LoCoMo conversations
30-60 QA questions
3 modes
90-180 answer calls
90-180 judge calls
```

Purpose:

- Get preliminary accuracy.
- Identify failure patterns.
- Check whether the pipeline is stable.
- Estimate full cost.

### 18.3 Full Mini Experiment

Only after the pilot is stable, run the full selected subset.

Possible full mini experiment:

```text
All 10 LoCoMo conversations
All category 1-4 QA questions
3 modes
```

If cost is too high, use a balanced subset:

```text
same number of questions per category
same question IDs across all three modes
```

## 19. Cost Control Rules

1. Do not run the full experiment before a smoke test.
2. Cache every response.
3. Save raw API responses.
4. Resume from existing results if a run is interrupted.
5. Never rerun completed samples unless explicitly forced.
6. Use DeepSeek V4 Flash for answer generation.
7. Use DeepSeek V4 Pro only for judging.
8. Keep judge output short.
9. Use temperature 0.
10. Log token usage for every API call.

Recommended caching key:

```text
hash(mode + sample_id + question_id + model_name + prompt_version)
```

## 20. Reproducibility Requirements

Every run should record:

```text
run_id
date
git commit hash
dataset path
dataset checksum
LightMem commit hash
answer model
judge model
DeepSeek base URL
retrieval mode
retrieval limit
embedding model
LLMLingua model
GPU type
CUDA version
Python version
prompt version
number of samples
number of questions
```

Create:

```text
results/comparison/run_metadata.json
```

Suggested schema:

```json
{
  "run_id": "YYYYMMDD_HHMMSS",
  "project_commit": "...",
  "lightmem_commit": "...",
  "dataset_path": "data/locomo/locomo10.json",
  "dataset_checksum": "...",
  "answer_model": "deepseek-v4-flash",
  "judge_model": "deepseek-v4-pro",
  "retrieval_mode": "combined",
  "total_limit": 60,
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
  "llmlingua_model": "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
  "gpu": "...",
  "python_version": "...",
  "num_questions": 0
}
```

Codex task:

```text
Add run metadata logging. Every major script should save or update results/comparison/run_metadata.json with model names, prompt versions, dataset checksum, git commit hash, LightMem commit hash, retrieval settings, and environment information.
```

## 21. Prompt Versioning

Every prompt file should have a version header.

Example:

```text
Prompt name: raw_context_answer
Version: v0.1
Last updated: 2026-05-22
```

Prompt files:

```text
prompts/raw_context_answer.txt
prompts/memory_based_answer.txt
prompts/judge_answer.txt
prompts/failure_case_analysis.txt
```

If a prompt changes, do not silently overwrite results. Either:

1. create a new run ID, or
2. record prompt version in result files.

## 22. Expected Final Tables

### 22.1 Main Three-Mode Result Table

| Mode | Accuracy | Avg Judge Score | Answer Input Tokens | Answer Output Tokens | Judge Tokens | Runtime |
|---|---:|---:|---:|---:|---:|---:|
| Raw Context | TBD | TBD | TBD | TBD | TBD | TBD |
| Online-Only Memory | TBD | TBD | TBD | TBD | TBD | TBD |
| Offline-Updated Memory | TBD | TBD | TBD | TBD | TBD | TBD |

### 22.2 Category Breakdown

| Category | Raw Context | Online-Only | Offline-Updated | Best Mode | Observation |
|---|---:|---:|---:|---|---|
| Single-hop | TBD | TBD | TBD | TBD | TBD |
| Multi-hop | TBD | TBD | TBD | TBD | TBD |
| Temporal | TBD | TBD | TBD | TBD | TBD |
| Open-domain | TBD | TBD | TBD | TBD | TBD |

### 22.3 Transition Pattern Table

| Pattern | Count | Interpretation |
|---|---:|---|
| 1/1/1 | TBD | all modes succeed |
| 1/1/0 | TBD | offline update may hurt |
| 1/0/1 | TBD | offline update may recover |
| 1/0/0 | TBD | memory pipeline loses raw information |
| 0/1/1 | TBD | memory removes raw-context noise |
| 0/1/0 | TBD | offline update may damage useful online memory |
| 0/0/1 | TBD | offline update creates useful memory |
| 0/0/0 | TBD | all modes fail |

## 23. Final Report Outline

The final report should be written in `analysis.md`.

Recommended structure:

```text
1. Motivation
2. Experimental Setup
3. Dataset
4. Three Compared Modes
5. Implementation Details
6. Main Results
7. Category-Level Analysis
8. Cost and Token Analysis
9. Failure Case Analysis
10. Threats to Validity
11. Conclusion
12. Future Work
```

### 23.1 Threats to Validity

The report must mention:

1. DeepSeek V4 Pro judge may introduce evaluation bias.
2. The raw context prompt may not be perfectly optimized.
3. LightMem official scripts may have configuration choices that affect results.
4. Small sample size limits statistical confidence.
5. LoCoMo has only 10 conversations, so results are preliminary.
6. Using the same API provider family for answer generation and judging may create correlated bias.
7. Some failures may come from the answer model rather than the memory system.

## 24. Minimal Viable Completion Criteria

The project is minimally complete when the repository contains:

1. A working raw context baseline.
2. A working online-only memory evaluation using `qdrant_pre_update`.
3. A working offline-updated memory evaluation using `qdrant_post_update`.
4. A normalized result file across all three modes.
5. A three-mode comparison table.
6. At least 5 manually inspected failure cases.
7. A written analysis explaining what the results suggest.

## 25. Recommended Execution Order

Follow this exact order:

```text
Step 1: Clone LightMem official repository.
Step 2: Install LightMem in a Python 3.11 environment.
Step 3: Download or copy LoCoMo data.
Step 4: Inspect LoCoMo data structure.
Step 5: Inspect LightMem LoCoMo scripts.
Step 6: Configure API keys and model paths.
Step 7: Run a tiny LightMem memory build test.
Step 8: Confirm qdrant_pre_update and qdrant_post_update are produced.
Step 9: Run online-only evaluation on 5 questions.
Step 10: Run offline-updated evaluation on the same 5 questions.
Step 11: Implement raw context baseline.
Step 12: Run raw context baseline on the same 5 questions.
Step 13: Normalize results.
Step 14: Compare the three modes.
Step 15: Fix bugs and stabilize output format.
Step 16: Run a 30-60 question pilot.
Step 17: Analyze pilot results.
Step 18: Run the final selected experiment.
Step 19: Generate tables.
Step 20: Write failure case analysis.
Step 21: Write final report.
```

## 26. Codex Master Prompt

Use the following prompt when asking Codex to help with implementation:

```text
You are helping me implement a small research experiment repository.

The project compares three information-access modes on LoCoMo:

1. Raw Context + DeepSeek V4 Flash
2. Online-Only LightMem Memory + DeepSeek V4 Flash
3. Offline-Updated LightMem Memory + DeepSeek V4 Flash

DeepSeek V4 Pro is used only as the automatic judge.

The official LightMem repository is cloned under external/LightMem. Its LoCoMo scripts are under external/LightMem/experiments/locomo. The official add_locomo.py script builds qdrant_pre_update and qdrant_post_update. qdrant_pre_update corresponds to online-only memory, and qdrant_post_update corresponds to offline-updated memory.

Your job is not to reimplement LightMem. Your job is to build the missing raw context baseline, wrapper scripts, result normalization, three-mode comparison, and failure case analysis.

Important constraints:

- Keep the answering model fixed across all three modes.
- Use DeepSeek V4 Flash for answering.
- Use DeepSeek V4 Pro for judging.
- Do not reveal the mode name to the judge.
- Save all outputs as JSON.
- Make scripts resumable.
- Do not overwrite existing results unless a --force flag is provided.
- Log token usage, runtime, prompt version, model name, dataset path, and git commit hash.
- Keep result schemas consistent across the three modes.

Please implement the next requested file carefully, with clear error handling and minimal assumptions about the LoCoMo JSON structure.
```

## 27. Immediate Next Actions

The next concrete actions are:

```bash
mkdir -p external scripts src/utils prompts data/locomo results/comparison notes logs

git clone https://github.com/zjunlp/LightMem.git external/LightMem

touch EXPERIMENT_WORKFLOW.md
touch notes/lightmem_repo_understanding.md
touch notes/locomo_data_notes.md
touch notes/experiment_log.md

touch src/inspect_locomo.py
touch src/run_raw_context_locomo.py
touch src/normalize_results.py
touch src/compare_three_modes.py
touch src/analyze_failure_cases.py

touch scripts/build_locomo_memory.sh
touch scripts/eval_raw_context.sh
touch scripts/eval_online_only.sh
touch scripts/eval_offline_updated.sh
touch scripts/compare_three_modes.sh

touch prompts/raw_context_answer.txt
touch prompts/memory_based_answer.txt
touch prompts/judge_answer.txt
```

The first implementation task should be:

```text
src/inspect_locomo.py
```

The second implementation task should be:

```text
notes/lightmem_repo_understanding.md
```

The third implementation task should be:

```text
src/run_raw_context_locomo.py
```
