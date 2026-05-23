#!/usr/bin/env python3
"""
run_raw_context_locomo_end_to_end.py

End-to-end Direct Raw Context baseline evaluation for LoCoMo.

This script does NOT build or use Qdrant. It directly formats the original
LoCoMo conversation transcript as raw context, asks an OpenAI-compatible LLM
(e.g. DeepSeek V4 Flash) to answer each QA question, then uses an
OpenAI-compatible judge model (e.g. DeepSeek V4 Pro) to evaluate the answer.

The output schema is intentionally close to LightMem's experiments/locomo/search_locomo.py:
- per-sample files: sample_<sample_id>.json
- summary file: summary.json
- each QA result contains: question, prediction, reference, category,
  retrieved_count, speaker_distribution, retrieval_time, metrics, token_usage

Smoke test example:
python run_raw_context_locomo_end_to_end.py \
  --dataset ../../dataset/locomo/locomo10.json \
  --output-dir ./results/raw_context/evaluation_smoke \
  --max-questions 5 \
  --llm-api-key "$DEEPSEEK_API_KEY" \
  --llm-base-url "$DEEPSEEK_BASE_URL" \
  --llm-model deepseek-v4-flash \
  --judge-api-key "$DEEPSEEK_API_KEY" \
  --judge-base-url "$DEEPSEEK_BASE_URL" \
  --judge-model deepseek-v4-pro
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from openai import OpenAI
from tqdm import tqdm


RUN_TIMESTAMP = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")

RAW_CONTEXT_SYSTEM_PROMPT = """You are a careful question-answering assistant.

You must answer the question using ONLY the information in the provided long-term conversation transcript.
If the answer cannot be determined from the transcript, answer "Unknown".
Keep the answer concise and factual.
Do not mention that you are using a transcript.
"""

RAW_CONTEXT_USER_PROMPT_TEMPLATE = """Conversation transcript:
{conversation_history}

Question:
{question}

Answer concisely:"""

JUDGE_SYSTEM_PROMPT = """You are an automatic evaluator for long-term conversation question answering.

You will receive a question, a reference answer, and a candidate answer.
Evaluate whether the candidate answer is semantically correct according to the reference answer.

Rules:
- The candidate does not need to match the reference word-for-word.
- Mark correct if it contains the same key information and does not contradict the reference.
- Mark wrong if it is missing the key information, contradicts the reference, or says Unknown when the reference gives an answer.
- If the reference answer is ambiguous, judge based on the main semantic content.

Return ONLY valid JSON:
{
  "judge_correct": 1 or 0,
  "judge_response": "CORRECT" or "WRONG",
  "reason": "brief explanation"
}
"""

JUDGE_USER_PROMPT_TEMPLATE = """Question:
{question}

Reference answer:
{reference}

Candidate answer:
{prediction}

Return JSON only."""


def setup_logger(output_dir: Path) -> logging.Logger:
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("raw_context_locomo")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler = logging.FileHandler(logs_dir / f"raw_context_{RUN_TIMESTAMP}.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def stable_id(text: str, length: int = 12) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:length]


def safe_filename(value: str) -> str:
    value = str(value)
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return value[:180] if len(value) > 180 else value


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def dataset_checksum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_locomo_dataset(data_path: Path) -> List[Dict[str, Any]]:
    raw = load_json(data_path)
    if not isinstance(raw, list):
        raise ValueError(f"Expected LoCoMo JSON to be a list, got {type(raw)}")

    samples: List[Dict[str, Any]] = []
    for item_idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue

        sample_id = str(item.get("sample_id", f"sample_{item_idx}"))
        conversation = item.get("conversation", {})
        qa_items = item.get("qa", [])

        parsed_qa: List[Dict[str, Any]] = []
        for qa_idx, qa in enumerate(qa_items):
            if not isinstance(qa, dict):
                continue
            question = qa.get("question")
            if question is None:
                continue

            reference = qa.get("answer")
            if reference is None or reference == "":
                reference = qa.get("adversarial_answer", "")

            category = qa.get("category", qa.get("question_type", "unknown"))
            question_id = (
                qa.get("question_id")
                or qa.get("qa_id")
                or qa.get("id")
                or f"{sample_id}_q{qa_idx:04d}_{stable_id(str(question))}"
            )

            parsed_qa.append(
                {
                    "question_id": str(question_id),
                    "qa_index": qa_idx,
                    "question": str(question),
                    "answer": "" if reference is None else str(reference),
                    "category": category,
                    "raw_qa": qa,
                }
            )

        samples.append(
            {
                "sample_id": sample_id,
                "conversation": conversation,
                "qa": parsed_qa,
            }
        )

    return samples


def session_sort_key(key: str) -> Tuple[int, str]:
    try:
        return (int(key.split("_")[1]), key)
    except Exception:
        return (10**9, key)


def format_turn(turn: Dict[str, Any]) -> Optional[str]:
    speaker = turn.get("speaker") or turn.get("role") or turn.get("name") or "Unknown"
    text = (
        turn.get("text")
        or turn.get("content")
        or turn.get("utterance")
        or turn.get("message")
        or ""
    )
    text = str(text).strip()

    caption = turn.get("blip_caption") or turn.get("caption")
    query = turn.get("query")

    extra_parts: List[str] = []
    if caption:
        extra_parts.append(f"image description: {caption}")
    if query:
        extra_parts.append(f"image query: {query}")

    suffix = ""
    if extra_parts:
        suffix = " (" + "; ".join(str(x) for x in extra_parts) + ")"

    if not text and not suffix:
        return None
    return f"{speaker}: {text}{suffix}".strip()


def format_conversation_history(conversation: Dict[str, Any], max_context_chars: Optional[int] = None) -> str:
    if not isinstance(conversation, dict):
        return str(conversation)

    session_keys = [
        k for k in conversation.keys()
        if k.startswith("session_") and not k.endswith("_date_time")
    ]
    session_keys = sorted(session_keys, key=session_sort_key)

    lines: List[str] = []
    for session_key in session_keys:
        timestamp = conversation.get(f"{session_key}_date_time", "")
        session_label = session_key.replace("_", " ").title()
        if timestamp:
            lines.append(f"=== {session_label} | {timestamp} ===")
        else:
            lines.append(f"=== {session_label} ===")

        session_value = conversation.get(session_key, [])
        if isinstance(session_value, list):
            for turn in session_value:
                if isinstance(turn, dict):
                    line = format_turn(turn)
                    if line:
                        lines.append(line)
                else:
                    lines.append(str(turn))
        else:
            lines.append(str(session_value))
        lines.append("")

    text = "\n".join(lines).strip()
    if max_context_chars is not None and max_context_chars > 0 and len(text) > max_context_chars:
        text = "[Conversation truncated: showing the most recent part]\n" + text[-max_context_chars:]
    return text


def build_answer_prompt(question: str, conversation_history: str) -> str:
    return RAW_CONTEXT_USER_PROMPT_TEMPLATE.format(
        conversation_history=conversation_history,
        question=question,
    )


def extract_usage(response: Any) -> Dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def get(name: str) -> int:
        if isinstance(usage, dict):
            return int(usage.get(name, 0) or 0)
        return int(getattr(usage, name, 0) or 0)

    return {
        "prompt_tokens": get("prompt_tokens"),
        "completion_tokens": get("completion_tokens"),
        "total_tokens": get("total_tokens"),
    }


def call_chat(
    client: OpenAI,
    model: str,
    messages: List[Dict[str, str]],
    max_retries: int,
    retry_sleep: float,
    temperature: float = 0.0,
    max_tokens: Optional[int] = None,
    json_mode: bool = False,
) -> Tuple[str, Dict[str, int], Optional[str]]:
    last_err: Optional[str] = None

    for attempt in range(max_retries + 1):
        try:
            kwargs: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
            }
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content or ""
            return content.strip(), extract_usage(response), None
        except Exception as exc:
            last_err = repr(exc)
            if json_mode:
                try:
                    kwargs = {"model": model, "messages": messages, "temperature": temperature}
                    if max_tokens is not None:
                        kwargs["max_tokens"] = max_tokens
                    response = client.chat.completions.create(**kwargs)
                    content = response.choices[0].message.content or ""
                    return content.strip(), extract_usage(response), None
                except Exception as exc2:
                    last_err = repr(exc2)

            if attempt < max_retries:
                time.sleep(retry_sleep * (attempt + 1))

    return "", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, last_err


def parse_judge_json(text: str) -> Dict[str, Any]:
    if not text:
        return {"judge_correct": 0, "judge_response": "", "reason": "empty judge response", "raw": text}

    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        obj = json.loads(cleaned)
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group(0))
            except Exception:
                obj = {}
        else:
            obj = {}

    if isinstance(obj, dict) and obj:
        correct = obj.get("judge_correct", obj.get("score", obj.get("correct", 0)))
        if isinstance(correct, str):
            correct_lower = correct.strip().lower()
            correct_int = 1 if correct_lower in {"1", "true", "correct", "yes"} else 0
        else:
            try:
                correct_int = 1 if float(correct) >= 0.5 else 0
            except Exception:
                correct_int = 0

        response = obj.get("judge_response") or ("CORRECT" if correct_int == 1 else "WRONG")
        return {
            "judge_correct": int(correct_int),
            "judge_response": str(response).upper(),
            "reason": str(obj.get("reason", "")),
            "raw": text,
        }

    upper = cleaned.upper()
    if "CORRECT" in upper and "WRONG" not in upper:
        return {"judge_correct": 1, "judge_response": "CORRECT", "reason": "fallback keyword parse", "raw": text}
    return {"judge_correct": 0, "judge_response": "WRONG", "reason": "failed to parse judge JSON", "raw": text}


def judge_answer(
    client: OpenAI,
    model: str,
    question: str,
    reference: str,
    prediction: str,
    max_retries: int,
    retry_sleep: float,
) -> Tuple[Dict[str, Any], Dict[str, int], Optional[str]]:
    user_prompt = JUDGE_USER_PROMPT_TEMPLATE.format(
        question=question,
        reference=reference,
        prediction=prediction,
    )
    text, usage, err = call_chat(
        client=client,
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_retries=max_retries,
        retry_sleep=retry_sleep,
        temperature=0.0,
        max_tokens=256,
        json_mode=True,
    )
    parsed = parse_judge_json(text)
    if err:
        parsed["error"] = err
    return parsed, usage, err


def iter_selected_qa(
    samples: List[Dict[str, Any]],
    allow_categories: List[int],
    max_questions: Optional[int],
    max_samples: Optional[int],
) -> Iterable[Tuple[Dict[str, Any], Dict[str, Any]]]:
    emitted = 0
    used_samples = samples if max_samples is None else samples[:max_samples]
    allow_set = set(int(x) for x in allow_categories)

    for sample in used_samples:
        for qa in sample.get("qa", []):
            try:
                cat_int = int(qa.get("category", 0))
            except Exception:
                continue
            if cat_int == 5 or cat_int not in allow_set:
                continue
            yield sample, qa
            emitted += 1
            if max_questions is not None and emitted >= max_questions:
                return


def sample_output_path(output_dir: Path, sample_id: str) -> Path:
    return output_dir / f"sample_{safe_filename(sample_id)}.json"


def load_existing_sample_result(path: Path, sample_id: str) -> Dict[str, Any]:
    if path.exists():
        try:
            obj = load_json(path)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {
        "sample_id": sample_id,
        "results": [],
        "token_stats": {
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
            "answer_api_calls": 0,
            "judge_prompt_tokens": 0,
            "judge_completion_tokens": 0,
            "judge_total_tokens": 0,
            "judge_api_calls": 0,
        },
    }


def update_token_stats(stats: Dict[str, int], prefix: str, usage: Dict[str, int]) -> None:
    if prefix == "answer":
        stats["total_prompt_tokens"] = stats.get("total_prompt_tokens", 0) + usage.get("prompt_tokens", 0)
        stats["total_completion_tokens"] = stats.get("total_completion_tokens", 0) + usage.get("completion_tokens", 0)
        stats["total_tokens"] = stats.get("total_tokens", 0) + usage.get("total_tokens", 0)
        stats["answer_api_calls"] = stats.get("answer_api_calls", 0) + 1
    elif prefix == "judge":
        stats["judge_prompt_tokens"] = stats.get("judge_prompt_tokens", 0) + usage.get("prompt_tokens", 0)
        stats["judge_completion_tokens"] = stats.get("judge_completion_tokens", 0) + usage.get("completion_tokens", 0)
        stats["judge_total_tokens"] = stats.get("judge_total_tokens", 0) + usage.get("total_tokens", 0)
        stats["judge_api_calls"] = stats.get("judge_api_calls", 0) + 1


def result_key(sample_id: str, question_id: str) -> str:
    return f"{sample_id}::{question_id}"


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end direct raw-context LoCoMo evaluation without Qdrant.")
    parser.add_argument("--dataset", type=str, required=True, help="Path to locomo10.json")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory")
    parser.add_argument("--allow-categories", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--max-questions", type=int, default=None, help="Maximum number of QA questions to evaluate")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum number of LoCoMo samples to scan")
    parser.add_argument("--sample-ids", type=str, nargs='+', default=None, help="Optional list of sample IDs to include, e.g. conv-26 conv-30")
    parser.add_argument("--max-context-chars", type=int, default=None, help="Optional truncation limit for raw transcript characters")
    parser.add_argument("--force", action="store_true", help="Recompute existing question results")

    parser.add_argument("--llm-api-key", type=str, required=True)
    parser.add_argument("--llm-base-url", type=str, required=True)
    parser.add_argument("--llm-model", type=str, required=True)

    parser.add_argument("--judge-api-key", type=str, required=True)
    parser.add_argument("--judge-base-url", type=str, required=True)
    parser.add_argument("--judge-model", type=str, required=True)
    parser.add_argument("--skip-judge", action="store_true")

    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-sleep", type=float, default=3.0)
    parser.add_argument("--answer-max-tokens", type=int, default=256)
    parser.add_argument("--sleep-between-calls", type=float, default=0.0)

    args = parser.parse_args()

    dataset_path = Path(args.dataset).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output_dir)

    logger.info("=" * 80)
    logger.info("Direct Raw Context LoCoMo Evaluation")
    logger.info("=" * 80)
    logger.info(f"Dataset: {dataset_path}")
    logger.info(f"Output dir: {output_dir}")
    logger.info(f"LLM model: {args.llm_model}")
    logger.info(f"Judge model: {args.judge_model}")
    logger.info(f"Allowed categories: {args.allow_categories}")
    logger.info(f"Max questions: {args.max_questions}")
    logger.info(f"Max samples: {args.max_samples}")
    logger.info(f"Force recompute: {args.force}")
    logger.info("=" * 80)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    samples = parse_locomo_dataset(dataset_path)
    if args.sample_ids is not None:
        sample_ids_set = set(args.sample_ids)
        samples = [s for s in samples if s['sample_id'] in sample_ids_set]
        logger.info(f"Filtered dataset to {len(samples)} samples by sample_ids={args.sample_ids}")
        if not samples:
            raise ValueError(f"No samples matched sample_ids={args.sample_ids}")

    selected_pairs = list(iter_selected_qa(samples, args.allow_categories, args.max_questions, args.max_samples))
    logger.info(f"Loaded {len(samples)} LoCoMo samples")
    logger.info(f"Selected {len(selected_pairs)} QA items")

    llm_client = OpenAI(api_key=args.llm_api_key, base_url=args.llm_base_url)
    judge_client = None if args.skip_judge else OpenAI(api_key=args.judge_api_key, base_url=args.judge_base_url)

    raw_context_cache: Dict[str, str] = {}
    by_sample: Dict[str, List[Dict[str, Any]]] = {}
    sample_lookup: Dict[str, Dict[str, Any]] = {}
    for sample, qa in selected_pairs:
        sid = sample["sample_id"]
        by_sample.setdefault(sid, []).append(qa)
        sample_lookup[sid] = sample

    skipped_existing = 0
    errors = 0

    for sample_id, qa_list in tqdm(by_sample.items(), desc="Processing samples"):
        sample = sample_lookup[sample_id]
        out_path = sample_output_path(output_dir, sample_id)
        sample_result = load_existing_sample_result(out_path, sample_id)
        sample_result["sample_id"] = sample_id
        sample_result.setdefault("results", [])
        sample_result.setdefault("token_stats", {})

        existing_keys = set()
        for r in sample_result.get("results", []):
            existing_qid = str(r.get("question_id", stable_id(str(r.get("question", "")))))
            existing_keys.add(result_key(sample_id, existing_qid))

        if sample_id not in raw_context_cache:
            raw_context_cache[sample_id] = format_conversation_history(
                sample.get("conversation", {}),
                max_context_chars=args.max_context_chars,
            )
        raw_context = raw_context_cache[sample_id]

        for qa in qa_list:
            qid = str(qa["question_id"])
            key = result_key(sample_id, qid)
            if key in existing_keys and not args.force:
                skipped_existing += 1
                continue

            question = qa["question"]
            reference = qa["answer"]
            try:
                category = int(qa.get("category", 0))
            except Exception:
                category = 0

            logger.info(f"[{sample_id}] {qid} | Category {category}")
            user_prompt = build_answer_prompt(question, raw_context)

            start_answer = time.time()
            prediction, answer_usage, answer_err = call_chat(
                client=llm_client,
                model=args.llm_model,
                messages=[
                    {"role": "system", "content": RAW_CONTEXT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                max_retries=args.max_retries,
                retry_sleep=args.retry_sleep,
                temperature=0.0,
                max_tokens=args.answer_max_tokens,
                json_mode=False,
            )
            answer_time = time.time() - start_answer

            if answer_err:
                errors += 1
                logger.error(f"[{sample_id}] Answer API failed: {answer_err}")

            metrics: Dict[str, Any]
            judge_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            judge_time = 0.0
            if args.skip_judge or judge_client is None:
                metrics = {"judge_correct": 0, "judge_response": "", "reason": "judge skipped", "raw": ""}
            else:
                start_judge = time.time()
                metrics, judge_usage, judge_err = judge_answer(
                    client=judge_client,
                    model=args.judge_model,
                    question=question,
                    reference=reference,
                    prediction=prediction,
                    max_retries=args.max_retries,
                    retry_sleep=args.retry_sleep,
                )
                judge_time = time.time() - start_judge
                if judge_err:
                    errors += 1
                    logger.error(f"[{sample_id}] Judge API failed: {judge_err}")

            result_dict = {
                "question_id": qid,
                "qa_index": qa.get("qa_index"),
                "question": question,
                "prediction": prediction,
                "reference": reference,
                "category": category,
                "retrieved_count": 0,
                "speaker_distribution": {"raw_context_direct": 1},
                "retrieval_time": 0.0,
                "raw_context_chars": len(raw_context),
                "metrics": {
                    "judge_correct": int(metrics.get("judge_correct", 0)),
                    "judge_response": metrics.get("judge_response", ""),
                    "reason": metrics.get("reason", ""),
                },
                "judge_raw": metrics.get("raw", ""),
                "token_usage": {
                    "prompt_tokens": answer_usage.get("prompt_tokens", 0),
                    "completion_tokens": answer_usage.get("completion_tokens", 0),
                    "total_tokens": answer_usage.get("total_tokens", 0),
                },
                "judge_token_usage": {
                    "prompt_tokens": judge_usage.get("prompt_tokens", 0),
                    "completion_tokens": judge_usage.get("completion_tokens", 0),
                    "total_tokens": judge_usage.get("total_tokens", 0),
                },
                "runtime": {
                    "answer_time": answer_time,
                    "judge_time": judge_time,
                    "total_time": answer_time + judge_time,
                },
                "mode": "raw_context_direct",
                "answer_model": args.llm_model,
                "judge_model": args.judge_model,
                "answer_error": answer_err,
            }

            sample_result["results"].append(result_dict)
            token_stats = sample_result.setdefault("token_stats", {})
            update_token_stats(token_stats, "answer", answer_usage)
            if not args.skip_judge:
                update_token_stats(token_stats, "judge", judge_usage)

            save_json(out_path, sample_result)
            logger.info(f"Prediction: {prediction}")
            logger.info(f"Judge: {result_dict['metrics']['judge_response']}")

            if args.sleep_between_calls > 0:
                time.sleep(args.sleep_between_calls)

    saved_results: List[Dict[str, Any]] = []
    for sample_file in sorted(output_dir.glob("sample_*.json")):
        obj = load_json(sample_file)
        if isinstance(obj, dict):
            saved_results.append(obj)

    summary_scores: List[float] = []
    summary_category_scores: Dict[int, List[float]] = {}
    summary_category_counts: Dict[int, int] = {int(c): 0 for c in args.allow_categories}
    total_answer_prompt = total_answer_completion = total_answer_tokens = total_answer_calls = 0
    total_judge_prompt = total_judge_completion = total_judge_tokens = total_judge_calls = 0
    total_saved_questions = 0

    for sample_result in saved_results:
        token_stats = sample_result.get("token_stats", {})
        total_answer_prompt += int(token_stats.get("total_prompt_tokens", 0) or 0)
        total_answer_completion += int(token_stats.get("total_completion_tokens", 0) or 0)
        total_answer_tokens += int(token_stats.get("total_tokens", 0) or 0)
        total_answer_calls += int(token_stats.get("answer_api_calls", 0) or 0)
        total_judge_prompt += int(token_stats.get("judge_prompt_tokens", 0) or 0)
        total_judge_completion += int(token_stats.get("judge_completion_tokens", 0) or 0)
        total_judge_tokens += int(token_stats.get("judge_total_tokens", 0) or 0)
        total_judge_calls += int(token_stats.get("judge_api_calls", 0) or 0)

        for r in sample_result.get("results", []):
            try:
                cat = int(r.get("category", 0))
            except Exception:
                cat = 0
            score = float(r.get("metrics", {}).get("judge_correct", 0) or 0)
            summary_scores.append(score)
            summary_category_scores.setdefault(cat, []).append(score)
            summary_category_counts[cat] = summary_category_counts.get(cat, 0) + 1
            total_saved_questions += 1

    aggregate_metrics: Dict[str, Any] = {"overall": {}}
    aggregate_metrics["overall"]["judge_correct"] = {
        "mean": float(np.mean(summary_scores)) if summary_scores else 0.0,
        "std": float(np.std(summary_scores)) if summary_scores else 0.0,
        "count": int(len(summary_scores)),
    }
    for cat in sorted(summary_category_scores.keys()):
        vals = summary_category_scores[cat]
        aggregate_metrics[f"category_{cat}"] = {
            "judge_correct": {
                "mean": float(np.mean(vals)) if vals else 0.0,
                "std": float(np.std(vals)) if vals else 0.0,
                "count": int(len(vals)),
            }
        }

    summary = {
        "llm_model": args.llm_model,
        "judge_model": args.judge_model,
        "dataset": str(dataset_path),
        "dataset_sha256": dataset_checksum(dataset_path),
        "total_questions": total_saved_questions,
        "total_samples": len(saved_results),
        "category_distribution": {str(k): int(v) for k, v in sorted(summary_category_counts.items())},
        "config": {
            "method": "raw_context_direct",
            "retrieval_mode": "none",
            "allow_categories": args.allow_categories,
            "max_questions": args.max_questions,
            "max_samples": args.max_samples,
            "max_context_chars": args.max_context_chars,
            "answer_max_tokens": args.answer_max_tokens,
            "skip_judge": args.skip_judge,
        },
        "aggregate_metrics": aggregate_metrics,
        "token_statistics": {
            "answer": {
                "total_prompt_tokens": total_answer_prompt,
                "total_completion_tokens": total_answer_completion,
                "total_tokens": total_answer_tokens,
                "total_api_calls": total_answer_calls,
                "avg_prompt_tokens_per_call": total_answer_prompt / total_answer_calls if total_answer_calls else 0,
                "avg_completion_tokens_per_call": total_answer_completion / total_answer_calls if total_answer_calls else 0,
                "avg_total_tokens_per_call": total_answer_tokens / total_answer_calls if total_answer_calls else 0,
            },
            "judge": {
                "total_prompt_tokens": total_judge_prompt,
                "total_completion_tokens": total_judge_completion,
                "total_tokens": total_judge_tokens,
                "total_api_calls": total_judge_calls,
                "avg_prompt_tokens_per_call": total_judge_prompt / total_judge_calls if total_judge_calls else 0,
                "avg_completion_tokens_per_call": total_judge_completion / total_judge_calls if total_judge_calls else 0,
                "avg_total_tokens_per_call": total_judge_tokens / total_judge_calls if total_judge_calls else 0,
            },
        },
        "runtime_metadata": {
            "timestamp": RUN_TIMESTAMP,
            "python": sys.version,
            "output_dir": str(output_dir),
            "skipped_existing": skipped_existing,
            "errors": errors,
        },
    }

    save_json(output_dir / "summary.json", summary)
    logger.info("=" * 80)
    logger.info("Raw Context Evaluation Complete")
    logger.info(f"Saved samples: {len(saved_results)}")
    logger.info(f"Saved questions: {total_saved_questions}")
    logger.info(f"Overall judge_correct: {aggregate_metrics['overall']['judge_correct']['mean']:.4f}")
    logger.info(f"Summary: {output_dir / 'summary.json'}")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
