#!/usr/bin/env python3
"""
Build a three-mode statistics table from LoCoMo evaluation outputs when there is NO summary.json.

Expected directory layout:
  raw_dir/sample_conv26.json ...
  online_dir/sample_conv26.json ...
  offline_dir/sample_conv26.json ...

The script recursively reads sample_*.json files, extracts per-question correctness and token usage,
and writes:
  - three_mode_stats_table.md
  - three_mode_stats_table.csv
  - three_mode_stats_table.json

It is intentionally schema-tolerant because LightMem/Codex-generated outputs may use slightly different keys.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


MODE_LABELS = {
    "raw": "Raw Context",
    "online": "Online-Only Memory",
    "offline": "Offline-Updated Memory",
}


TOKEN_KEYS = {
    "input": [
        "input_tokens", "prompt_tokens", "answer_input_tokens", "llm_input_tokens",
        "completion_input_tokens", "total_input_tokens",
    ],
    "output": [
        "output_tokens", "completion_tokens", "answer_output_tokens", "llm_output_tokens",
        "completion_output_tokens", "total_output_tokens",
    ],
    "total": [
        "total_tokens", "answer_total_tokens", "llm_total_tokens",
    ],
}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def find_sample_files(directory: Path) -> List[Path]:
    if not directory.exists():
        raise FileNotFoundError(f"Directory does not exist: {directory}")
    files = sorted(directory.glob("sample_*.json"))
    if not files:
        # fallback: allow nested sample files
        files = sorted(directory.rglob("sample_*.json"))
    if not files:
        raise FileNotFoundError(f"No sample_*.json files found under: {directory}")
    return files


def normalize_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def coerce_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"correct", "true", "yes", "right"}:
            return 1.0
        if v in {"incorrect", "wrong", "false", "no"}:
            return 0.0
        if v in {"partially_correct", "partial", "partly correct"}:
            return 0.5
        try:
            return float(v)
        except ValueError:
            return None
    return None


def deep_get(obj: Any, paths: Iterable[Tuple[str, ...]]) -> Optional[Any]:
    for path in paths:
        cur = obj
        ok = True
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok:
            return cur
    return None


def extract_correctness(result: Dict[str, Any]) -> Optional[float]:
    # Common direct fields.
    candidates = [
        ("judge_label",),
        ("judge_score",),
        ("score",),
        ("correct",),
        ("is_correct",),
        ("accuracy",),
        ("metrics", "judge_label"),
        ("metrics", "judge_score"),
        ("metrics", "score"),
        ("metrics", "correct"),
        ("metrics", "accuracy"),
        ("judge_result", "score"),
        ("judge_result", "judge_score"),
        ("judge_result", "correct"),
        ("judge", "score"),
        ("judge", "judge_score"),
        ("judge", "correct"),
    ]
    value = deep_get(result, candidates)
    score = coerce_float(value)
    if score is not None:
        return score

    # Verdict fields.
    verdict = deep_get(result, [
        ("judge_response",),
        ("verdict",),
        ("judge_verdict",),
        ("metrics", "verdict"),
        ("metrics", "judge_response"),
        ("judge_result", "verdict"),
        ("judge", "verdict"),
    ])
    return coerce_float(verdict)


def sum_numeric_values_for_keys(obj: Any, keys: List[str]) -> int:
    total = 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            lk = str(k).lower()
            if lk in keys:
                n = coerce_float(v)
                if n is not None:
                    total += int(n)
            total += sum_numeric_values_for_keys(v, keys)
    elif isinstance(obj, list):
        for item in obj:
            total += sum_numeric_values_for_keys(item, keys)
    return total


def extract_tokens(result: Dict[str, Any]) -> Dict[str, int]:
    # Try explicit usage dictionaries first, then recursive key search.
    usage = None
    for key in ["token_usage", "usage", "tokens", "api_usage"]:
        if isinstance(result.get(key), dict):
            usage = result[key]
            break
    source = usage if usage is not None else result

    input_tokens = sum_numeric_values_for_keys(source, [k.lower() for k in TOKEN_KEYS["input"]])
    output_tokens = sum_numeric_values_for_keys(source, [k.lower() for k in TOKEN_KEYS["output"]])
    total_tokens = sum_numeric_values_for_keys(source, [k.lower() for k in TOKEN_KEYS["total"]])

    # Common OpenAI format: prompt_tokens/completion_tokens/total_tokens may already be counted above.
    # If total is missing, derive it.
    if total_tokens == 0:
        total_tokens = input_tokens + output_tokens

    # If total exists but input/output are absent, keep total and leave input/output as 0.
    return {
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "total_tokens": int(total_tokens),
    }


def extract_results_from_sample_json(data: Any, source_file: Path) -> Tuple[str, List[Dict[str, Any]]]:
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level dict in {source_file}")

    sample_id = str(data.get("sample_id") or data.get("conversation_id") or source_file.stem.replace("sample_", ""))

    # Common result containers.
    for key in ["results", "qa_results", "qas", "questions", "items", "evaluations"]:
        if isinstance(data.get(key), list):
            return sample_id, data[key]

    # Some scripts may store a list under category-specific keys; collect dict-like items.
    collected: List[Dict[str, Any]] = []
    for v in data.values():
        if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
            if any("question" in x for x in v):
                collected.extend(v)
    if collected:
        return sample_id, collected

    raise ValueError(f"Could not find per-question results list in {source_file}")


def aggregate_mode(directory: Path) -> Dict[str, Any]:
    files = find_sample_files(directory)
    total_questions = 0
    scored_questions = 0
    score_sum = 0.0
    binary_correct = 0
    token_totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    sample_ids: List[str] = []
    category_counts: Dict[str, int] = {}
    warnings: List[str] = []

    for file in files:
        try:
            sample_id, results = extract_results_from_sample_json(load_json(file), file)
        except Exception as e:
            warnings.append(f"Failed to parse {file}: {e}")
            continue
        sample_ids.append(sample_id)

        for idx, result in enumerate(results):
            if not isinstance(result, dict):
                continue
            total_questions += 1
            category = str(result.get("category", result.get("question_type", "unknown")))
            category_counts[category] = category_counts.get(category, 0) + 1

            score = extract_correctness(result)
            if score is not None:
                scored_questions += 1
                score_sum += float(score)
                if float(score) >= 0.999:
                    binary_correct += 1

            toks = extract_tokens(result)
            for k in token_totals:
                token_totals[k] += toks[k]

    accuracy = binary_correct / scored_questions if scored_questions else None
    avg_score = score_sum / scored_questions if scored_questions else None

    return {
        "directory": str(directory),
        "num_sample_files": len(files),
        "sample_ids": sorted(set(sample_ids)),
        "total_questions": total_questions,
        "scored_questions": scored_questions,
        "binary_correct": binary_correct,
        "accuracy": accuracy,
        "avg_judge_score": avg_score,
        "tokens": token_totals,
        "category_counts": category_counts,
        "warnings": warnings,
    }


def fmt_pct(x: Optional[float]) -> str:
    if x is None:
        return "N/A"
    return f"{x * 100:.2f}%"


def fmt_int(x: int) -> str:
    return f"{x:,}"


def token_expr_for_offline(online_total: int, offline_total: int) -> str:
    return f"{fmt_int(online_total)} + {fmt_int(offline_total)} = {fmt_int(online_total + offline_total)}"


def write_markdown(path: Path, rows: List[Dict[str, str]], notes: List[str]) -> None:
    headers = ["Mode", "Sample Files", "Questions", "Scored", "Accuracy", "Avg Judge Score", "Input Tokens", "Output Tokens", "Total Tokens"]
    lines = []
    lines.append("# Three-Mode Statistics Table")
    lines.append("")
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        lines.append("| " + " | ".join(r[h] for h in headers) + " |")
    if notes:
        lines.append("")
        lines.append("## Notes")
        for note in notes:
            lines.append(f"- {note}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    headers = ["Mode", "Sample Files", "Questions", "Scored", "Accuracy", "Avg Judge Score", "Input Tokens", "Output Tokens", "Total Tokens"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Make a three-mode stats table from sample_*.json files without summary.json.")
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--online-dir", required=True, type=Path)
    parser.add_argument("--offline-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw = aggregate_mode(args.raw_dir)
    online = aggregate_mode(args.online_dir)
    offline = aggregate_mode(args.offline_dir)

    aggregates = {"raw": raw, "online": online, "offline": offline}

    rows: List[Dict[str, str]] = []
    for key, agg in aggregates.items():
        toks = agg["tokens"]
        if key == "offline":
            input_tok = token_expr_for_offline(online["tokens"]["input_tokens"], toks["input_tokens"])
            output_tok = token_expr_for_offline(online["tokens"]["output_tokens"], toks["output_tokens"])
            total_tok = token_expr_for_offline(online["tokens"]["total_tokens"], toks["total_tokens"])
        else:
            input_tok = fmt_int(toks["input_tokens"])
            output_tok = fmt_int(toks["output_tokens"])
            total_tok = fmt_int(toks["total_tokens"])

        rows.append({
            "Mode": MODE_LABELS[key],
            "Sample Files": str(agg["num_sample_files"]),
            "Questions": str(agg["total_questions"]),
            "Scored": str(agg["scored_questions"]),
            "Accuracy": fmt_pct(agg["accuracy"]),
            "Avg Judge Score": "N/A" if agg["avg_judge_score"] is None else f"{agg['avg_judge_score']:.4f}",
            "Input Tokens": input_tok,
            "Output Tokens": output_tok,
            "Total Tokens": total_tok,
        })

    notes = [
        "This table is computed directly from sample_*.json files; summary.json is not required.",
        "Accuracy counts judge scores of 1.0 as correct. Partially-correct scores contribute to Avg Judge Score but not binary Accuracy.",
        "For Offline-Updated Memory, token usage is displayed as Online-Only tokens + Offline-Updated evaluation tokens = combined total, as requested.",
        "The combined offline token expression does not include memory-construction tokens unless those tokens are present inside the sample_*.json files.",
    ]

    for key, agg in aggregates.items():
        for warning in agg["warnings"]:
            notes.append(f"{MODE_LABELS[key]} warning: {warning}")

    write_markdown(args.output_dir / "three_mode_stats_table.md", rows, notes)
    write_csv(args.output_dir / "three_mode_stats_table.csv", rows)
    (args.output_dir / "three_mode_stats_table.json").write_text(
        json.dumps({"rows": rows, "aggregates": aggregates, "notes": notes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Wrote: {args.output_dir / 'three_mode_stats_table.md'}")
    print(f"Wrote: {args.output_dir / 'three_mode_stats_table.csv'}")
    print(f"Wrote: {args.output_dir / 'three_mode_stats_table.json'}")


if __name__ == "__main__":
    main()
