"""Shared data, prompt and scoring functions for the HotpotQA baselines."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

from src.config import ROOT_DIRECTORY as ROOT

DIRECT_PROMPTS = {
    "minV1": "answers questions",
    "midV1": (
        "You are a precise factual question-answering system. "
        "Return only the shortest complete final answer, without explanation or Markdown. "
        "For yes/no questions, output exactly yes or no. "
        "For dates and numbers, include the detail requested by the question."
    ),
    "longV1": (
        "You are a factual question-answering system.\n"
        "Return only the concise, complete final answer.\n"
        "Do not include explanations, intermediate reasoning, citations,\n"
        "introductory phrases, or Markdown.\n"
        'For yes/no questions, return exactly "yes" or "no".\n'
        "Include all information needed to answer the question,\n"
        "such as the complete requested date or all requested names."
    ),
}
DEFAULT_DIRECT_PROMPT_VERSION = "minV1"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def extract_text(content):
    """Read the visible response text; skip provider-specific thinking chunks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        raise ValueError("Unsupported response content format; expected text or a chunk list")
    text_parts = []
    for chunk in content:
        # The API client can return chunks as dictionaries or objects.
        if isinstance(chunk, dict):
            kind = chunk.get("type")
            text = chunk.get("text")
        else:
            kind = getattr(chunk, "type", None)
            text = getattr(chunk, "text", None)
        if kind == "thinking":
            continue
        if kind != "text":
            raise ValueError("Unsupported response chunk type; expected text or thinking")
        if not isinstance(text, str):
            raise ValueError("A final-answer text chunk must contain a string")
        text_parts.append(text)
    return "".join(text_parts).strip()


def resolve_prompt(prompts, version, prompt_file=None):
    """Select fixed system text, without reading any evaluation examples."""
    if prompt_file is None:
        if version not in prompts:
            raise SystemExit(f"Unknown prompt version: {version}")
        return version, prompts[version], "builtin"
    path = (ROOT / prompt_file).resolve()
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise SystemExit(f"Cannot read UTF-8 prompt file: {path}: {exc}") from exc
    if not text.strip():
        raise SystemExit(f"Prompt file is empty: {path}")
    # Save a relative path when the prompt is inside the project.
    if path.is_relative_to(ROOT):
        source = path.relative_to(ROOT).as_posix()
    else:
        source = str(path)
    return "custom", text, source


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Replace the old file only after the new JSON is fully written.
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False)
    temporary.replace(path)


def sha256(path: Path) -> str:
    """Fingerprint a file so a resumed run uses the same dataset."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while True:
            chunk = file.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def evaluator():
    path = ROOT / "tools" / "hotpot_evaluate_v1.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing official evaluator: {path}\n"
            "Download it unchanged from https://github.com/hotpotqa/hotpot"
        )
    # Load the official scorer only when a run needs scores.
    spec = importlib.util.spec_from_file_location("hotpot_evaluator", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load official evaluator: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_samples(path: Path, limit: int):
    samples = read_json(path)
    if not isinstance(samples, list) or not samples:
        raise ValueError("HotpotQA data must be a nonempty JSON list")
    if limit < 1 or limit > len(samples):
        raise ValueError(f"--limit must be between 1 and {len(samples)}")
    # Check every ID before taking the first few questions.
    seen = set()
    for item in samples:
        if not isinstance(item, dict):
            raise ValueError("Each sample requires string _id/question/answer")
        for field in ("_id", "question", "answer"):
            if not isinstance(item.get(field), str):
                raise ValueError("Each sample requires string _id/question/answer")
        if item["_id"] in seen:
            raise ValueError(f"Duplicate question ID: {item['_id']}")
        seen.add(item["_id"])
    return samples[:limit], len(samples)


def summarize_answers(records, selected):
    """Calculate averages using only questions with saved answers."""
    completed = []
    for sample in selected:
        qid = sample["_id"]
        if qid in records:
            completed.append(records[qid])
    if not completed:
        return {"completed": 0, "planned": len(selected), "status": "PARTIAL"}
    count = len(completed)
    status = "PARTIAL"
    if count == len(selected):
        status = "COMPLETE"
    metrics = {
        "completed": count,
        "planned": len(selected),
        "status": status,
        "answer_f1": sum(record["f1"] for record in completed) / count,
        "answer_em": sum(record["em"] for record in completed) / count,
        "total_tokens_known": sum((record.get("tokens") or 0) for record in completed),
        "avg_latency_s": sum(record["latency_s"] for record in completed) / count,
        "empty": 0,
        "truncated": 0,
    }
    for record in completed:
        if not record["prediction"]:
            metrics["empty"] += 1
        if record.get("finish_reason") == "length":
            metrics["truncated"] += 1

    # Report scores for each question type that appears in this run.
    for kind in ("bridge", "comparison"):
        group = []
        for record in completed:
            if record.get("type") == kind:
                group.append(record)
        if group:
            metrics[kind] = {
                "n": len(group),
                "f1": sum(record["f1"] for record in group) / len(group),
                "em": sum(record["em"] for record in group) / len(group),
            }
    return metrics


def offline_review(path: Path):
    """Recalculate metrics from the old Colab question-keyed JSON file."""
    eval_module = evaluator()
    old = read_json(path)
    if not isinstance(old, dict):
        raise ValueError("Legacy result must be a question-id keyed JSON object")
    f1_scores, em_scores = [], []
    for item in old.values():
        prediction = (item["prediction"] or "").strip()
        f1_scores.append(eval_module.f1_score(prediction, item["gold"])[0])
        em_scores.append(float(eval_module.exact_match_score(prediction, item["gold"])))
    if not f1_scores:
        raise ValueError("No records in legacy results")
    print(f"Old records: {len(f1_scores)}")
    print(f"Answer F1: {100 * sum(f1_scores) / len(f1_scores):.2f}%")
    print(f"Answer EM: {100 * sum(em_scores) / len(em_scores):.2f}%")
