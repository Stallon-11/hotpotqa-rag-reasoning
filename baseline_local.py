from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPT = (
    "You are a precise factual question-answering system. "
    "Return only the shortest complete final answer, without explanation or Markdown. "
    "For yes/no questions, output exactly yes or no. "
    "For dates and numbers, include the detail requested by the question."
)


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False)
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluator():
    path = ROOT / "tools" / "hotpot_evaluate_v1.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing official evaluator: {path}\n"
            "Download it unchanged from https://github.com/hotpotqa/hotpot"
        )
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
    seen = set()
    for item in samples:
        if not isinstance(item, dict) or not all(
            isinstance(item.get(k), str) for k in ("_id", "question", "answer")
        ):
            raise ValueError("Each sample requires string _id/question/answer")
        if item["_id"] in seen:
            raise ValueError(f"Duplicate question ID: {item['_id']}")
        seen.add(item["_id"])
    return samples[:limit], len(samples)


def summarize(records: dict, selected: list[dict]):
    completed = [records[s["_id"]] for s in selected if s["_id"] in records]
    if not completed:
        return {"completed": 0, "planned": len(selected), "status": "PARTIAL"}
    n = len(completed)
    metrics = {
        "completed": n,
        "planned": len(selected),
        "status": "COMPLETE" if n == len(selected) else "PARTIAL",
        "answer_f1": sum(r["f1"] for r in completed) / n,
        "answer_em": sum(r["em"] for r in completed) / n,
        "total_tokens_known": sum((r.get("tokens") or 0) for r in completed),
        "avg_latency_s": sum(r["latency_s"] for r in completed) / n,
        "empty": sum(not r["prediction"] for r in completed),
        "truncated": sum(r.get("finish_reason") == "length" for r in completed),
    }
    for kind in ("bridge", "comparison"):
        group = [r for r in completed if r.get("type") == kind]
        if group:
            metrics[kind] = {
                "n": len(group),
                "f1": sum(r["f1"] for r in group) / len(group),
                "em": sum(r["em"] for r in group) / len(group),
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


def run(args):
    data_path = (ROOT / args.data).resolve()
    try:
        relative_data_path = data_path.relative_to(ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise SystemExit("--data must be inside the project directory for portable run config") from exc
    selected, size = load_samples(data_path, args.limit)
    print(f"Loaded {size} questions; selected first {len(selected)} in original order")
    print(f"First: {selected[0]['question']}")
    print("Mode: Direct LLM — question only (no context or gold answer)")
    if not args.execute:
        print("Preview only. Add --execute to call the paid API.")
        return

    module = evaluator()
    try:
        from dotenv import load_dotenv
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit("Install dependencies: pip install openai python-dotenv ujson") from exc
    load_dotenv(ROOT / ".env")
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("Set DEEPSEEK_API_KEY in .env (do not commit this file)")

    destination = ROOT / "results" / args.run_id
    config_path = destination / "config.json"
    cfg = {
        "method": "direct",
        "model": args.model,
        "prompt": PROMPT,
        "thinking": "disabled",
        "temperature": 0,
        "max_tokens": 128,
        "dataset": relative_data_path,
        "dataset_sha256": sha256(data_path),
        "question_ids": [sample["_id"] for sample in selected],
    }
    if config_path.exists():
        if read_json(config_path) != cfg:
            raise SystemExit("Existing run has different configuration. Choose a new --run-id.")
    else:
        if destination.exists() and any(destination.iterdir()):
            raise SystemExit("Run directory is not empty. Choose another --run-id.")
        save_json(config_path, cfg)
    records_path = destination / "records.json"
    records = read_json(records_path) if records_path.exists() else {}
    client = OpenAI(api_key=key, base_url="https://api.deepseek.com", timeout=120, max_retries=4)
    for index, sample in enumerate(selected, 1):
        qid = sample["_id"]
        if qid in records:
            continue
        start = time.perf_counter()
        try:
            response = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": sample["question"]},
                ],
                temperature=0,
                max_tokens=128,
                extra_body={"thinking": {"type": "disabled"}},
            )
        except Exception as exc:
            print(f"API error on {qid}: {type(exc).__name__}: {exc}")
            print("Saved previous answers; rerun with the same --run-id to resume.")
            break
        prediction = (response.choices[0].message.content or "").strip()
        f1, _, _ = module.f1_score(prediction, sample["answer"])
        em = int(module.exact_match_score(prediction, sample["answer"]))
        records[qid] = {
            "question": sample["question"],
            "gold": sample["answer"],
            "prediction": prediction,
            "type": sample.get("type"),
            "f1": f1,
            "em": em,
            "tokens": response.usage.total_tokens if response.usage else None,
            "latency_s": round(time.perf_counter() - start, 4),
            "finish_reason": response.choices[0].finish_reason,
            "model_returned": response.model,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        save_json(records_path, records)
        print(f"[{index}/{len(selected)}] F1={f1:.2f} | {prediction[:80]}")

    # Answer predictions are official-format. We are NOT predicting support facts.
    # Empty sp values mean the official SP/Joint metrics are inapplicable to this baseline.
    predictions = {
        "answer": {qid: records[qid]["prediction"] for qid in cfg["question_ids"] if qid in records},
        "sp": {qid: [] for qid in cfg["question_ids"] if qid in records},
    }
    save_json(destination / "predictions.json", predictions)
    metrics = summarize(records, selected)
    save_json(destination / "metrics.json", metrics)
    print("\nSUMMARY (Answer metrics only)")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Saved to: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HotpotQA local Direct LLM baseline")
    parser.add_argument("--data", default="data/splits/local_train_200.json")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--run-id", default="direct_smoke_v1")
    parser.add_argument("--execute", action="store_true", help="Actually call DeepSeek API")
    parser.add_argument("--review", type=Path, help="Offline recalculate a legacy Colab results JSON")
    args = parser.parse_args()
    if args.review:
        offline_review(args.review)
    else:
        run(args)
