from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Add the project root when this file is run directly.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline_common import (
    DEFAULT_DIRECT_PROMPT_VERSION as DEFAULT_PROMPT_VERSION,
    DIRECT_PROMPTS as PROMPTS,
    evaluator,
    load_samples,
    offline_review,
    read_json,
    resolve_prompt,
    save_json,
    sha256,
    summarize_answers,
)
from src.config import ROOT_DIRECTORY as ROOT

# Preview and offline scoring also work without the API packages.
try:
    from dotenv import load_dotenv
    from openai import OpenAI
except ImportError:
    load_dotenv = None
    OpenAI = None


def run(args):
    prompt_version, prompt, prompt_source = resolve_prompt(PROMPTS, args.prompt_version, args.prompt_file)
    data_path = (ROOT / args.data).resolve()
    try:
        relative_data_path = data_path.relative_to(ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise SystemExit("--data must be inside the project directory for portable run config") from exc
    selected, size = load_samples(data_path, args.limit)
    print(f"Loaded {size} questions; selected first {len(selected)} in original order")
    print(f"First: {selected[0]['question']}")
    print("Mode: Direct LLM — question only (no context or gold answer)")
    print(f"Prompt version: {prompt_version} ({prompt_source})\n{prompt}")
    if not args.execute:
        print("Preview only. Add --execute to call the paid API.")
        return

    module = evaluator()
    if load_dotenv is None or OpenAI is None:
        raise SystemExit("Install dependencies: pip install openai python-dotenv ujson")
    load_dotenv(ROOT / ".env")
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("Set DEEPSEEK_API_KEY in .env (do not commit this file)")

    destination = ROOT / "results" / args.run_id
    config_path = destination / "config.json"
    cfg = {
        "method": "direct",
        "model": args.model,
        "prompt": prompt,
        "prompt_version": prompt_version,
        "prompt_source": prompt_source,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "thinking": "disabled",
        "temperature": 0,
        "max_tokens": 128,
        "dataset": relative_data_path,
        "dataset_sha256": sha256(data_path),
        "question_ids": [sample["_id"] for sample in selected],
    }
    if config_path.exists():
        stored = read_json(config_path)
        # Old runs already stored the exact prompt text. Allow their missing
        # metadata without changing the old file or weakening the text check.
        prompt_metadata = {"prompt_version", "prompt_source", "prompt_sha256"}
        comparable = {key: value for key, value in cfg.items()
                      if key not in prompt_metadata or key in stored}
        if stored != comparable:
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
                    {"role": "system", "content": prompt},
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
    metrics = summarize_answers(records, selected)
    save_json(destination / "metrics.json", metrics)
    print("\nSUMMARY (Answer metrics only)")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Saved to: {destination}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="HotpotQA local Direct LLM baseline")
    parser.add_argument("--data", default="data/splits/local_train_200.json")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--run-id", default="direct_smoke_v1")
    parser.add_argument("--execute", action="store_true", help="Actually call DeepSeek API")
    parser.add_argument("--review", type=Path, help="Offline recalculate a legacy Colab results JSON")
    prompt_options = parser.add_mutually_exclusive_group()
    prompt_options.add_argument("--prompt-version", "--prompt", choices=tuple(PROMPTS),
                                default=DEFAULT_PROMPT_VERSION, help="System prompt version (default: minV1)")
    prompt_options.add_argument("--prompt-file", type=Path,
                                help="Custom UTF-8 system prompt; relative paths use the project root")
    parser.add_argument("--list-prompts", action="store_true", help="Print built-in prompts and exit without API/data access")
    args = parser.parse_args(argv)
    if args.list_prompts:
        for version, text in PROMPTS.items():
            label = " (default)" if version == DEFAULT_PROMPT_VERSION else ""
            print(f"[{version}]{label}\n{text}\n")
    elif args.review:
        offline_review(args.review)
    else:
        run(args)


if __name__ == "__main__":
    main()
