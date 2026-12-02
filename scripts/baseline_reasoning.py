"""Generate structured reasoning with a prompt, then score the final answer."""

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
    evaluator,
    extract_text,
    load_samples,
    offline_review,
    positive_int,
    read_json,
    resolve_prompt,
    save_json,
    sha256,
)
from src.baseline_reasoning import (
    DEFAULT_PROMPT_VERSION,
    PARSER_VERSION,
    PROMPTS,
    check_reasoning_steps,
    parse_reasoning,
    summarize_reasoning,
)
from src.config import ROOT_DIRECTORY as ROOT

# Preview and offline scoring also work without the API packages.
try:
    from dotenv import load_dotenv
    from openai import OpenAI
except ImportError:
    load_dotenv = None
    OpenAI = None

API_BASE_URL = "https://api.mistral.ai/v1"
# Change this default or pass --model on the command line.
DEFAULT_MODEL = "mistral-small-latest"


def run(args):
    # 1. Read the settings and questions. Preview stops before any API call.
    prompt_version, prompt, prompt_source = resolve_prompt(PROMPTS, args.prompt_version, args.prompt_file)
    data_path = (ROOT / args.data).resolve()
    try:
        relative_data_path = data_path.relative_to(ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise SystemExit("--data must be inside the project directory for portable run config") from exc
    selected, size = load_samples(data_path, args.limit)
    print(f"Loaded {size} questions; selected first {len(selected)} in original order")
    print(f"First: {selected[0]['question']}")
    print(f"Model: {args.model}")
    print(f"Max output tokens: {args.max_tokens}")
    print("Mode: Prompt-based structured reasoning (question only)")
    print(f"Prompt version: {prompt_version} ({prompt_source})\n{prompt}")
    if not args.execute:
        print("Preview only. Add --execute to call the paid Mistral API.")
        return

    # 2. Set up the API client and save the experiment settings.
    scorer = evaluator()
    if load_dotenv is None or OpenAI is None:
        raise SystemExit("Install dependencies: pip install openai python-dotenv ujson")
    load_dotenv(ROOT / ".env")
    key = os.getenv("MISTRAL_API_KEY")
    if not key:
        raise SystemExit("Set MISTRAL_API_KEY in .env (do not commit this file)")

    destination = ROOT / "results" / args.run_id
    config_path = destination / "config.json"
    config = {
        "method": "structured_reasoning",
        "output_format": "steps_final_v1",
        "provider": "mistral",
        "base_url": API_BASE_URL,
        "model": args.model,
        "prompt": prompt,
        "prompt_version": prompt_version,
        "prompt_source": prompt_source,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "dataset": relative_data_path,
        "dataset_sha256": sha256(data_path),
        "question_ids": [sample["_id"] for sample in selected],
    }
    if config_path.exists():
        stored = read_json(config_path)
        if stored != config:
            raise SystemExit("Existing run has different configuration. Choose a new --run-id.")
    else:
        if destination.exists() and any(destination.iterdir()):
            raise SystemExit("Run directory is not empty. Choose another --run-id.")
        save_json(config_path, config)
    records_path = destination / "records.json"
    records = {}
    if records_path.exists():
        records = read_json(records_path)
    # Do not mix scores produced by different parsing rules in one experiment.
    for record in records.values():
        if record.get("parser_version") != PARSER_VERSION:
            raise SystemExit(
                "Saved records use an older parser. Re-score the saved raw responses "
                "offline before resuming this run."
            )
    client = OpenAI(api_key=key, base_url=API_BASE_URL, timeout=120, max_retries=4)
    # 3. Ask each unfinished question, score the answer, and save progress.
    run_failed = False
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
                max_tokens=args.max_tokens,
            )
            raw_response = extract_text(response.choices[0].message.content)
        except Exception as exc:
            run_failed = True
            message = str(exc).replace(key, "[REDACTED]")
            print(f"Request/response error on {qid}: {type(exc).__name__}: {message}")
            if records:
                print("Completed answers are saved. Fix the error and rerun with the same --run-id to resume.")
            else:
                print("No answers were completed. Fix the error and rerun with the same --run-id.")
            break
        reasoning, prediction, parse_error = parse_reasoning(raw_response)
        reasoning_warning = check_reasoning_steps(reasoning)
        finish_reason = response.choices[0].finish_reason
        if finish_reason == "length":
            prediction = ""
            parse_error = "truncated_response"
        # Invalid output remains in the experiment as an empty, zero-score answer.
        if parse_error:
            print(f"[{index}/{len(selected)}] Output error: {parse_error}")
        f1 = scorer.f1_score(prediction, sample["answer"])[0]
        em = int(scorer.exact_match_score(prediction, sample["answer"]))
        tokens = None
        if response.usage:
            tokens = response.usage.total_tokens
        records[qid] = {
            "question": sample["question"],
            "gold": sample["answer"],
            "reasoning": reasoning,
            "raw_response": raw_response,
            "prediction": prediction,
            "parse_error": parse_error,
            "reasoning_warning": reasoning_warning,
            "parser_version": PARSER_VERSION,
            "type": sample.get("type"),
            "f1": f1,
            "em": em,
            "tokens": tokens,
            "latency_s": round(time.perf_counter() - start, 4),
            "finish_reason": finish_reason,
            "model_returned": response.model,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        save_json(records_path, records)
        print(f"[{index}/{len(selected)}] F1={f1:.2f} | {prediction[:80]}")

    # 4. Save official-format predictions and the overall answer scores.
    # This baseline predicts answers only, so supporting-fact scores do not apply.
    predictions = {"answer": {}, "sp": {}}
    for qid in config["question_ids"]:
        if qid in records:
            predictions["answer"][qid] = records[qid]["prediction"]
            predictions["sp"][qid] = []
    save_json(destination / "predictions.json", predictions)
    metrics = summarize_reasoning(records, selected)
    save_json(destination / "metrics.json", metrics)
    print("\nSUMMARY (Answer metrics only)")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Saved to: {destination}")
    if run_failed:
        raise SystemExit(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description="HotpotQA prompt-based structured reasoning")
    parser.add_argument("--data", default="data/splits/local_train_200.json")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=positive_int, default=1024,
                        help="Output budget for steps and final answer (default: 1024)")
    parser.add_argument("--run-id", default="mistral_reasoning_smoke_v1")
    parser.add_argument("--execute", action="store_true", help="Actually call the paid Mistral API")
    parser.add_argument("--review", type=Path, help="Offline recalculate a legacy Colab results JSON")
    prompt_options = parser.add_mutually_exclusive_group()
    prompt_options.add_argument("--prompt-version", "--prompt", choices=tuple(PROMPTS),
                                default=None, help="System prompt version (default: cotV1)")
    prompt_options.add_argument("--prompt-file", type=Path,
                                help="Custom UTF-8 prompt; must request Step 1/2/3 and Final answer labels")
    parser.add_argument("--list-prompts", action="store_true", help="Print built-in prompts and exit without API/data access")
    args = parser.parse_args(argv)
    if args.prompt_version is None:
        args.prompt_version = DEFAULT_PROMPT_VERSION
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
