"""Run a question-only Mistral baseline and score the saved answers."""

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
    extract_text,
    load_samples,
    offline_review,
    positive_int,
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

API_BASE_URL = "https://api.mistral.ai/v1"
# Change this default or pass --model on the command line.
DEFAULT_MODEL = "mistral-small-latest"
SMALL_MEDIUM_REASONING_MODELS = {
    "mistral-small-2603", "mistral-small-latest",
    "mistral-medium-3-5", "mistral-medium-3", "mistral-medium-latest",
}
LARGE_REASONING_MODELS = {"mistral-large-4", "mistral-large-4-0", "mistral-large-latest"}


def resolve_reasoning_effort(model, requested="auto"):
    """Choose a reasoning setting supported by the selected model."""
    if requested == "omit":
        return None
    # Auto picks the lowest setting we know for this model.
    if requested == "auto":
        if model in SMALL_MEDIUM_REASONING_MODELS:
            return "none"
        if model in LARGE_REASONING_MODELS:
            return "low"
        return None
    if model.startswith("ministral-"):
        raise SystemExit(
            f"{model} does not support the reasoning_effort parameter. "
            "Use --reasoning-effort omit (or auto). For a none/high comparison, "
            "use a supported model such as mistral-small-2603."
        )
    supported = None
    if model in SMALL_MEDIUM_REASONING_MODELS:
        supported = {"none", "high"}
    elif model in LARGE_REASONING_MODELS:
        supported = {"low", "medium", "high"}
    if supported is not None and requested not in supported:
        raise SystemExit(
            f"{model} supports reasoning effort {', '.join(sorted(supported))}; "
            f"it does not support {requested}. Use a supported value, auto, or omit."
        )
    return requested


def run(args):
    # 1. Read the settings and questions. Preview stops before any API call.
    reasoning_effort = resolve_reasoning_effort(args.model, args.reasoning_effort)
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
    if reasoning_effort is None:
        print("Reasoning effort: parameter omitted")
    else:
        print(f"Reasoning effort: {reasoning_effort}")
    print(f"Max output tokens: {args.max_tokens}")
    if reasoning_effort not in (None, "none") and args.max_tokens == 128:
        print("Reasoning also uses output tokens; the 128-token budget may leave no final answer. "
              "Set --max-tokens explicitly and use the same budget for both compared runs.")
    print("Mode: Direct LLM — question only (no context or gold answer)")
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
        "method": "direct",
        "provider": "mistral",
        "base_url": API_BASE_URL,
        "model": args.model,
        "prompt": prompt,
        "prompt_version": prompt_version,
        "prompt_source": prompt_source,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "reasoning_effort": reasoning_effort,
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "dataset": relative_data_path,
        "dataset_sha256": sha256(data_path),
        "question_ids": [sample["_id"] for sample in selected],
    }
    # Resume only when the saved settings match this run.
    if config_path.exists():
        stored = read_json(config_path)
        # Older runs have the prompt text but may lack the three fields below.
        prompt_metadata = {"prompt_version", "prompt_source", "prompt_sha256"}
        present_metadata = prompt_metadata.intersection(stored)
        if present_metadata and present_metadata != prompt_metadata:
            raise SystemExit("Existing run has incomplete prompt metadata. Choose a new --run-id.")
        comparable = {}
        for name, value in config.items():
            if name in prompt_metadata and name not in stored:
                continue
            comparable[name] = value
        if stored != comparable:
            raise SystemExit("Existing run has different configuration. Choose a new --run-id.")
    else:
        if destination.exists() and any(destination.iterdir()):
            raise SystemExit("Run directory is not empty. Choose another --run-id.")
        save_json(config_path, config)
    records_path = destination / "records.json"
    records = {}
    if records_path.exists():
        records = read_json(records_path)
    request_options = {}
    if reasoning_effort is not None:
        request_options["extra_body"] = {"reasoning_effort": reasoning_effort}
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
                **request_options,
            )
            prediction = extract_text(response.choices[0].message.content)
        except Exception as exc:
            run_failed = True
            message = str(exc).replace(key, "[REDACTED]")
            print(f"Request/response error on {qid}: {type(exc).__name__}: {message}")
            if records:
                print("Completed answers are saved. Fix the error and rerun with the same --run-id to resume.")
            else:
                print("No answers were completed. Fix the error and rerun with the same --run-id.")
            break
        # Compare the answer with the gold answer using the HotpotQA scorer.
        f1 = scorer.f1_score(prediction, sample["answer"])[0]
        em = int(scorer.exact_match_score(prediction, sample["answer"]))
        tokens = None
        if response.usage:
            tokens = response.usage.total_tokens
        records[qid] = {
            "question": sample["question"],
            "gold": sample["answer"],
            "prediction": prediction,
            "type": sample.get("type"),
            "f1": f1,
            "em": em,
            "tokens": tokens,
            "latency_s": round(time.perf_counter() - start, 4),
            "finish_reason": response.choices[0].finish_reason,
            "model_returned": response.model,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        # Save after each answer so an interrupted run can continue here.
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
    metrics = summarize_answers(records, selected)
    save_json(destination / "metrics.json", metrics)
    print("\nSUMMARY (Answer metrics only)")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Saved to: {destination}")
    if run_failed:
        raise SystemExit(1)


def main(argv=None):
    parser = argparse.ArgumentParser(description="HotpotQA Mistral API Direct LLM baseline")
    parser.add_argument("--data", default="data/splits/local_train_200.json")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--reasoning-effort", "--reasoning_effort",
                        choices=("auto", "omit", "none", "low", "medium", "high"), default="auto",
                        help="Reasoning setting: auto selects a model-compatible default; omit sends no parameter")
    parser.add_argument("--max-tokens", type=positive_int, default=128,
                        help="Output token budget (default: 128); use the same budget for compared runs")
    parser.add_argument("--run-id", default="mistral_direct_smoke_v1")
    parser.add_argument("--execute", action="store_true", help="Actually call the paid Mistral API")
    parser.add_argument("--review", type=Path, help="Offline recalculate a legacy Colab results JSON")
    # Choose either a built-in prompt or a text file.
    prompt_options = parser.add_mutually_exclusive_group()
    prompt_options.add_argument("--prompt-version", "--prompt", choices=tuple(PROMPTS),
                                default=None, help="System prompt version (default: minV1)")
    prompt_options.add_argument("--prompt-file", type=Path,
                                help="Custom UTF-8 system prompt; relative paths use the project root")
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
