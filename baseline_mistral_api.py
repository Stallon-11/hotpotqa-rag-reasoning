"""Run a question-only Mistral baseline and score the saved answers."""

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

# Preview and offline scoring also work without the API packages.
try:
    from dotenv import load_dotenv
    from openai import OpenAI
except ImportError:
    load_dotenv = None
    OpenAI = None

ROOT = Path(__file__).resolve().parent
API_BASE_URL = "https://api.mistral.ai/v1"
# Change this default or pass --model on the command line.
DEFAULT_MODEL = "mistral-small-latest"
SMALL_MEDIUM_REASONING_MODELS = {
    "mistral-small-2603", "mistral-small-latest",
    "mistral-medium-3-5", "mistral-medium-3", "mistral-medium-latest",
}
LARGE_REASONING_MODELS = {"mistral-large-4", "mistral-large-4-0", "mistral-large-latest"}
PROMPTS = {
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
DEFAULT_PROMPT_VERSION = "minV1"
PROMPT = PROMPTS[DEFAULT_PROMPT_VERSION]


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


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def extract_answer(content):
    """Return only final answer text, excluding all thinking chunks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        raise ValueError("Unsupported response content format; expected text or a chunk list")
    answer_parts = []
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
        answer_parts.append(text)
    return "".join(answer_parts).strip()


def resolve_prompt(version=DEFAULT_PROMPT_VERSION, prompt_file=None):
    """Select fixed system text, without reading any evaluation examples."""
    if prompt_file is None:
        if version not in PROMPTS:
            raise SystemExit(f"Unknown prompt version: {version}")
        return version, PROMPTS[version], "builtin"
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
    # Load the scorer only when we need to score answers.
    from tools import hotpot_evaluate_v1

    return hotpot_evaluate_v1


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


def summarize(records, selected):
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


def run(args):
    # 1. Read the settings and questions. Preview stops before any API call.
    reasoning_effort = resolve_reasoning_effort(args.model, args.reasoning_effort)
    prompt_version, prompt, prompt_source = resolve_prompt(args.prompt_version, args.prompt_file)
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
            prediction = extract_answer(response.choices[0].message.content)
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
    metrics = summarize(records, selected)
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
