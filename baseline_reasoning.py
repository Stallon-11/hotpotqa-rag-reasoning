"""Generate structured reasoning with a prompt, then score the final answer."""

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
PROMPTS = {
    "cotV1": (
        "Answer the question using your own knowledge. Think step by step.\n"
        "Write a short explanation with these labels in this order:\n"
        "Step 1: Break the question into the facts or subquestions needed.\n"
        "Step 2: State the relevant facts and connect them or compare the entities.\n"
        "Step 3: Check that the conclusion answers the original question.\n"
        "Final answer: Give only the shortest complete answer.\n"
        "Replace the instructions after each label with your response.\n"
        "Keep each step to one or two short sentences. If a fact is uncertain, say so.\n"
        "Put each label and its text on a separate line. Use each label exactly once.\n"
        "Do not use Markdown or write anything after the Final answer line.\n"
        "For yes/no questions, the final answer must be exactly yes or no.\n"
        "For dates, numbers, or names, include all details requested by the question."
    ),
}
DEFAULT_PROMPT_VERSION = "cotV1"
PARSER_VERSION = "steps_final_v3"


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


def parse_reasoning(text):
    """Accept an answer on the label's line or on the next nonempty line."""
    lines = []
    for line in text.splitlines():
        if line.strip():
            lines.append(line.strip())

    final_label = "Final answer:"
    final_index = None
    for index, line in enumerate(lines):
        if line.startswith(final_label):
            if final_index is not None:
                return text, "", "multiple_final_answers"
            final_index = index
    if final_index is None:
        return text, "", "missing_final_answer"

    reasoning = "\n".join(lines[:final_index])
    prediction = lines[final_index][len(final_label):].strip()
    following = lines[final_index + 1:]
    if prediction:
        if following:
            return reasoning, "", "extra_text_after_final_answer"
    elif len(following) == 1:
        prediction = following[0]
    elif len(following) > 1:
        return reasoning, "", "extra_text_after_final_answer"
    if not prediction:
        return reasoning, "", "empty_final_answer"

    return reasoning, prediction, None


def check_reasoning_steps(reasoning):
    """Report step-format problems without changing the final answer or its score."""
    next_step = 1
    for line in reasoning.splitlines():
        line = line.strip()
        if line.startswith("Step "):
            label = f"Step {next_step}:"
            if next_step > 3 or not line.startswith(label):
                return "invalid_step_order"
            if not line[len(label):].strip():
                return "empty_step"
            next_step += 1
    if next_step != 4:
        return "missing_steps"

    return None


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
    # Import only when scoring is needed; preview mode needs no extra packages.
    from tools import hotpot_evaluate_v1

    return hotpot_evaluate_v1


def load_samples(path: Path, limit: int):
    samples = read_json(path)
    if not isinstance(samples, list) or not samples:
        raise ValueError("HotpotQA data must be a nonempty JSON list")
    if limit < 1 or limit > len(samples):
        raise ValueError(f"--limit must be between 1 and {len(samples)}")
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
        return {"completed": 0, "planned": len(selected), "status": "PARTIAL",
                "parse_errors": 0, "reasoning_warnings": 0,
                "parser_version": PARSER_VERSION}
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
        "parse_errors": 0,
        "reasoning_warnings": 0,
        "parser_version": PARSER_VERSION,
    }
    for record in completed:
        if not record["prediction"]:
            metrics["empty"] += 1
        if record.get("finish_reason") == "length":
            metrics["truncated"] += 1
        if record.get("parse_error"):
            metrics["parse_errors"] += 1
        if record.get("reasoning_warning"):
            metrics["reasoning_warnings"] += 1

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
    metrics = summarize(records, selected)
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
