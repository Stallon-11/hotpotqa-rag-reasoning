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
API_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MODEL = "mistral-small-latest" #you can change model to ministral-14b-2512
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
    """Resolve local CLI modes and reject unsupported known-model combinations."""
    if requested == "omit":
        return None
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
        kind = chunk.get("type") if isinstance(chunk, dict) else getattr(chunk, "type", None)
        if kind == "thinking":
            continue
        if kind != "text":
            raise ValueError("Unsupported response chunk type; expected text or thinking")
        text = chunk.get("text") if isinstance(chunk, dict) else getattr(chunk, "text", None)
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
    source = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
    return "custom", text, source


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
    print(f"Reasoning effort: {reasoning_effort if reasoning_effort is not None else 'parameter omitted'}")
    print(f"Max output tokens: {args.max_tokens}")
    if reasoning_effort not in (None, "none") and args.max_tokens == 128:
        print("Reasoning also uses output tokens; the 128-token budget may leave no final answer. "
              "Set --max-tokens explicitly and use the same budget for both compared runs.")
    print("Mode: Direct LLM — question only (no context or gold answer)")
    print(f"Prompt version: {prompt_version} ({prompt_source})\n{prompt}")
    if not args.execute:
        print("Preview only. Add --execute to call the paid Mistral API.")
        return

    module = evaluator()
    try:
        from dotenv import load_dotenv
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit("Install dependencies: pip install openai python-dotenv ujson") from exc
    load_dotenv(ROOT / ".env")
    key = os.getenv("MISTRAL_API_KEY")
    if not key:
        raise SystemExit("Set MISTRAL_API_KEY in .env (do not commit this file)")

    destination = ROOT / "results" / args.run_id
    config_path = destination / "config.json"
    cfg = {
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
    if config_path.exists():
        stored = read_json(config_path)
        # Old runs already stored the exact prompt text. Allow their missing
        # metadata without changing the old file or weakening the text check.
        prompt_metadata = {"prompt_version", "prompt_source", "prompt_sha256"}
        present_metadata = prompt_metadata.intersection(stored)
        if present_metadata and present_metadata != prompt_metadata:
            raise SystemExit("Existing run has incomplete prompt metadata. Choose a new --run-id.")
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
    request_options = {}
    if reasoning_effort is not None:
        request_options["extra_body"] = {"reasoning_effort": reasoning_effort}
    client = OpenAI(api_key=key, base_url=API_BASE_URL, timeout=120, max_retries=4)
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
