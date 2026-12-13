"""Run the group's local Ministral checkpoint with the HotpotQA project prompts."""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Add the project root when this file is run directly.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline_common import (
    evaluator,
    load_samples,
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
from src.config import ROOT_DIRECTORY
from src.ministral_generation import load_generator, make_messages


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model-dir", type=Path, required=True, help="Extracted folder with config.json")
    cli.add_argument("--precision", choices=("nf4", "bf16"), default="nf4")
    cli.add_argument("--data", type=Path, default=Path("data/splits/local_train_hard_200_seed2026.json"))
    cli.add_argument("--limit", type=positive_int, default=1)
    cli.add_argument("--prompt-file", type=Path, default=Path("prompts/reasoning_midV1.txt"))
    cli.add_argument("--passages", type=Path, help="Retrieved evidence JSON: {question_id: [passage, ...]}")
    cli.add_argument("--max-tokens", type=positive_int, default=256)
    cli.add_argument("--execute", action="store_true", help="Load the local weights and score answers")
    args = cli.parse_args()

    _, prompt, source = resolve_prompt(PROMPTS, DEFAULT_PROMPT_VERSION, args.prompt_file)
    dataset = ROOT_DIRECTORY / args.data
    selected, _ = load_samples(dataset, args.limit)
    evidence = None
    # With a passages file, ask the model to answer from the supplied evidence.
    if args.passages:
        evidence = read_json(ROOT_DIRECTORY / args.passages)
        if not isinstance(evidence, dict):
            raise SystemExit("--passages must map question IDs to lists of retrieved passages.")
        prompt = prompt.replace("Answer the question using your own knowledge.", "")
        prompt = "Answer from the retrieved passages. If the evidence is insufficient, say so.\n" + prompt.lstrip()
    requests = []
    for sample in selected:
        qid = sample["_id"]
        if evidence is not None and qid not in evidence:
            raise SystemExit(f"No retrieved passages for question {qid}.")
        passages = evidence[qid] if evidence is not None else None
        if evidence is not None and passages is None:
            raise SystemExit(f"Expected a list of retrieved passages for question {qid}.")
        requests.append(make_messages(prompt, sample["question"], passages))
    # Show the first request before loading the model.
    print(json.dumps(requests[0], indent=2, ensure_ascii=False))
    if not args.execute:
        print("Preview only. Add --execute to run the local model.")
        return

    folder = args.model_dir.expanduser().resolve()
    scorer = evaluator()
    generate = load_generator(folder, args.precision)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    destination = ROOT_DIRECTORY / "results" / f"local_ministral_{args.precision}_{timestamp}"
    destination.mkdir(parents=True, exist_ok=False)
    print(f"Saving to {destination}", flush=True)
    # Save the settings and file hashes so this run can be checked later.
    config = {
        "model_dir": str(folder), "precision": args.precision, "do_sample": False,
        "prompt": prompt, "prompt_source": source, "max_tokens": args.max_tokens,
        "dataset": str(args.data), "dataset_sha256": sha256(dataset),
        "question_ids": [s["_id"] for s in selected], "parser_version": PARSER_VERSION,
        "passages": str(args.passages) if args.passages else None,
        "passages_sha256": sha256(ROOT_DIRECTORY / args.passages) if args.passages else None,
    }
    save_json(destination / "config.json", config)
    records = {}
    predictions = {"answer": {}, "sp": {}}
    for sample, messages in zip(selected, requests):
        start = time.perf_counter()
        raw, finish, tokens = generate(messages, args.max_tokens)
        latency = time.perf_counter() - start
        reasoning, prediction, error = parse_reasoning(raw)
        # Score an unfinished reply as an empty answer.
        if finish == "length":
            prediction, error = "", "truncated_response"
        qid, gold = sample["_id"], sample["answer"]
        records[qid] = {
            "question": sample["question"], "type": sample.get("type"), "gold": gold,
            "raw_response": raw, "reasoning": reasoning, "prediction": prediction,
            "parse_error": error, "reasoning_warning": check_reasoning_steps(reasoning),
            "parser_version": PARSER_VERSION, "finish_reason": finish,
            "f1": scorer.f1_score(prediction, gold)[0], "em": int(scorer.exact_match_score(prediction, gold)),
            "tokens": tokens, "latency_s": round(latency, 4),
        }
        predictions["answer"][qid] = prediction
        predictions["sp"][qid] = []
        # Save after each question so completed answers are kept if the run stops.
        save_json(destination / "records.json", records)
        save_json(destination / "predictions.json", predictions)
        save_json(destination / "metrics.json", summarize_reasoning(records, selected))
        print(f"[{len(records)}/{len(selected)}] {raw}\nScore: EM={records[qid]['em']}, "
              f"F1={records[qid]['f1']:.3f}, parse_error={error}", flush=True)


if __name__ == "__main__":
    main()
