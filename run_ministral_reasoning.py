"""Run the group's local Ministral checkpoint with the HotpotQA project prompts."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import baseline_reasoning as baseline


def make_messages(prompt, question, passages=None):
    user_text = question
    # Put the retrieved passages before the question when they are available.
    if passages is not None:
        if not isinstance(passages, list) or not passages or not all(
            isinstance(p, str) and p.strip() for p in passages
        ):
            raise ValueError("Each selected question needs a nonempty list of retrieved passages.")
        user_text = "Retrieved passages:\n" + "\n\n".join(passages) + "\n\nQuestion: " + question
    return [{"role": "system", "content": prompt}, {"role": "user", "content": user_text}]


def load_generator(folder, precision):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not (folder / "config.json").is_file():
        raise SystemExit(f"Point --model-dir at the extracted folder containing config.json: {folder}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Select the Python environment with the CUDA build of PyTorch.")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("This runner needs a CUDA GPU that supports BF16 computation.")
    options = {}
    # NF4 stores the model weights in 4 bits to use less GPU memory.
    if precision == "nf4":
        from transformers import BitsAndBytesConfig

        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    tokenizer = processor.tokenizer
    template = processor.chat_template or tokenizer.chat_template
    model = AutoModelForImageTextToText.from_pretrained(
        folder, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}, **options
    ).eval()

    @torch.inference_mode()
    def generate(messages, budget):
        # Use the chat template to mark where the model's reply should start.
        ids = tokenizer.apply_chat_template(
            messages, chat_template=template, tokenize=True,
            add_generation_prompt=True, return_dict=False,
        )
        inputs = torch.tensor([ids], device="cuda:0")
        sequence = model.generate(
            input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
            max_new_tokens=budget, pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )[0]
        # The output starts with the input tokens. Decode only the new tokens.
        completion = sequence[len(ids):].tolist()
        hit_limit = len(completion) >= budget and completion[-1] != tokenizer.eos_token_id
        text = tokenizer.decode(completion, skip_special_tokens=True).strip()
        return text, "length" if hit_limit else "stop", len(ids) + len(completion)

    return generate


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model-dir", type=Path, required=True, help="Extracted folder with config.json")
    cli.add_argument("--precision", choices=("nf4", "bf16"), default="nf4")
    cli.add_argument("--data", type=Path, default=Path("data/splits/local_train_hard_200_seed2026.json"))
    cli.add_argument("--limit", type=baseline.positive_int, default=1)
    cli.add_argument("--prompt-file", type=Path, default=Path("prompts/reasoning_midV1.txt"))
    cli.add_argument("--passages", type=Path, help="Retrieved evidence JSON: {question_id: [passage, ...]}")
    cli.add_argument("--max-tokens", type=baseline.positive_int, default=256)
    cli.add_argument("--execute", action="store_true", help="Load the local weights and score answers")
    args = cli.parse_args()

    root = baseline.ROOT
    _, prompt, source = baseline.resolve_prompt(prompt_file=args.prompt_file)
    dataset = root / args.data
    selected, _ = baseline.load_samples(dataset, args.limit)
    evidence = None
    # With a passages file, ask the model to answer from the supplied evidence.
    if args.passages:
        evidence = baseline.read_json(root / args.passages)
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
    scorer = baseline.evaluator()
    generate = load_generator(folder, args.precision)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%fZ")
    destination = root / "results" / f"local_ministral_{args.precision}_{timestamp}"
    destination.mkdir(parents=True, exist_ok=False)
    print(f"Saving to {destination}", flush=True)
    # Save the settings and file hashes so this run can be checked later.
    config = {
        "model_dir": str(folder), "precision": args.precision, "do_sample": False,
        "prompt": prompt, "prompt_source": source, "max_tokens": args.max_tokens,
        "dataset": str(args.data), "dataset_sha256": baseline.sha256(dataset),
        "question_ids": [s["_id"] for s in selected], "parser_version": baseline.PARSER_VERSION,
        "passages": str(args.passages) if args.passages else None,
        "passages_sha256": baseline.sha256(root / args.passages) if args.passages else None,
    }
    baseline.save_json(destination / "config.json", config)
    records = {}
    predictions = {"answer": {}, "sp": {}}
    for sample, messages in zip(selected, requests):
        start = time.perf_counter()
        raw, finish, tokens = generate(messages, args.max_tokens)
        latency = time.perf_counter() - start
        reasoning, prediction, error = baseline.parse_reasoning(raw)
        # Score an unfinished reply as an empty answer.
        if finish == "length":
            prediction, error = "", "truncated_response"
        qid, gold = sample["_id"], sample["answer"]
        records[qid] = {
            "question": sample["question"], "type": sample.get("type"), "gold": gold,
            "raw_response": raw, "reasoning": reasoning, "prediction": prediction,
            "parse_error": error, "reasoning_warning": baseline.check_reasoning_steps(reasoning),
            "parser_version": baseline.PARSER_VERSION, "finish_reason": finish,
            "f1": scorer.f1_score(prediction, gold)[0], "em": int(scorer.exact_match_score(prediction, gold)),
            "tokens": tokens, "latency_s": round(latency, 4),
        }
        predictions["answer"][qid] = prediction
        predictions["sp"][qid] = []
        # Save after each question so completed answers are kept if the run stops.
        baseline.save_json(destination / "records.json", records)
        baseline.save_json(destination / "predictions.json", predictions)
        baseline.save_json(destination / "metrics.json", baseline.summarize(records, selected))
        print(f"[{len(records)}/{len(selected)}] {raw}\nScore: EM={records[qid]['em']}, "
              f"F1={records[qid]['f1']:.3f}, parse_error={error}", flush=True)


if __name__ == "__main__":
    main()
