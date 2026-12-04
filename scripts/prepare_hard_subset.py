from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

SOURCE = "hotpotqa/hotpot_qa"
REVISION = "1908d6a"  # Hugging Face dataset commit, 2025-08-11
ROOT = Path(__file__).resolve().parents[1]


def convert(sample: dict) -> dict:
    context = sample["context"]
    facts = sample["supporting_facts"]
    if len(context["title"]) != len(context["sentences"]):
        raise ValueError("Context titles and sentences have different lengths")
    if len(facts["title"]) != len(facts["sent_id"]):
        raise ValueError("Supporting-fact titles and IDs have different lengths")
    return {
        "_id": sample["id"],
        "question": sample["question"],
        "answer": sample["answer"],
        "type": sample["type"],
        "level": sample["level"],
        "context": [
            [title, sentences]
            for title, sentences in zip(context["title"], context["sentences"])
        ],
        "supporting_facts": [
            [title, sent_id]
            for title, sent_id in zip(facts["title"], facts["sent_id"])
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    from datasets import load_dataset

    print(f"Loading {SOURCE}, config=fullwiki, split=train, revision={args.revision}")
    train = load_dataset(SOURCE, "fullwiki", split="train", revision=args.revision)
    hard_indices = [i for i, row in enumerate(train) if row["level"] == "hard"]
    if len(hard_indices) < args.count:
        raise ValueError(f"Need {args.count} hard examples, got {len(hard_indices)}")

    rng = random.Random(args.seed)
    chosen_indices = sorted(rng.sample(hard_indices, args.count))
    selected = [convert(train[i]) for i in chosen_indices]
    assert all(s["level"] == "hard" for s in selected)
    assert len({s["_id"] for s in selected}) == len(selected)

    folder = ROOT / "data" / "splits"
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"local_train_hard_{args.count}_seed{args.seed}.json"
    metadata = folder / f"local_train_hard_{args.count}_seed{args.seed}.meta.json"

    if output.exists() or metadata.exists():
        raise FileExistsError("Hard subset already exists; files will not be overwritten")

    with output.open("w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)

    with metadata.open("w", encoding="utf-8") as f:
        json.dump({
            "source": SOURCE,
            "source_config": "fullwiki",
            "source_split": "train",
            "source_revision": args.revision,
            "filter": "level == 'hard'",
            "seed": args.seed,
            "count": len(selected),
            "train_count": len(train),
            "hard_train_count": len(hard_indices),
            "type_counts": dict(Counter(s["type"] for s in selected)),
            "question_ids": [s["_id"] for s in selected],
            "format": "HotpotQA original-style JSON converted from Hugging Face Parquet",
        }, f, ensure_ascii=False, indent=2)

    print("Saved:", output)
    print("Metadata:", metadata)
    print("Sampled:", len(selected), "of", len(hard_indices), "hard training questions")
    print("Type counts:", dict(Counter(s["type"] for s in selected)))


if __name__ == "__main__":
    main()
