import argparse
import json
from pathlib import Path
from src.config import VectorDBConfig, PathConfig
from src.vector_db import add_passage, get_vector_collection, search_passages


def extract_unique_passages(
    json_path: Path,
    max_examples: int | None = None,
) -> list[dict[str, str]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    seen_pairs: set[tuple[str, str]] = set()
    passages: list[dict[str, str]] = []
    items = data if max_examples is None else data[:max_examples]

    for item in items:
        context = item.get("context", [])
        if isinstance(context, dict):
            pairs = zip(context.get("title", []), context.get("sentences", []))
        else:
            pairs = context

        for title, sentences in pairs:
            if not title:
                continue
            text = " ".join(s.strip() for s in sentences if s.strip()).strip()
            if not text:
                continue

            pair_key = (title, text)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            passages.append(
                {
                    "id": f"wiki_{len(passages)}",
                    "title": title,
                    "text": text,
                }
            )

    return passages


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HotpotQA Vector DB")
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Optional cap on examples to index (default: all examples in train_file).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Re-index even if collection already contains passages.",
    )
    args = parser.parse_args()

    config_db = VectorDBConfig()
    config_path = PathConfig()

    collection = get_vector_collection(config_db)
    existing = collection.count()
    if existing > 0 and not args.rebuild:
        print(f"Collection '{config_db.collection_name}' already has {existing} passages. Use --rebuild to re-index.")
        return

    passages = extract_unique_passages(
        json_path=config_path.train_file,
        max_examples=args.max_examples,
    )

    added = add_passage(
        collection=collection,
        passages=passages,
        batch_size=config_db.batch_size,
    )
    print(f"Indexed {added} unique passages into {config_db.collection_name}")

    hits = search_passages(collection, query="The Nanny sitcom creator birth year", top_k=2)
    for i, hit in enumerate(hits, 1):
        print(f"{i}. [{hit['title']}] {hit['document'][:120]}...")


if __name__ == "__main__":
    main()