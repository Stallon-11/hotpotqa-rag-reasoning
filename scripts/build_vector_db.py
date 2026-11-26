import json
from pathlib import Path
from src.config import VectorDBConfig, PathConfig
from src.vector_db import add_passage, get_vector_collection, search_passages

def extract_unique_passages(
    json_path: Path,
    max_examples: int = 500
) -> list[dict[str, str]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    seen_titles: set[str] = set()
    passages: list[dict[str, str]] = []

    for item in data[:max_examples]:
        context = item.get("context", {})
        titles = context.get("title", [])
        sentences_list = context.get("sentences", [])

        for title, sentences in  zip(titles, sentences_list):
            if not title or title in seen_titles:
                continue
            seen_titles.add(title)
            text = " ".join(s.strip() for s in sentences if s.strip()).strip()
            if text:
                passages.append(
                    {
                        "id": f"wiki_{len(passages)}",
                        "title": title,
                        "text": text
                        }
                )

    return passages


def main()-> None:
    config_db = VectorDBConfig()
    config_path = PathConfig()

    collection = get_vector_collection(config_db)

    passages = extract_unique_passages(
        json_path=config_path.train_file,
        max_examples=500
    )

    added = add_passage(collection=collection, passages=passages, batch_size=config_db.batch_size)
    print(f"Indexed {added} unique passages into {config_db.collection_name}")

    # TEST
    hits = search_passages(collection, query="The Nanny sitcom creator birth year", top_k=2)
    for i, hit in enumerate(hits, 1):
        print(f"{i}. [{hit['title']}] {hit['document'][:120]}...")


if __name__ == "__main__":
    main()