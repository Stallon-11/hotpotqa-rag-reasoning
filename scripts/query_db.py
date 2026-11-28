import json
from pathlib import Path
from src.config import PathConfig, VectorDBConfig
from src.vector_db import get_vector_collection, search_passages

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    db_cfg = VectorDBConfig()
    path_cfg = PathConfig()

    collection = get_vector_collection(db_cfg)
    print(f"Total items in '{db_cfg.collection_name}': {collection.count()}")

    # 1. Test a few manual queries
    test_queries = [
        "musical comedy musical lessons growing up",
        "British television actress roles",
        "film director awards academy",
    ]

    for q in test_queries:
        print(f"\nQuery: {q!r}")
        hits = search_passages(collection, query=q, top_k=3)
        print(hits)
        print("\n")
        for rank, hit in enumerate(hits, 1):
            print(f"  {rank}. [{hit['title']}] (distance={hit['distance']:.4f})")
            print(f"     {hit['document'][:160]}...")

    # 2. Test using real questions from your training subset (never Dev for tuning)
    train_subset = PROJECT_ROOT / "dataset" / "hotpot_train_subset.json"
    if train_subset.exists():
        with open(train_subset, "r", encoding="utf-8") as f:
            rows = json.load(f)

        print("\n--- Testing real questions from hotpot_train_subset.json ---")
        for row in rows[:3]:
            q = row["question"]
            gold_titles = row.get("supporting_facts", {}).get("title", [])
            hits = search_passages(collection, query=q, top_k=3)
            retrieved_titles = [h["title"] for h in hits]

            print(f"\nQ: {q}")
            print(f"Expected supporting titles: {gold_titles}")
            print(f"Retrieved top-3 titles:     {retrieved_titles}")


if __name__ == "__main__":
    main()