import chromadb
from chromadb import Collection
from chromadb.utils import embedding_functions
from typing import Any

from src.config import VectorDBConfig


def get_vector_collection(config: VectorDBConfig) -> Collection:
    """_summary_

    Args:
        config (VectorDBConfig): _description_
    """

    config.db_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(config.db_path))

    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=config.embedding_model
    )

    collection = client.get_or_create_collection(
        name=config.collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )

    return collection

def add_passage(
        collection: Any,
        passages: list[dict[str,str]],
        batch_size: int = 500
) -> int:
    """_summary_

    Args:
        collection (Any): _description_
        passages (list[dict[str,str]]): _description_
        batch_size (int, optional): _description_. Defaults to 500.

    Returns:
        int: _description_
    """    
    total_added = 0

    for start in range(0, len(passages), batch_size):
        batch = passages[start : start + batch_size]
        ids, documents, metadatas = [], [], []

        for item in batch:
            ids.append(str(item["id"]))
            documents.append(f"{item['title']}: {item['text']}")
            metadatas.append({"title": str(item["title"])})

        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        total_added += len(batch)

    return total_added

def search_passages(
        collection: Any,
        query: str,
        top_k: int = 3
) -> list[dict[str, Any]]:
    """_summary_

    Args:
        collection (Any): _description_
        query (str): _description_
        top_k (int, optional): _description_. Defaults to 3.

    Returns:
        list[dict[str, Any]]: _description_
    """
    results = collection.query(query_texts=[query], n_results=top_k)

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    matches = []

    for doc, meta, dist in zip(docs, metas, distances):
        matches.append(
            {
                "title": meta.get("title", "") if meta else "",
                "document": doc,
                "distance": dist
            }
        )

    return matches    
    