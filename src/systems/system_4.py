"""
    System 4: Multi-Hop prompted RAG

    [question] --> [ LLM ] --> prediction.json
                    |  ^
(Generated-queries) |  | (context)
                    ⌄  |
                [VectorDB]

"""
import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from typing import Any, Dict, List, Set, Tuple

import torch
import toons
from chromadb import Collection
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

from src.functions import split_batch
from src.mistral_3_3b import query_model
from src.vector_db import search_passages

GpuWorker = Tuple[AutoTokenizer, Mistral3ForConditionalGeneration]
_DB_LOCK = threading.Lock()


def build_hop_history(hops: List[Dict[str, str]]) -> str:
    if not hops:
        return "None yet."

    parts = []
    for i, hop in enumerate(hops, start=1):
        parts.append(
            f"Hop {i} Query: {hop['query']}\n"
            f"Hop {i} Context:\n{hop['context_str']}"
        )
    return "\n\n".join(parts)


def make_query(
    tokenizer: AutoTokenizer,
    model: Mistral3ForConditionalGeneration,
    question: str,
    hops: List[Dict[str, str]],
    step: int,
    total_steps: int,
) -> str:
    history = build_hop_history(hops)
    prompt = (
        "Write one short, focused search query for a Wikipedia vector database "
        "to help answer the question below. Return only the search query with no "
        "extra notes, quotes, or numbering. Use what you have found so far to "
        "look for the next entity or detail needed.\n\n"
        f"Question: {question}\n"
        f"Hop: {step}/{total_steps}\n"
        f"Prior steps:\n{history}\n\n"
        "Query:"
    )

    out = query_model(
        tokenizer=tokenizer,
        prompt=prompt,
        model=model,
        max_new_tokens=24,
    ).strip()

    line = next((l.strip() for l in out.splitlines() if l.strip()), "")
    cleaned = line.strip("\"'` ")
    return cleaned if cleaned else question


def get_final_answer(
    tokenizer: AutoTokenizer,
    model: Mistral3ForConditionalGeneration,
    question: str,
    hops: List[Dict[str, str]],
) -> str:
    history = build_hop_history(hops)
    prompt = (
        "Answer the question using the retrieved passages below. "
        "Give only the final answer (a short name, date, yes/no, or brief phrase). "
        "Do not write full sentences or explanations.\n\n"
        f"Question: {question}\n\n"
        f"Passages:\n{history}\n\n"
        "Answer:"
    )

    ans = query_model(
        tokenizer=tokenizer,
        prompt=prompt,
        model=model,
        max_new_tokens=32,
    ).strip()

    return ans.splitlines()[0].strip() if ans else ""


def run_mini_batch(
    mini_batch: List[Dict[str, Any]],
    gpu_worker: GpuWorker,
    vectordb_collection: Collection,
    n_hops: int,
) -> List[Dict[str, Any]]:
    if n_hops < 2:
        raise ValueError("n_hops must be at least 2")

    tokenizer, model = gpu_worker
    if model.device.type == "cuda":
        torch.cuda.set_device(model.device)

    out_rows: List[Dict[str, Any]] = []
    query_steps = n_hops - 1

    for row in mini_batch:
        qid = row.get("_id") or row["id"]
        question = row["question"]

        hops: List[Dict[str, str]] = []
        queries_used: List[str] = []
        seen_titles: Set[str] = set()

        for step in range(1, n_hops):
            q = make_query(
                tokenizer=tokenizer,
                model=model,
                question=question,
                hops=hops,
                step=step,
                total_steps=query_steps,
            )
            with _DB_LOCK:
                hits = search_passages(vectordb_collection, q) or []

            trimmed = []
            for h in hits:
                title = h.get("title", "")
                if title and title not in seen_titles:
                    seen_titles.add(title)
                    trimmed.append({"title": title, "document": h.get("document", "")})

            # Fallback if all top hits were already seen
            if not trimmed:
                trimmed = [
                    {"title": h.get("title", ""), "document": h.get("document", "")}
                    for h in hits[:2]
                ]

            ctx = toons.dumps(trimmed)
            queries_used.append(q)
            hops.append({"query": q, "context_str": ctx})

        pred = get_final_answer(
            tokenizer=tokenizer,
            model=model,
            question=question,
            hops=hops,
        )

        out_rows.append(
            {
                "id": qid,
                "predicted_answer": pred,
                "queries": queries_used,
                "sp": [],
            }
        )

    return out_rows


def run_system_4(
    batch: List[Dict[str, Any]],
    gpu_workers: List[GpuWorker],
    vectordb_collection: Collection,
    n_hops: int = 3,
) -> List[Dict[str, Any]]:
    if not gpu_workers:
        raise ValueError("gpu_workers cannot be empty")

    n_workers = len(gpu_workers)
    mini_batches = split_batch(batch=batch, n_mini_batches=n_workers)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        worker_results = list(
            pool.map(
                run_mini_batch,
                mini_batches,
                gpu_workers,
                repeat(vectordb_collection),
                repeat(n_hops),
            )
        )

    return [item for group in worker_results for item in group]