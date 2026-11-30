"""
    System 3: Single Hop Naive RAG

    [question] --> [LLM] --> prediction.json
         |            ^
         ⌄            | (context)
    [VectorDB] -------|

"""

import threading
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from typing import Any, Dict, List, Tuple

import torch
import toons
from chromadb import Collection
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

from src.functions import split_batch
from src.mistral_3_3b import query_model
from src.vector_db import search_passages

GpuWorker = Tuple[AutoTokenizer, Mistral3ForConditionalGeneration]
_DB_LOCK = threading.Lock()


def _process_mini_batch(
    mini_batch: List[Dict[str, Any]],
    gpu_worker: GpuWorker,
    vectordb_collection: Collection,
) -> List[Dict[str, Any]]:
    tokenizer, model = gpu_worker
    if model.device.type == "cuda":
        torch.cuda.set_device(model.device)
    results: List[Dict[str, Any]] = []

    for item in mini_batch:
        qid = item.get("_id") or item["id"]
        question = item["question"]

        with _DB_LOCK:
            passages = search_passages(vectordb_collection, question) or []

        cleaned_passages = [
            {
                "title": p.get("title", ""),
                "document": p.get("document", ""),
            }
            for p in passages
        ]
        context_str = toons.dumps(cleaned_passages)

        prompt = (
            "Answer the question using only the context below. "
            "Give a short, direct answer (a name, date, yes/no, or brief phrase) "
            "with no extra explanation.\n\n"
            f"Context: {context_str}\n"
            f"Question: {question}\n"
            "Answer:"
        )

        predicted_answer = query_model(
            tokenizer=tokenizer,
            prompt=prompt,
            model=model,
        )

        results.append(
            {
                "id": qid,
                "predicted_answer": predicted_answer,
                "sp": [],
            }
        )

    return results


def run_system_3(
    batch: List[Dict[str, Any]],
    gpu_workers: List[GpuWorker],
    vectordb_collection: Collection,
) -> List[Dict[str, Any]]:
    if not gpu_workers:
        raise ValueError("gpu_workers must not be empty")

    n_gpu_workers = len(gpu_workers)
    mini_batches = split_batch(batch=batch, n_mini_batches=n_gpu_workers)

    with ThreadPoolExecutor(max_workers=n_gpu_workers) as executor:
        worker_outputs = list(
            executor.map(
                _process_mini_batch,
                mini_batches,
                gpu_workers,
                repeat(vectordb_collection),
            )
        )

    return [
        record
        for worker_list in worker_outputs
        if worker_list is not None
        for record in worker_list
    ]