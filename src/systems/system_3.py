"""
    System 3: Single Hop Naive RAG

    [question] --> [LLM] --> prediction.json
         |            ^
         ⌄            | (context)
    [VectorDB] -------|

"""
import toons

from concurrent.futures import ThreadPoolExecutor

from itertools import repeat
from typing import Any, Dict, List, Tuple

from chromadb import Collection
from src.vector_db import search_passages
from src.functions import split_batch

from src.mistral_3_3b import query_model
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

GpuWorker = Tuple[AutoTokenizer, Mistral3ForConditionalGeneration]


def _process_mini_batch(
    mini_batch: List[Dict[str, Any]],
    gpu_worker: GpuWorker,
    vectordb_collection: Collection,
) -> List[Dict[str, Any]]:
    
    tokenizer, model = gpu_worker
    results: List[Dict[str, Any]] = []

    for item in mini_batch:
        qid = item["id"]
        question = item["question"]

        # Retrieve context from Chroma using your search helper
        passages = search_passages(vectordb_collection, question)
        cleaned_passages = [
             {"title": p["title"], "document": p["document"]}
             for p in passages
             ]
        context_str = toons.dumps(cleaned_passages)

        prompt = (
            ""
            f"Question: {question}\n"
            f"Context: {context_str}\n"
            "Answer:"
        )

        predicted_answer = query_model(
            tokenizer=tokenizer,
            prompt=prompt,
            model=model,
            question=question,
        )

        results.append(
            {
                "id": qid,
                "predicted_answer": predicted_answer,
                "sp": [],
            }
        )

    return results  # Note: make sure you return `results`!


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

    joined_output: List[Dict[str, Any]] = [
        record
        for worker_list in worker_outputs
        for record in worker_list
    ]

    return joined_output
