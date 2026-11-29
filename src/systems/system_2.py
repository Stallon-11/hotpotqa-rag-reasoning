"""
    System 2: Open-Book LLM (Basic RAG)

    [question] --> [LLM] --> prediction.json
                     ^
    [context ] ------|

"""

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Tuple

import toons
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

from src.functions import split_batch
from src.mistral_3_3b import query_model

GpuWorker = Tuple[AutoTokenizer, Mistral3ForConditionalGeneration]


def _process_mini_batch(
    mini_batch: List[Dict[str, Any]],
    gpu_worker: GpuWorker,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    tokenizer, model = gpu_worker

    for item in mini_batch:
        qid = item.get("_id") or item["id"]
        question = item["question"]
        context = item.get("context", "")

        context_str = toons.dumps(context)
        prompt = f"Question: {question}\nContext: {context_str}\nAnswer:"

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


def run_system_2(
    batch: List[Dict[str, Any]],
    gpu_workers: List[GpuWorker],
) -> List[Dict[str, Any]]:
    if not gpu_workers:
        raise ValueError("gpu_workers must not be empty")

    n_gpu_workers = len(gpu_workers)
    mini_batches = split_batch(batch=batch, n_mini_batches=n_gpu_workers)

    with ThreadPoolExecutor(max_workers=n_gpu_workers) as executor:
        worker_outputs = list(
            executor.map(_process_mini_batch, mini_batches, gpu_workers)
        )

    joined_output: List[Dict[str, Any]] = [
        record
        for worker_list in worker_outputs
        if worker_list is not None
        for record in worker_list
    ]

    return joined_output