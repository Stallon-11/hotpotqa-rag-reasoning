"""
    System 1: Closed-Book LLM (No RAG)

    [question] --> [LLM] --> prediction.json

"""
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Tuple

import torch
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
    if model.device.type == "cuda":
        torch.cuda.set_device(model.device)

    for item in mini_batch:
        qid = item.get("_id") or item["id"]
        question = item["question"]

        prompt = (
            "Answer the question concisely using your internal knowledge. "
            "Give only the final answer (a short name, date, yes/no, or brief phrase) "
            "with no extra explanation.\n\n"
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


def run_system_1(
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

    return [
        record
        for worker_list in worker_outputs
        if worker_list is not None
        for record in worker_list
    ]