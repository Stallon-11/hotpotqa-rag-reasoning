"""
    System 6: Open-Book LLM (Basic RAG)

        |---------------------------------|
        |                                 ∨
    [question] --> [Context Filter] --> [LLM] --> prediction.json
                          ^
    [context ] -----------|

"""
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration
from itertools import repeat
from src.functions import split_batch
from src.mistral_3_3b import query_model
from src.rag import Context_Filter

GpuWorker = Tuple[AutoTokenizer, Mistral3ForConditionalGeneration]


def _format_openbook_context(context: Any) -> str:
    if isinstance(context, dict):
        pairs = zip(context.get("title", []), context.get("sentences", []))
    elif isinstance(context, list):
        pairs = context
    else:
        return str(context)

    blocks = []
    for title, sentences in pairs:
        text = " ".join(s.strip() for s in sentences if s.strip())
        blocks.append(f"[{title}] {text}")
    return "\n\n".join(blocks)


def _process_mini_batch(
    mini_batch: List[Dict[str, Any]],
    gpu_worker: GpuWorker,
    context_filter: Context_Filter
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    tokenizer, model = gpu_worker
    if model.device.type == "cuda":
        torch.cuda.set_device(model.device)

    for item in mini_batch:
        qid = item.get("_id") or item["id"]
        question = item["question"]

        context = context_filter.retrieve_passages(question=question, context=item.get("context", []))
        context_str = _format_openbook_context(context)

        prompt = (
            "Answer the question using only the passages below. Some passages are distractors. "
            "Give only the final answer (a short name, date, yes/no, or brief phrase) "
            "with no extra explanation.\n\n"
            f"Passages:\n{context_str}\n\n"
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


def run_system_6(
    batch: List[Dict[str, Any]],
    gpu_workers: List[GpuWorker],
    context_filter: Context_Filter
) -> List[Dict[str, Any]]:
    if not gpu_workers:
        raise ValueError("gpu_workers must not be empty")

    n_gpu_workers = len(gpu_workers)
    mini_batches = split_batch(batch=batch, n_mini_batches=n_gpu_workers)

    with ThreadPoolExecutor(max_workers=n_gpu_workers) as executor:
        worker_outputs = list(
            executor.map(_process_mini_batch, mini_batches, gpu_workers, repeat(context_filter))
        )

    return [
        record
        for worker_list in worker_outputs
        if worker_list is not None
        for record in worker_list
    ]