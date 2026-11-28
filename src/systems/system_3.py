"""
    System 3: Single Hop Naive RAG

    [question] --> [LLM] --> prediction.json
         |            ^
         ⌄            | (context)
    [VectorDB] -------|

"""
import toons
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Tuple
from src.functions import split_batch
from src.mistral_3_3b import query_model
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

def _process_mini_batch(mini_batch: List[Dict[str, Any]], gpu_worker: Tuple[AutoTokenizer, Mistral3ForConditionalGeneration]):
    
    results: List[Dict[str, Any]] = []

    for item in mini_batch:
        # Get the question
        qid = item["id"]
        question = item["question"]
        context = item["context"]

        context_str = toons.dumps(context)

        prompt = (
                ""
                f"Question: {question}\n"
                f"Context: {context}\n"
                "Answer:"
            )

        tokenizer, model = gpu_worker
        predicted_answer = query_model(
            tokenizer=tokenizer,
            prompt=prompt,
            model=model,
            question=question
        )

        result = {
            "id": qid,
            "predicted_answer": predicted_answer,
            "sp": [],    
        }
        results.append(result)



def run_system_3(batch: List[Dict[str, Any]], gpu_workers: List[Tuple[AutoTokenizer, Mistral3ForConditionalGeneration]] ) -> List[Dict[str, Any]]:

    if not gpu_workers:
        raise ValueError("gpu_workers must not be empty")

    # Split batch into mini-Batches - for parallel gpus
    n_gpu_workers = len(gpu_workers)
    mini_batches = split_batch(batch=batch, n_mini_batches=n_gpu_workers)

    with ThreadPoolExecutor(max_workers=n_gpu_workers) as executor:
        worker_outputs = list(
            executor.map(_process_mini_batch, mini_batches, gpu_workers)
        )

    joined_output: List[Dict[str, Any]] = [
        record
        for worker_list in worker_outputs
        for record in worker_list
    ]

    return joined_output
