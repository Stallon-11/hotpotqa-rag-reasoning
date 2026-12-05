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
import re
import torch
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration
from itertools import repeat
from src.functions import split_batch, get_sp
from src.mistral_3_3b import query_model
from src.rag import Context_Filter

GpuWorker = Tuple[AutoTokenizer, Mistral3ForConditionalGeneration]



FINAL_ANSWER_RE = re.compile(
    r"(?im)^[\t *>-]*final_answer\s*:\s*(.+?)\s*$"
)
def extract_final_answer(text: str) -> str | None:
    if not text:
        return None

    matches = FINAL_ANSWER_RE.findall(text)
    if not matches:
        return None

    answer = matches[-1].strip()

    # Strip surrounding quotes if the model wrapped the answer in "..." or '...'
    if len(answer) >= 2 and answer[0] == answer[-1] and answer[0] in ('"', "'"):
        answer = answer[1:-1].strip()

    answer = answer.rstrip(".")
    return answer.strip() or None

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
    context_filter: Context_Filter,
    prompt_format: str,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    tokenizer, model = gpu_worker
    if model.device.type == "cuda":
        torch.cuda.set_device(model.device)

    for item in mini_batch:
        qid = item.get("_id") or item["id"]
        question = item["question"]

        context = context_filter.retrieve_passages(question=question, context=item.get("context", []))

        if not isinstance(context, list) or any(
            not isinstance(entry, (list, tuple)) or len(entry) != 2
            for entry in context
        ):
            print(
                f"[DEBUG] qid={qid} raw_ctx_type={type(item.get('context'))} "
                f"filtered_type={type(context)} filtered_val={context!r}",
                flush=True,
            )
        
        context_str = _format_openbook_context(context)

        if prompt_format == "CoT":
            max_new_tokens = 512
            prompt = (
                "Answer the question using the passages below and your own knowledge.\n"
                "Think step by step and write a short explanation with these labels in order:\n"
                "Step 1: Break the question into the facts or subquestions needed.\n"
                "Step 2: State the relevant facts from the passages and connect/compare entities.\n"
                "Step 3: Check that the conclusion answers the original question.\n"
                "final_answer: <shortest complete answer>\n"
                "Rules:\n"
                "- Put each label and its text on a separate line.\n"
                "- Keep each step to 1-2 short sentences; say if a fact is uncertain.\n"
                "- Do not use Markdown or write anything after final_answer.\n"
                "- For yes/no questions, output strictly yes or no.\n\n"
                f"Passages:\n{context_str}\n\n"
                f"Question: {question}"
            )
        else:
            max_new_tokens = 32
            prompt = (
                "Answer the question using only the passages below. Some passages are distractors. "
                "Give only the final answer (a short name, date, yes/no, or brief phrase) "
                "with no extra explanation.\n\n"
                f"Passages:\n{context_str}\n\n"
                f"Question: {question}\n"
                "Answer:"
            )
        

        predicted_raw_answer = query_model(
            tokenizer=tokenizer,
            prompt=prompt,
            model=model,
            max_new_tokens=max_new_tokens,
            return_raw=True
        )

        predicted_answer = extract_final_answer(predicted_raw_answer)
        sp = get_sp(context=context)

        results.append(
            {
                "id": qid,
                "predicted_answer": predicted_answer,
                "sp": sp if sp else [],
                # for future debugging
                "context": context,
                "raw_output": predicted_raw_answer
            }
        )

    return results


def run_system_6(
    batch: List[Dict[str, Any]],
    gpu_workers: List[GpuWorker],
    context_filter: Context_Filter,
    prompt_format: str = "direct"
) -> List[Dict[str, Any]]:
    if not gpu_workers:
        raise ValueError("gpu_workers must not be empty")

    n_gpu_workers = len(gpu_workers)
    mini_batches = split_batch(batch=batch, n_mini_batches=n_gpu_workers)

    with ThreadPoolExecutor(max_workers=n_gpu_workers) as executor:
        worker_outputs = list(
            executor.map(_process_mini_batch, mini_batches, gpu_workers, repeat(context_filter), repeat(prompt_format))
        )

    return [
        record
        for worker_list in worker_outputs
        if worker_list is not None
        for record in worker_list
    ]