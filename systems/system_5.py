"""
System 5: Multi-Hop Prompted RAG (Dynamic + Chain-of-Thought)

Pipeline flow per question:
    [Question] --> [VectorDB] (initial search -> Context 0)
                       |
                       v
                    [ LLM ]  <-- Call 1: CoT gap analysis + up to 5 search queries
                    |     ^
  (Generated queries) |     | (deduplicated passages per query)
                    v     |
                [VectorDB]
                       |
                       v
                    [ LLM ]  <-- Call 2: 3-step CoT -> prediction.json
"""
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
import re
import threading
from typing import Any, Dict, List, Set, Tuple

from chromadb import Collection
import torch
import toons
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

from src.functions import split_batch, get_sp
from src.mistral_3_3b import query_model
from src.vector_db import search_passages

GpuWorker = Tuple[AutoTokenizer, Mistral3ForConditionalGeneration]

# Guard ChromaDB reads across worker threads
_DB_LOCK = threading.Lock()
_LOGGED_SAMPLE = False

FINAL_ANSWER_RE = re.compile(
    r"(?im)[\t *>-]*(?:final[\s_]+answer|answer)\s*\**\s*:\s*\**\s*(.+?)\s*$"
)


def extract_final_answer(text: str, prompt_format: str = "CoT") -> str:
    if not text:
        return ""

    matches = FINAL_ANSWER_RE.findall(text)
    if matches:
        answer = matches[-1].strip()
    else:
        # Handle 'final_answer:\n<answer>' when placed on the following line
        multiline = re.search(
            r"(?im)(?:final[\s_]+answer|answer)\s*\**\s*:\s*\**\s*\n+\s*(.+?)\s*$",
            text,
        )
        if multiline:
            answer = multiline.group(1).strip()
        elif prompt_format == "direct" or "step 1" not in text.lower():
            lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
            if not lines or len(lines[0]) > 150:
                return ""
            answer = re.sub(r"(?i)^answer\s*:\s*", "", lines[0])
        else:
            return ""  # CoT truncated before final_answer: avoid leaking reasoning steps

    answer = answer.strip("*\"'` ")
    return answer.rstrip(".").strip()


def _format_hits_context(
    hits: List[Dict[str, Any]],
    seen_titles: Set[str],
    max_hits: int = 3,
    max_doc_chars: int = 1200,
) -> str:
    trimmed = []
    for h in hits:
        title = h.get("title", "")
        if title and title not in seen_titles:
            seen_titles.add(title)
            doc = (h.get("document", "") or "")[:max_doc_chars]
            trimmed.append({"title": title, "document": doc})
            if len(trimmed) >= max_hits:
                break

    # Keep the top two hits if every passage was already seen in an earlier hop
    if not trimmed:
        trimmed = [
            {
                "title": h.get("title", ""),
                "document": (h.get("document", "") or "")[:max_doc_chars],
            }
            for h in hits[:2]
        ]

    return toons.dumps(trimmed)


def _parse_quoted_queries(
    raw_output: str,
    fallback_question: str,
    max_queries: int = 5,
) -> List[str]:
    parts = re.split(r"(?i)queries\s*:", raw_output, maxsplit=1)
    target_text = parts[-1] if len(parts) > 1 else raw_output

    matches = re.findall(r'["\u201c]([^"\u201c\u201d]+?)["\u201d]', target_text)

    seen_lower: Set[str] = {fallback_question.strip().lower()}
    queries: List[str] = []
    for q in matches:
        cleaned = q.strip()
        if cleaned and cleaned.lower() not in seen_lower:
            seen_lower.add(cleaned.lower())
            queries.append(cleaned)

    if queries:
        return queries[:max_queries]

    # Fallback if the model emitted unquoted lines instead of quoted strings
    lines = [
        re.sub(r"^[\s\-\*\d\.\)\]]+", "", line).strip().strip("\"'` ")
        for line in target_text.splitlines()
        if line.strip()
    ]
    lines = [line for line in lines if line and line.lower() not in seen_lower]
    return lines[:max_queries] if lines else [fallback_question]


def make_queries(
    tokenizer: AutoTokenizer,
    model: Mistral3ForConditionalGeneration,
    question: str,
    initial_context_str: str,
    max_queries: int = 5,
) -> Tuple[List[str], str]:
    prompt = (
        "### INSTRUCTIONS ###\n"
        "You are an expert Wikipedia research strategist solving multi-hop questions.\n"
        "Read the Question and the Initial Context below. Think step by step to identify "
        "what bridge entities, dates, or comparison facts are still missing.\n"
        "Use your own parametric knowledge to infer promising entity names or Wikipedia article "
        f"titles, and write between 1 and {max_queries} focused search queries (around {max_queries} "
        "when multiple angles are needed). Prioritise high-precision queries over vague ones.\n"
        "Follow the exact two-part output format shown in the example:\n"
        "1. Analysis: 1 to 2 short sentences explaining what is missing.\n"
        '2. Queries: consecutive double-quoted strings with no separators, e.g. "query 1""query 2""query 3"\n\n'
        "### EXAMPLE ###\n"
        "Question: Which magazine was started first, Arthur's Magazine or First for Women?\n"
        'Initial Context: [{"title": "Arthur\'s Magazine", "document": "Arthur\'s Magazine (1844-1846) was an American literary periodical published in Philadelphia."}]\n'
        "Analysis: The initial context gives the start year for Arthur's Magazine (1844), so we only need the founding year of First for Women.\n"
        'Queries: "First for Women magazine founded""First for Women publication history"\n\n'
        "### TASK ###\n"
        f'Question: """{question}"""\n'
        f'Initial Context:\n"""\n{initial_context_str}\n"""\n'
        "Analysis:"
    )

    raw_out = query_model(
        tokenizer=tokenizer,
        prompt=prompt,
        model=model,
        max_new_tokens=256,
        return_raw=True,
    ).strip()

    queries = _parse_quoted_queries(
        raw_out,
        fallback_question=question,
        max_queries=max_queries,
    )
    return queries, raw_out


def build_dynamic_history(
    initial_context_str: str,
    follow_up_hops: List[Dict[str, str]],
) -> str:
    sections = [f"Context 0 (Initial retrieval):\n{initial_context_str}"]
    for idx, hop in enumerate(follow_up_hops, start=1):
        sections.append(
            f"Query {idx}: {hop['query']}\n"
            f"Context {idx}:\n{hop['context_str']}"
        )
    return "\n\n".join(sections)


def get_final_answer(
    tokenizer: AutoTokenizer,
    model: Mistral3ForConditionalGeneration,
    question: str,
    initial_context_str: str,
    follow_up_hops: List[Dict[str, str]],
) -> Tuple[str, str]:
    global _LOGGED_SAMPLE

    history = build_dynamic_history(
        initial_context_str=initial_context_str,
        follow_up_hops=follow_up_hops,
    )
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
        f"Passages:\n{history}\n\n"
        f"Question: {question}"
    )

    raw_out = query_model(
        tokenizer=tokenizer,
        prompt=prompt,
        model=model,
        max_new_tokens=1024,
        return_raw=True,
    )

    predicted_answer = extract_final_answer(text=raw_out, prompt_format="CoT")

    if not _LOGGED_SAMPLE:
        _LOGGED_SAMPLE = True
        print(f"[System 5 debug] prompt_chars={len(prompt)} | extracted={predicted_answer!r}")
        print(f"[System 5 debug] raw_out:\n{raw_out}\n---")

    return predicted_answer, raw_out


def _process_mini_batch(
    mini_batch: List[Dict[str, Any]],
    gpu_worker: GpuWorker,
    vectordb_collection: Collection,
    max_queries: int = 5,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    tokenizer, model = gpu_worker
    if model.device.type == "cuda":
        torch.cuda.set_device(model.device)

    for item in mini_batch:
        qid = item.get("_id") or item["id"]
        question = item["question"]
        seen_titles: Set[str] = set()

        with _DB_LOCK:
            init_hits = search_passages(vectordb_collection, question) or []
        initial_context_str = _format_hits_context(init_hits, seen_titles, max_hits=3)

        queries_used, raw_query_output = make_queries(
            tokenizer=tokenizer,
            model=model,
            question=question,
            initial_context_str=initial_context_str,
            max_queries=max_queries,
        )

        follow_up_hops: List[Dict[str, str]] = []
        for q in queries_used:
            with _DB_LOCK:
                hits = search_passages(vectordb_collection, q) or []
            ctx = _format_hits_context(hits, seen_titles, max_hits=2)
            follow_up_hops.append({"query": q, "context_str": ctx})

        predicted_answer, raw_answer_output = get_final_answer(
            tokenizer=tokenizer,
            model=model,
            question=question,
            initial_context_str=initial_context_str,
            follow_up_hops=follow_up_hops,
        )
        

        results.append(
            {
                "id": qid,
                "predicted_answer": predicted_answer,
                "initial_query": question,
                "queries": queries_used,
                "raw_queries_output": raw_query_output,
                "raw_answer_output": raw_answer_output,
                "sp": list(seen_titles),
            }
        )

    return results


def run_system_5(
    batch: List[Dict[str, Any]],
    gpu_workers: List[GpuWorker],
    vectordb_collection: Collection,
    max_queries: int = 5,
) -> List[Dict[str, Any]]:
    if not gpu_workers:
        raise ValueError("gpu_workers cannot be empty")

    n_gpu_workers = len(gpu_workers)
    mini_batches = split_batch(batch=batch, n_mini_batches=n_gpu_workers)

    with ThreadPoolExecutor(max_workers=n_gpu_workers) as executor:
        worker_outputs = list(
            executor.map(
                _process_mini_batch,
                mini_batches,
                gpu_workers,
                repeat(vectordb_collection),
                repeat(max_queries),
            )
        )

    return [
        record
        for worker_list in worker_outputs
        if worker_list is not None
        for record in worker_list
    ]