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
                    [ LLM ]  <-- Call 2: 3-step CoT + self-verification -> Final Answer
"""
import re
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

# Guard ChromaDB queries across worker threads to avoid concurrent read issues
_DB_LOCK = threading.Lock()


def _format_hits_context(
    hits: List[Dict[str, Any]],
    seen_titles: Set[str],
) -> str:
    """Serialise unseen passages into TOON format to avoid repeating pages across hops."""
    trimmed = []
    for h in hits:
        title = h.get("title", "")
        if title and title not in seen_titles:
            seen_titles.add(title)
            trimmed.append({"title": title, "document": h.get("document", "")})

    # If every hit was already retrieved in an earlier step, keep the top two so context is not empty
    if not trimmed:
        trimmed = [
            {"title": h.get("title", ""), "document": h.get("document", "")}
            for h in hits[:2]
        ]

    return toons.dumps(trimmed)


def _parse_quoted_queries(
    raw_output: str,
    fallback_question: str,
    max_queries: int = 5,
) -> List[str]:
    """Extract double-quoted queries emitted after the 'Queries:' marker."""
    # Slice after 'Queries:' so quoted entity names inside the CoT analysis are ignored
    if "Queries:" in raw_output:
        target_text = raw_output.rsplit("Queries:", 1)[-1]
    else:
        target_text = raw_output

    matches = re.findall(r'["\u201c]([^"\u201c\u201d]+?)["\u201d]', target_text)

    # Skip duplicates and avoid re-running the exact original question
    seen_lower: Set[str] = {fallback_question.strip().lower()}
    queries: List[str] = []
    for q in matches:
        cleaned = q.strip()
        if cleaned and cleaned.lower() not in seen_lower:
            seen_lower.add(cleaned.lower())
            queries.append(cleaned)

    if queries:
        return queries[:max_queries]

    # Fallback if the model listed queries line by line without double quotes
    lines = [
        re.sub(r"^[\s\-\*\d\.\)\]]+", "", line).strip().strip("\"'` ")
        for line in target_text.splitlines()
        if line.strip()
    ]
    lines = [line for line in lines if line and line.lower() not in seen_lower]
    return lines[:max_queries] if lines else [fallback_question]


def _extract_final_answer(raw_output: str) -> str:
    """Pull the final answer span from the CoT output so reasoning text is not scored."""
    if not raw_output:
        return ""

    match = re.search(r"Final Answer:\s*(.+)", raw_output, flags=re.IGNORECASE)
    if match:
        ans = match.group(1).splitlines()[0].strip()
    else:
        # Fallback if the model skipped the label and gave a direct short response
        lines = [line.strip() for line in raw_output.splitlines() if line.strip()]
        ans = re.sub(
            r"^(Step\s*\d+|Reasoning|Verification|Answer)\s*:\s*",
            "",
            lines[-1],
            flags=re.IGNORECASE,
        ).strip()

    return ans.strip("\"'` ").rstrip(".")


def make_queries(
    tokenizer: AutoTokenizer,
    model: Mistral3ForConditionalGeneration,
    question: str,
    initial_context_str: str,
    max_queries: int = 5,
) -> Tuple[List[str], str]:
    """LLM Call 1: Analyse missing evidence via CoT and generate targeted follow-up queries."""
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

    # Pass return_raw=True so the full CoT analysis and 'Queries:' line stay intact for parsing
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
    question: str,
    initial_context_str: str,
    follow_up_hops: List[Dict[str, str]],
) -> str:
    """Assemble the chronological trail of question, initial context, and follow-up searches."""
    sections = [
        f'Question: """{question}"""',
        f'Context 0 (Initial Question Retrieval):\n"""\n{initial_context_str}\n"""',
    ]
    for idx, hop in enumerate(follow_up_hops, start=1):
        sections.append(f"Query {idx}: {hop['query']}")
        sections.append(f'Context {idx}:\n"""\n{hop["context_str"]}\n"""')
    return "\n\n".join(sections)


def get_final_answer(
    tokenizer: AutoTokenizer,
    model: Mistral3ForConditionalGeneration,
    question: str,
    initial_context_str: str,
    follow_up_hops: List[Dict[str, str]],
) -> Tuple[str, str]:
    """LLM Call 2: Synthesise all retrieved passages with 3-step CoT and self-verification."""
    history = build_dynamic_history(
        question=question,
        initial_context_str=initial_context_str,
        follow_up_hops=follow_up_hops,
    )
    prompt = (
        "### INSTRUCTIONS ###\n"
        "You are a precise multi-hop question answering analyst. Answer the Question using the "
        "retrieved passages below. Think step by step before giving the final answer.\n"
        "Follow this exact structure:\n"
        "Step 1 (Facts): State the key facts found in the passages in 1 to 2 short sentences.\n"
        "Step 2 (Reasoning): Connect the bridge entities or compare the facts in 1 to 2 short sentences.\n"
        "Step 3 (Verification): Confirm the answer directly addresses the question in its shortest exact form.\n"
        "Final Answer: Write strictly the shortest complete answer (an entity name, date, number, or "
        "exact 'yes' or 'no' for yes/no questions). Write only the answer span on this line.\n\n"
        "### EXAMPLE ###\n"
        'Question: """What nationality was James Henry Miller\'s wife?"""\n'
        'Context 0: [{"title": "Ewan MacColl", "document": "James Henry Miller (1915-1989), better known by his stage name Ewan MacColl, was an English folk singer."}]\n'
        'Query 1: "Ewan MacColl spouse wife"\n'
        'Context 1: [{"title": "Peggy Seeger", "document": "Margaret Peggy Seeger (born June 17, 1935) is an American folksinger and was married to Ewan MacColl."}]\n'
        "Step 1 (Facts): James Henry Miller's stage name was Ewan MacColl, and he was married to Peggy Seeger.\n"
        "Step 2 (Reasoning): Peggy Seeger is described as an American folksinger.\n"
        "Step 3 (Verification): The question asks for her nationality, so the exact span is American.\n"
        "Final Answer: American\n\n"
        "### TASK ###\n"
        f"{history}\n\n"
        "Step 1 (Facts):"
    )

    # Pass return_raw=True so Step 1-3 and 'Final Answer:' are not collapsed to the first line
    raw_out = query_model(
        tokenizer=tokenizer,
        prompt=prompt,
        model=model,
        max_new_tokens=384,
        return_raw=True,
    ).strip()

    ans = _extract_final_answer(raw_out)
    return ans, raw_out


def run_mini_batch(
    mini_batch: List[Dict[str, Any]],
    gpu_worker: GpuWorker,
    vectordb_collection: Collection,
    max_queries: int = 5,
) -> List[Dict[str, Any]]:
    """Process one GPU shard of questions through initial retrieval, query planning, and answering."""
    tokenizer, model = gpu_worker
    if model.device.type == "cuda":
        # Pin this worker thread to the specific GPU holding its model replica
        torch.cuda.set_device(model.device)

    out_rows: List[Dict[str, Any]] = []

    for row in mini_batch:
        qid = row.get("_id") or row["id"]
        question = row["question"]
        seen_titles: Set[str] = set()

        # Step 1: Retrieve initial passages using the raw question (Context 0)
        with _DB_LOCK:
            init_hits = search_passages(collection=vectordb_collection, query=question, top_k=1) or []
        initial_context_str = _format_hits_context(init_hits, seen_titles)

        # Call 1: Inspect Context 0 and generate targeted queries for missing hops
        queries_used, raw_query_output = make_queries(
            tokenizer=tokenizer,
            model=model,
            question=question,
            initial_context_str=initial_context_str,
            max_queries=max_queries,
        )

        # Run each generated query against ChromaDB and collect unseen passages
        follow_up_hops: List[Dict[str, str]] = []
        for q in queries_used:
            with _DB_LOCK:
                hits = search_passages(collection=vectordb_collection, question=q, top_k=1) or []
            ctx = _format_hits_context(hits, seen_titles)
            follow_up_hops.append({"query": q, "context_str": ctx})

        # Call 2: Reason across the full retrieval history and extract the final answer span
        pred, raw_answer_output = get_final_answer(
            tokenizer=tokenizer,
            model=model,
            question=question,
            initial_context_str=initial_context_str,
            follow_up_hops=follow_up_hops,
        )

        out_rows.append(
            {
                "id": qid,
                "predicted_answer": pred,
                "initial_query": question,
                "queries": queries_used,
                "raw_queries_output": raw_query_output,
                "raw_answer_output": raw_answer_output,
                "sp": [],
            }
        )

    return out_rows


def run_system_5b(
    batch: List[Dict[str, Any]],
    gpu_workers: List[GpuWorker],
    vectordb_collection: Collection,
    max_queries: int = 5,
) -> List[Dict[str, Any]]:
    
    """Split the evaluation batch evenly across available GPU workers and run System 5 in parallel."""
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
                repeat(max_queries),
            )
        )

    return [item for group in worker_results for item in group]