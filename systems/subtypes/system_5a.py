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
from typing import Any, Dict, List, Set, Tuple

import torch
import toons
from chromadb import Collection
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

from src.mistral_3_3b import query_model
from src.vector_db import search_passages

GpuWorker = Tuple[AutoTokenizer, Mistral3ForConditionalGeneration]

_STEP_HEADER_RE = re.compile(
    r"^(?:step\s*\d+(?:\s*\([^)]*\))?|facts|reasoning|verification|analysis)\s*:?\s*$",
    flags=re.IGNORECASE,
)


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
    """Pull the final answer span from the CoT output so reasoning text/headers are not scored."""
    if not raw_output:
        return ""

    # 1. Look for an explicit 'Final Answer:' line
    match = re.search(r"Final Answer:\s*(.+)", raw_output, flags=re.IGNORECASE)
    if match:
        ans = match.group(1).splitlines()[0].strip()
        ans = re.sub(r"^(?:Answer|Final Answer)\s*:\s*", "", ans, flags=re.IGNORECASE).strip()
        ans = ans.strip("\"'` ").rstrip(".")
        if ans and not _STEP_HEADER_RE.match(ans):
            return ans

    # 2. Fallback: walk backwards through lines and skip bare step/section headers
    lines = [line.strip() for line in raw_output.splitlines() if line.strip()]
    for line in reversed(lines):
        cleaned = re.sub(
            r"^(?:Step\s*\d+(?:\s*\([^)]*\))?|Reasoning|Verification|Facts|Answer)\s*:\s*",
            "",
            line,
            flags=re.IGNORECASE,
        ).strip()
        cleaned = cleaned.strip("\"'` ").rstrip(".")
        if cleaned and not _STEP_HEADER_RE.match(cleaned):
            return cleaned

    return ""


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
        "Step 1 (Facts): State the key facts in 1 short sentence.\n"
        "Step 2 (Reasoning): Connect the facts or compare entities in 1 short sentence.\n"
        "Step 3 (Verification): Confirm the exact answer span.\n"
        "Final Answer: Write ONLY the shortest exact answer (name, date, year, number, place, or "
        "'yes'/'no'). Do NOT write a full sentence or explanation on this line.\n\n"
        "### EXAMPLE 1 ###\n"
        'Question: """What nationality was James Henry Miller\'s wife?"""\n'
        'Context 0: [{"title": "Ewan MacColl", "document": "James Henry Miller (1915-1989), better known by his stage name Ewan MacColl, was an English folk singer."}]\n'
        'Query 1: "Ewan MacColl spouse wife"\n'
        'Context 1: [{"title": "Peggy Seeger", "document": "Margaret Peggy Seeger (born June 17, 1935) is an American folksinger and was married to Ewan MacColl."}]\n'
        "Step 1 (Facts): James Henry Miller's stage name was Ewan MacColl, who was married to Peggy Seeger.\n"
        "Step 2 (Reasoning): Peggy Seeger is an American folksinger.\n"
        "Step 3 (Verification): The question asks for nationality, which is American.\n"
        "Final Answer: American\n\n"
        "### EXAMPLE 2 ###\n"
        'Question: """In what year was the author of The Bell Jar born?"""\n'
        'Context 0: [{"title": "The Bell Jar", "document": "The Bell Jar is a novel by American writer Sylvia Plath."}]\n'
        'Query 1: "Sylvia Plath born"\n'
        'Context 1: [{"title": "Sylvia Plath", "document": "Sylvia Plath (October 27, 1932 – February 11, 1963) was an American poet and novelist."}]\n'
        "Step 1 (Facts): Sylvia Plath wrote The Bell Jar and was born in 1932.\n"
        "Step 2 (Reasoning): The requested year of birth is 1932.\n"
        "Step 3 (Verification): 1932 is the exact year.\n"
        "Final Answer: 1932\n\n"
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


def run_system_5a(
    batch: List[Dict[str, Any]],
    gpu_workers: List[GpuWorker],
    vectordb_collection: Collection,
    max_queries: int = 5,
) -> List[Dict[str, Any]]:
    """Run System 5a using GPU 0 (base model) for query generation and GPU 1 (fine-tuned model) for final answering."""
    if len(gpu_workers) < 2:
        raise ValueError("System 5a requires at least 2 GPUs.")

    base_tokenizer, base_model = gpu_workers[0]
    ft_tokenizer, ft_model = gpu_workers[1]

    out_rows: List[Dict[str, Any]] = []

    for data in batch:
        qid = data.get("_id") or data["id"]
        question = data["question"]
        seen_titles: Set[str] = set()

        init_hits = search_passages(collection=vectordb_collection, query=question, top_k=3) or []
        initial_context_str = _format_hits_context(init_hits, seen_titles)

        # Call 1 (GPU 0 - Base Model): Inspect Context 0 and generate targeted queries for missing hops
        queries_used, raw_query_output = make_queries(
            tokenizer=base_tokenizer,
            model=base_model,
            question=question,
            initial_context_str=initial_context_str,
            max_queries=max_queries,
        )

        # Run each generated query against ChromaDB and collect unseen passages
        follow_up_hops: List[Dict[str, str]] = []
        for q in queries_used:
            hits = search_passages(vectordb_collection, q) or []
            ctx = _format_hits_context(hits, seen_titles)
            follow_up_hops.append({"query": q, "context_str": ctx})

        # Call 2 (GPU 1 - Fine-Tuned Model): Reason across the full retrieval history and extract the final answer
        pred, raw_answer_output = get_final_answer(
            tokenizer=ft_tokenizer,
            model=ft_model,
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
                "sp": list(seen_titles),
            }
        )

    return out_rows