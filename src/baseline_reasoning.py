"""The prompt, answer parser and scoring rules for structured reasoning."""

from src.baseline_common import summarize_answers

PROMPTS = {
    "cotV1": (
        "Answer the question using your own knowledge. Think step by step.\n"
        "Write a short explanation with these labels in this order:\n"
        "Step 1: Break the question into the facts or subquestions needed.\n"
        "Step 2: State the relevant facts and connect them or compare the entities.\n"
        "Step 3: Check that the conclusion answers the original question.\n"
        "Final answer: Give only the shortest complete answer.\n"
        "Replace the instructions after each label with your response.\n"
        "Keep each step to one or two short sentences. If a fact is uncertain, say so.\n"
        "Put each label and its text on a separate line. Use each label exactly once.\n"
        "Do not use Markdown or write anything after the Final answer line.\n"
        "For yes/no questions, the final answer must be exactly yes or no.\n"
        "For dates, numbers, or names, include all details requested by the question."
    ),
}
DEFAULT_PROMPT_VERSION = "cotV1"
PARSER_VERSION = "steps_final_v3"


def parse_reasoning(text):
    """Accept an answer on the label's line or on the next nonempty line."""
    lines = []
    for line in text.splitlines():
        if line.strip():
            lines.append(line.strip())

    final_label = "Final answer:"
    final_index = None
    for index, line in enumerate(lines):
        if line.startswith(final_label):
            if final_index is not None:
                return text, "", "multiple_final_answers"
            final_index = index
    if final_index is None:
        return text, "", "missing_final_answer"

    reasoning = "\n".join(lines[:final_index])
    prediction = lines[final_index][len(final_label):].strip()
    following = lines[final_index + 1:]
    if prediction:
        if following:
            return reasoning, "", "extra_text_after_final_answer"
    elif len(following) == 1:
        prediction = following[0]
    elif len(following) > 1:
        return reasoning, "", "extra_text_after_final_answer"
    if not prediction:
        return reasoning, "", "empty_final_answer"

    return reasoning, prediction, None


def check_reasoning_steps(reasoning):
    """Report step-format problems without changing the final answer or its score."""
    next_step = 1
    for line in reasoning.splitlines():
        line = line.strip()
        if line.startswith("Step "):
            label = f"Step {next_step}:"
            if next_step > 3 or not line.startswith(label):
                return "invalid_step_order"
            if not line[len(label):].strip():
                return "empty_step"
            next_step += 1
    if next_step != 4:
        return "missing_steps"

    return None


def summarize_reasoning(records, selected):
    metrics = summarize_answers(records, selected)
    metrics.update(parse_errors=0, reasoning_warnings=0, parser_version=PARSER_VERSION)
    for sample in selected:
        qid = sample["_id"]
        if qid in records:
            if records[qid].get("parse_error"):
                metrics["parse_errors"] += 1
            if records[qid].get("reasoning_warning"):
                metrics["reasoning_warnings"] += 1
    return metrics
