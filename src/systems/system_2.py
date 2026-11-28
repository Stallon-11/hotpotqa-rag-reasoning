"""
    System 2: Open-Book LLM (Basic RAG)

    [question] --> [LLM] --> prediction.json
                     ^
    [context ] ------|

"""

def run_system_2(item: dict) -> dict:
    # TODO: Query Model -> VectorDB -> Mistral LLM
    qid = item["id"]
    question = item["question"]
    predicted_answer = ""
    return {"id": qid, "predicted_answer": predicted_answer, "sp": []}


