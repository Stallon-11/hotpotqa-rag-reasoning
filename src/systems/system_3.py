"""
    System 3: Single Hop Naive RAG

    [question] --> [LLM] --> prediction.json
         |            ^
         ⌄            | (context)
    [VectorDB] -------|

"""
def run_system_3(item: dict) -> dict:
    # TODO: Query Model -> VectorDB -> Mistral LLM
    qid = item["id"]
    question = item["question"]
    predicted_answer = ""
    return {"id": qid, "predicted_answer": predicted_answer, "sp": []}

