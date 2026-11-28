"""
    System 4: Multi-Hop prompted RAG

    [question] --> [ LLM ] --> prediction.json
                    |  ^
(Generated-queries) |  | (context)
                    ⌄  |
                [VectorDB]

"""

def run_system_4(item: dict, ) -> dict:
    # TODO: Query Model -> VectorDB -> Mistral LLM
    qid = item["id"]
    question = item["question"]
    predicted_answer = ""
    return {"id": qid, "predicted_answer": predicted_answer, "sp": []}