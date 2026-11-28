"""
    System 5: Multi-Hop Fine-Tuned RAG
    
    [question] --> [Fine-tuned LLM ] --> prediction.json
                         |  ^
     (Generated-queries) |  | (context)
                         ⌄  |
                      [VectorDB]

"""