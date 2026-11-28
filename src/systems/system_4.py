"""
    System 4: Multi-Hop prompted RAG
    
    [question] --> [ LLM ] --> prediction.json
                    |  ^
(Generated-queries) |  | (context)
                    ⌄  |
                [VectorDB]

"""