from typing import Any, List
from sentence_transformers import SentenceTransformer, util


class Context_Filter:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def _text_to_vector_embeddings(self, text: str) -> Any:
        return self.model.encode(text, convert_to_tensor=True)

    def _array_to_vector_embeddings(self, array: List[str]) -> Any:
        return self.model.encode(array, convert_to_tensor=True)

    def _compute_cosine_similarity(self, target_embedding: Any, sentence_embeddings: Any) -> List[float]:
        return util.cos_sim(target_embedding, sentence_embeddings)[0].tolist()

    def _get_rank_score(self, question_embeddings: Any, facts: List[str]) -> float:
        if not facts:
            return 0.0

        facts_embeddings = self._array_to_vector_embeddings(array=facts)
        similarities = self._compute_cosine_similarity(
            target_embedding=question_embeddings,
            sentence_embeddings=facts_embeddings,
        )
        # Score by the single best-matching sentence in the passage
        return max(similarities)

    def retrieve_passages(self, question: str, context: List[List[str | List[str]]], top_k: int = 3) -> List[List[str | List[str]]]:
        question_embeddings = self._text_to_vector_embeddings(text=question)

        scored_passages = [
            (
                self._get_rank_score(
                    question_embeddings=question_embeddings,
                    facts=passage[1],
                ),
                passage,
            )
            for passage in context
        ]

        scored_passages.sort(key=lambda item: item[0], reverse=True)

        # Returns the top_k [title, facts] entries matching your return type hint
        return [passage for _, passage in scored_passages[:top_k]]