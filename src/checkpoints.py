from typing import Any, Dict, List


def create_batches(data: List[Dict[str, Any]], batch_size: int) -> List[List[Dict[str, str]]]:
    batches: List[List[Dict[str, str]]] = []
    for start in range(0, len(data), batch_size):
        batch = data[start : start + batch_size]
        new_batch = [
            {
                "id": dp.get("_id") or dp["id"],
                "question": dp["question"],
                "context":dp["context"]
            }
            for dp in batch
        ]
        batches.append(new_batch)
    return batches