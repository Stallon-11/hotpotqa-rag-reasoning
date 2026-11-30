from typing import List, Dict, Any

def split_batch(batch: List[Dict[str, Any]], n_mini_batches: int) -> List[List[Dict[str, Any]]]:

    if n_mini_batches <= 0:
        raise ValueError("n_mini_batches MUST BE GREATER THAN 0 !")

    start = 0
    total = len(batch)

    mini_batches: List[List[Dict[str, Any]]] = []

    for i in range(n_mini_batches):
        size = total // n_mini_batches + (1 if i < total % n_mini_batches else 0)
        end = start + size
        mini_batches.append(batch[start:end])
        start = end

    return mini_batches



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

