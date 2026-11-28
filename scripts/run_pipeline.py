import json
import argparse

from typing import List, Dict, Any, Tuple
from src.functions import create_batches
from src.classes.metadata import MetaData
from src.config import PathConfig, PipelineConfig, VectorDBConfig
from src.mistral_3_3b import get_gpu_workers
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

from chromadb import Collection
from src.vector_db import get_vector_collection
# Systems
from src.systems.system_1 import run_system_1
from src.systems.system_2 import run_system_2
from src.systems.system_3 import run_system_3
from src.systems.system_4 import run_system_4
from src.systems.system_5 import run_system_5



# def run_rag_for_item(item: dict) -> dict:
#     # Query Model -> VectorDB -> Mistral LLM
#     qid = item["id"]
#     question = item["question"]
#     predicted_answer = ""
#     return {"id": qid, "predicted_answer": predicted_answer, "sp": []}

def process_batch(batch: List[Dict[str, Any]], system: int, gpu_workers: Tuple[AutoTokenizer, Mistral3ForConditionalGeneration], vectordb_collection: Collection) -> List[Dict[str, Any]]:
        
    if system == 1:
        batch_results = run_system_1(batch=batch, gpu_workers=gpu_workers)
    elif system == 2:
        batch_results = run_system_2(batch=batch, gpu_workers=gpu_workers)
    elif system == 3:
        batch_results = run_system_3(batch=batch, gpu_workers=gpu_workers, vectordb_collection=vectordb_collection)
    elif system == 4:
        batch_results = run_system_4(batch=batch, gpu_workers=gpu_workers, vectordb_collection=vectordb_collection)
    elif system == 5:
            batch_results = run_system_5(batch=batch, gpu_workers=gpu_workers, vectordb_collection=vectordb_collection)
    else:
        print("NO SYSTEM DEFINED !!!")
        raise ValueError("system must have a value between 1 and 5!")


    return batch_results



def main(args) -> None:
    config_path = PathConfig()
    config_pipeline = PipelineConfig()
    config_vector = VectorDBConfig()
    meta_data = MetaData()

    vectordb_collection: Collection = get_vector_collection()

    gpu_workers = get_gpu_workers(model_directory=config_path.mistral_3_3b_directory)
    assert len(gpu_workers) > 0, "No CUDA GPUs found."

    
    if meta_data.exists():
        meta_data.load_metadata()
    else:
        with open(config_path.dev_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        batches = create_batches(data=data, batch_size=config_pipeline.batch_size)
        meta_data.set_batch_size(batch_size=config_pipeline.batch_size)
        meta_data.set_batches(batches=batches)
        meta_data.save()

    for batch_idx, batch in enumerate(meta_data.get_batches()):
        if meta_data.is_batch_completed(batch_idx):
            print(f"[SKIP] Batch {batch_idx} already completed.")
            continue

        print(f"[RUN] Processing batch {batch_idx} ({len(batch)} questions)...")


        batch_results = process_batch(batch=batch, system=args.system, vectordb_collection=vectordb_collection)
        meta_data.save_batch_checkpoint(batch_idx=batch_idx, results=batch_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HotpotQA Pipeline")
    parser.add_argument(
        "--system",
        type=int,
        default=2,
        help="""
            [1]: Closed-Book LLM (No RAG)
            [2]: Open-Book LLM (Basic RAG)      [DEFAULT]
            [3]: Single Hop Naive RAG
            [4]: Multi-Hop prompted RAG
            [5]: Multi-Hop Fine-Tuned RAG 
            """
    )

    args = parser.parse_args()

    main(args=args)