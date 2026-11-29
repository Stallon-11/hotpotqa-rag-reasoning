import argparse
import json
from typing import Any, Dict, List, Tuple

from chromadb import Collection
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

from src.classes.metadata import MetaData
from src.config import PathConfig, PipelineConfig, VectorDBConfig
from src.functions import create_batches
from src.mistral_3_3b import get_gpu_workers
from src.systems.system_1 import run_system_1
from src.systems.system_2 import run_system_2
from src.systems.system_3 import run_system_3
from src.systems.system_4 import run_system_4
from src.systems.system_5 import run_system_5
from src.vector_db import get_vector_collection


def process_batch(
    batch: List[Dict[str, Any]],
    system: int,
    gpu_workers: Tuple[AutoTokenizer, Mistral3ForConditionalGeneration],
    vectordb_collection: Collection,
) -> List[Dict[str, Any]]:
    if system == 1:
        return run_system_1(batch=batch, gpu_workers=gpu_workers)
    elif system == 2:
        return run_system_2(batch=batch, gpu_workers=gpu_workers)
    elif system == 3:
        return run_system_3(
            batch=batch,
            gpu_workers=gpu_workers,
            vectordb_collection=vectordb_collection,
        )
    elif system == 4:
        return run_system_4(
            batch=batch,
            gpu_workers=gpu_workers,
            vectordb_collection=vectordb_collection,
        )
    elif system == 5:
        return run_system_5(
            batch=batch,
            gpu_workers=gpu_workers,
            vectordb_collection=vectordb_collection,
        )
    else:
        print("NO SYSTEM DEFINED !!!")
        raise ValueError("system must have a value between 1 and 5!")


def main(args: argparse.Namespace) -> None:
    config_path = PathConfig()
    config_pipeline = PipelineConfig()
    config_vector = VectorDBConfig()

    meta_data = MetaData(system=args.system)
    vectordb_collection: Collection = get_vector_collection(config=config_vector)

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
            print(f"[SKIP] System {args.system} - Batch {batch_idx} already completed.")
            continue

        print(f"[RUN] System {args.system} - Processing batch {batch_idx} ({len(batch)} questions)...")
        batch_results = process_batch(
            batch=batch,
            system=args.system,
            gpu_workers=gpu_workers,
            vectordb_collection=vectordb_collection,
        )
        meta_data.save_batch_checkpoint(batch_idx=batch_idx, results=batch_results)

    if meta_data.is_all_completed():
        output_path = meta_data.export_final_output()
        print(f"[DONE] System {args.system} complete. Saved predictions to {output_path}")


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
            """,
    )
    parsed_args = parser.parse_args()
    main(args=parsed_args)