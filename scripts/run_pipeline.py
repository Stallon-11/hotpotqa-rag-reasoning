import argparse
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from chromadb import Collection
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

from src.classes.metadata import MetaData
from src.config import PathConfig, PipelineConfig, VectorDBConfig
from src.functions import create_batches, stage_model_to_local_disk, _resolve_model_directories
from src.mistral_3_3b import get_gpu_workers
from src.rag import Context_Filter
from src.vector_db import get_vector_collection

# Systems
from systems.system_1 import run_system_1
from systems.system_2 import run_system_2
from systems.system_3 import run_system_3
from systems.system_4 import run_system_4
from systems.system_5 import run_system_5
from systems.system_6 import run_system_6

# System Subtypes
from systems.subtypes.system_5a import run_system_5a
from systems.subtypes.system_5b import run_system_5b
from systems.subtypes.system_5c import run_system_5c
from systems.subtypes.system_5d import run_system_5d

GpuWorker = Tuple[AutoTokenizer, Mistral3ForConditionalGeneration]



def process_batch(
    batch: List[Dict[str, Any]],
    system: int,
    system_subtype: str,
    gpu_workers: List[GpuWorker],
    vectordb_collection: Optional[Collection],
    context_filter: Optional[Context_Filter],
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
        if system_subtype == "":
            return run_system_5(
                batch=batch,
                gpu_workers=gpu_workers,
                vectordb_collection=vectordb_collection,
            )
        elif system_subtype == "a":
            return run_system_5a(
                batch=batch,
                gpu_workers=gpu_workers,
                vectordb_collection=vectordb_collection,
            )
        elif system_subtype == "b":
            return run_system_5b(
                batch=batch,
                gpu_workers=gpu_workers,
                vectordb_collection=vectordb_collection,
            )
        elif system_subtype == "c":
            return run_system_5c(
                batch=batch,
                gpu_workers=gpu_workers,
                vectordb_collection=vectordb_collection,
            )
        elif system_subtype == "d":
            return run_system_5d(
                batch=batch,
                gpu_workers=gpu_workers,
                vectordb_collection=vectordb_collection,
            )
        else:
            raise ValueError("system subtypes must be either a, b, c, d")
    elif system == 6:
        return run_system_6(
            batch=batch,
            gpu_workers=gpu_workers,
            context_filter=context_filter,
        )
    else:
        raise ValueError("system must have a value between 1 and 6!")


def main(args: argparse.Namespace) -> None:
    config_path = PathConfig()
    config_pipeline = PipelineConfig()
    config_vector = VectorDBConfig()

    systems_to_run = args.systems if args.systems else [args.system]
    system_subtype = args.subtype.lower() if args.subtype else ""

    if system_subtype not in ("", "a", "b", "c", "d"):
        raise ValueError("system subtypes must be either a, b, c, d")
    if system_subtype != "" and any(s != 5 for s in systems_to_run):
        raise ValueError("--subtype is only supported for System 5.")

    needs_vectordb = any(s in (3, 4, 5) for s in systems_to_run)
    needs_context_filter = 6 in systems_to_run

    dataset = config_path.dev_file if system_subtype == "" else config_path.ablation_file

    vectordb_collection: Optional[Collection] = (
        get_vector_collection(config=config_vector) if needs_vectordb else None
    )
    context_filter: Optional[Context_Filter] = (
        Context_Filter() if needs_context_filter else None
    )

    with open(dataset, "r", encoding="utf-8") as f:
        dev_data = json.load(f)

    staged_cache: Dict[str, str] = {}
    current_model_dirs: Optional[List[str]] = None
    gpu_workers: List[GpuWorker] = []

    for system in systems_to_run:
        required_model_dirs = _resolve_model_directories(
            system=system,
            system_subtype=system_subtype,
            config_path=config_path,
            staged_cache=staged_cache,
        )

        # Only load/reload LLM workers when the required model configuration changes
        if required_model_dirs != current_model_dirs:
            if gpu_workers:
                del gpu_workers
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            gpu_workers = get_gpu_workers(model_directory_list=required_model_dirs)
            assert len(gpu_workers) > 0, "No CUDA GPUs found."
            current_model_dirs = required_model_dirs

        meta_data = MetaData(system=system, subtype=system_subtype)

        if meta_data.exists():
            meta_data.load_metadata()
        else:
            batches = create_batches(data=dev_data, batch_size=config_pipeline.batch_size)
            meta_data.set_batch_size(batch_size=config_pipeline.batch_size)
            meta_data.set_batches(batches=batches)
            meta_data.save()

        for batch_idx, batch in enumerate(meta_data.get_batches()):
            if meta_data.is_batch_completed(batch_idx):
                print(f"[SKIP] System {system} - Batch {batch_idx} already completed.")
                continue

            print(f"[RUN] System {system} - Processing batch {batch_idx} ({len(batch)} questions)...")
            batch_results = process_batch(
                batch=batch,
                system=system,
                system_subtype=system_subtype,
                gpu_workers=gpu_workers,
                vectordb_collection=vectordb_collection,
                context_filter=context_filter,
            )
            meta_data.save_batch_checkpoint(batch_idx=batch_idx, results=batch_results)

        if meta_data.is_all_completed():
            output_path = meta_data.export_final_output()
            print(f"[DONE] System {system} complete. Saved predictions to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HotpotQA Pipeline")
    parser.add_argument(
        "--system",
        type=int,
        default=6,
        help="Single system ID (1-6) to run.",
    )
    parser.add_argument(
        "--subtype",
        type=str,
        default="",
        help="Single system subtype to run (a, b, c, d).",
    )
    parser.add_argument(
        "--systems",
        type=int,
        nargs="+",
        default=None,
        help="Run multiple systems in one session without reloading the LLM (e.g., --systems 1 2 3 4 6).",
    )
    parsed_args = parser.parse_args()
    main(args=parsed_args)