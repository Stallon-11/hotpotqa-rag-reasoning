import argparse
import json

from typing import Any, Dict, List, Optional, Tuple

from chromadb import Collection
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

from src.classes.metadata import MetaData
from src.config import PathConfig, PipelineConfig, VectorDBConfig
from src.functions import create_batches, get_ablation_test, stage_model_to_local_disk, stage_vector_db
from src.mistral_3_3b import get_gpu_workers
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

from src.vector_db import get_vector_collection
from src.rag import Context_Filter






def process_batch(
    batch: List[Dict[str, Any]],
    system: int,
    system_subtype: str,
    gpu_workers: Tuple[AutoTokenizer, Mistral3ForConditionalGeneration],
    vectordb_collection: Optional[Collection],
    context_filter: Optional[Context_Filter],
    prompt_format: str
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
        return run_system_6(batch=batch, gpu_workers=gpu_workers, context_filter=context_filter, prompt_format=prompt_format)
    
    else:
        raise ValueError("system must have a value between 1 and 6!")


def main(args: argparse.Namespace) -> None:
    config_path = PathConfig()
    config_pipeline = PipelineConfig()
    config_vector = VectorDBConfig()

    systems_to_run = args.systems if args.systems else [args.system]
    system_subtype = args.subtype.lower() if args.subtype else ""
    needs_vectordb = any(s in (3, 4, 5) for s in systems_to_run)
    needs_context_filter = any(s in (6,) for s in systems_to_run)

    if system_subtype == "":
        dataset = config_path.dev_file
    else:
        dataset = config_path.ablation_file

     
    vectordb_collection: Optional[Collection] = None
    if needs_vectordb and config_path.kaggle:
        stage_vector_db(config_vector)
        vectordb_collection = get_vector_collection(config=config_vector)


    context_filter: Optional[Context_Filter] = (
        Context_Filter() if needs_context_filter else None
    )
    if config_path.kaggle:
        fast_base_model_dir = stage_model_to_local_disk(
            source_dir=config_path.mistral_3_3b_instruct_directory,
            target_dir=config_path.local_fast_instruct_model_directory,
        )
        fast_FT_model_dir = stage_model_to_local_disk(
            source_dir=config_path.mistral_3_3b_FT_directory,
            target_dir=config_path.local_fast_FT_model_directory,
        )
    else:
        print("[KAGGLE NOT DETECTED] Defaulting to assumption that you ran python -m scripts.initialise_notebook")
        print("If you didn't ran scripts.initialise_notebook, stop this script and run scripts.initialise_notebook first!!!")
        print("scripts.initialise_notebook downloads and saves the necessary files, if running on kaggle it is not needed.")

        fast_base_model_dir = config_path.local_fast_instruct_model_directory
        fast_FT_model_dir = config_path.local_fast_FT_model_directory



    prompt_method = "direct"
    model_directory_list = [fast_base_model_dir, fast_base_model_dir]

    if 5 in systems_to_run:
        model_directory_list = [fast_FT_model_dir, fast_FT_model_dir]

        if system_subtype == "a":
            # index 0: Base model
            # index 1: Fine-Tuned Model
            model_directory_list = [fast_base_model_dir, fast_FT_model_dir]
        elif system_subtype == "b":
            # index 0: Fine-Tuned Model
            # index 1: Fine-Tuned Model
            model_directory_list = [fast_FT_model_dir, fast_FT_model_dir]
        elif system_subtype == "c":
            # index 0: Fine-Tuned Model
            # index 1: Fine-Tuned Model
            model_directory_list = [fast_FT_model_dir, fast_FT_model_dir]
        elif system_subtype == "d":
            # index 0: Base model
            # index 1: Base model
            model_directory_list = [fast_base_model_dir, fast_base_model_dir]

    elif 6 in systems_to_run:
        model_directory_list = [fast_base_model_dir, fast_base_model_dir]
        if system_subtype != "":
            ablation_config = get_ablation_test(test=system_subtype)

            top_k = ablation_config["top_k"]
            ranking_metric = ablation_config["ranking_metric"]
            llm = ablation_config["llm"]
            prompt_method = ablation_config.get("prompt", "direct")

            context_filter.configure(
                top_k=top_k,
                ranking_metric=ranking_metric
            )

            if llm == "base":
                model_directory_list = [fast_base_model_dir, fast_base_model_dir]
            elif llm == "fine_tuned":
                model_directory_list = [fast_FT_model_dir, fast_FT_model_dir]
        
        


   
    gpu_workers = get_gpu_workers(model_directory_list=model_directory_list)
    assert len(gpu_workers) > 0, "No CUDA GPUs found."

    with open(dataset, "r", encoding="utf-8") as f:
        dev_data = json.load(f)

    for system in systems_to_run:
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
                prompt_format=prompt_method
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
            help="Single system subtypes to run. (a, b, c, d, e, f, g, h)",
        )



    parser.add_argument(
        "--systems",
        type=int,
        nargs="+",
        default=None,
        help="Run multiple systems in one session without reloading the LLM (e.g., --systems 1 2 3 4 5).",
    )
    parsed_args = parser.parse_args()
    main(args=parsed_args)
