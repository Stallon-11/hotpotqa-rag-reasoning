import shutil
from pathlib import Path
from src.config import PathConfig, VectorDBConfig
from scripts.download_datasets import main as download_dataset_main

def stage_input_files(source_dir: str, target_dir: str) -> bool:
    src = Path(source_dir)
    target = Path(target_dir)


    if not target_dir.exists():
        print(f"[STAGE] Copying from {src} to {target_dir}...")
        shutil.copytree(src, target_dir)

    return target_dir.exists()


def main() -> None:
    path_config = PathConfig()
    vectordb_config = VectorDBConfig()

    # datasets
    kaggle_ablation_file = "/kaggle/input/datasets/stallonfernandes/hotpot-train-distractor-500-v1"
    kaggle_train_file = "/kaggle/input/datasets/stallonfernandes/hotpot-train-distractor-v1"
    kaggle_dev_file = "/kaggle/input/datasets/stallonfernandes/hotpot-dev-distractor-v1"

    datasets = [kaggle_ablation_file, kaggle_train_file, kaggle_dev_file]
    output_ds = [path_config.ablation_file, path_config.train_file, path_config.dev_file]

    print("Missing Datasets !") if len(datasets) != len(output_ds) else print("")

    for i in range(len(datasets)):
        src_dir = datasets[i]
        target_dir = output_ds[i]

        status = stage_input_files(
            source_dir=src_dir,
            target_dir=target_dir
        )

        if status == False:
            download_dataset_main()
        

    # Compiled Vector DB
    # kaggle_vector_db_path = "/kaggle/input/datasets/stallonfernandes/hotpotqa-chroma-db"

    # status = stage_input_files(
    #     source_dir=kaggle_vector_db_path,
    #     target_dir=vectordb_config.db_path
    #     )
            
    # if status == False:
    #     print(f"STAGING FAILED! : Please make sure that you imported :{kaggle_vector_db_path}")

    # ministral-3-3b-instruct-2512
    kaggle_mistral_3_3b_instruct_path = "/kaggle/input/datasets/stallonfernandes/ministral-3-3b-instruct-2512"

    # ministral-3-3b-hotpotqa-bf16-90000
    kaggle_mistral_3_3b_FT_path = "/kaggle/input/datasets/stallonfernandes/ministral-3-3b-hotpotqa-bf16-90000"

    kaggle_llm_paths = [kaggle_mistral_3_3b_instruct_path, kaggle_mistral_3_3b_FT_path]
    output_llm_paths = [path_config.local_fast_instruct_model_directory, path_config.local_fast_FT_model_directory]

    print("Missing LLM Files !") if len(kaggle_llm_paths) != len(output_llm_paths) else print("")

    for i in range(len(kaggle_llm_paths)):
        src_dir = kaggle_llm_paths[i]
        target_dir = output_llm_paths[i]

        status = stage_input_files(
                    source_dir=src_dir,
                    target_dir=target_dir
                )
        
        if status == False:
            print(f"STAGING FAILED! : Please make sure that you imported :{src_dir}")


if __name__ == "__main__":
    # Kaggle Dataset Links
    
    
    db_path: Path = Path("/tmp/chroma_db")