import shutil
from pathlib import Path
from src.config import PathConfig, VectorDBConfig
from scripts.download_datasets import main as download_dataset_main


def stage_input_files(source_dir: str | Path, target_dir: str | Path) -> bool:
    src = Path(source_dir)
    target = Path(target_dir)

    if target.exists() and target.is_dir() and target.suffix == ".json":
        shutil.rmtree(target)

    if target.exists():
        return True

    if not src.exists():
        return False

    if src.is_dir() and target.suffix == ".json":
        nested_file = src / target.name
        if nested_file.is_file():
            src = nested_file
        else:
            json_files = list(src.glob("*.json"))
            if len(json_files) == 1:
                src = json_files[0]

    print(f"[STAGE] Copying from {src} to {target}...")
    target.parent.mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        shutil.copytree(src, target)
    else:
        shutil.copy2(src, target)

    return target.exists()


def stage_datasets(path_config: PathConfig):
    # datasets
    kaggle_ablation_file = "/kaggle/input/datasets/stallonfernandes/hotpot-train-distractor-500-v1"
    kaggle_train_file = "/kaggle/input/datasets/stallonfernandes/hotpot-train-distractor-v1"
    kaggle_dev_file = "/kaggle/input/datasets/stallonfernandes/hotpot-dev-distractor-v1"

    datasets = [kaggle_ablation_file, kaggle_train_file, kaggle_dev_file]
    output_ds = [path_config.ablation_file, path_config.train_file, path_config.dev_file]

    if len(datasets) != len(output_ds):
        print("Missing Datasets !")

    for i in range(len(datasets)):
        src_dir = datasets[i]
        target_dir = output_ds[i]

        status = stage_input_files(
            source_dir=src_dir,
            target_dir=target_dir
        )

        if status == False:
            download_dataset_main()
            break

def stage_vector_db(vectordb_config: VectorDBConfig):
    # Compiled Vector DB
    kaggle_vector_db_path = "/kaggle/input/datasets/stallonfernandes/hotpotqa-chroma-db"
    
    status = stage_input_files(
        source_dir=kaggle_vector_db_path,
        target_dir=vectordb_config.db_path
    )
    
    if status == False:
        print(f"STAGING FAILED! : Please make sure that you imported :{kaggle_vector_db_path}")




def main() -> None:
    path_config = PathConfig()
    vectordb_config = VectorDBConfig()

    # # ministral-3-3b-instruct-2512
    # kaggle_mistral_3_3b_instruct_path = "/kaggle/input/datasets/stallonfernandes/ministral-3-3b-instruct-2512"

    # # ministral-3-3b-hotpotqa-bf16-90000
    # kaggle_mistral_3_3b_FT_path = "/kaggle/input/datasets/stallonfernandes/ministral-3-3b-hotpotqa-bf16-90000"

    # kaggle_llm_paths = [kaggle_mistral_3_3b_instruct_path, kaggle_mistral_3_3b_FT_path]
    # output_llm_paths = [path_config.local_fast_instruct_model_directory, path_config.local_fast_FT_model_directory]

    # if len(kaggle_llm_paths) != len(output_llm_paths):
    #     print("Missing LLM Files !")

    # for i in range(len(kaggle_llm_paths)):
    #     src_dir = kaggle_llm_paths[i]
    #     target_dir = output_llm_paths[i]

    #     status = stage_input_files(
    #         source_dir=src_dir,
    #         target_dir=target_dir
    #     )

    #     if status == False:
    #         print(f"STAGING FAILED! : Please make sure that you imported :{src_dir}")


if __name__ == "__main__":
    main()