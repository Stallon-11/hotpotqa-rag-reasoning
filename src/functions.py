import shutil
from pathlib import Path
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

def stage_model_to_local_disk(source_dir: str, target_dir: Path) -> str:
    src = Path(source_dir)
    if not src.exists():
        raise FileNotFoundError(
            f"Model directory not found at '{src}'. Attach the Mistral dataset in Kaggle 'Add Input'."
        )
    # Only copy if running from slow /kaggle/input mount and not already staged
    if str(src).startswith("/kaggle/input"):
        if not (target_dir / "config.json").exists():
            print(f"[STAGE] Copying model weights from {src} to {target_dir} for fast loading...")
            target_dir.mkdir(parents=True, exist_ok=True)
            for item in src.iterdir():
                dest = target_dir / item.name
                if item.is_file() and not dest.exists():
                    shutil.copy2(item, dest)
            print("[STAGE] Model copy complete.")
        return str(target_dir)
    return str(src)


def _resolve_model_directories(
    system: int,
    system_subtype: str,
    config_path: PathConfig,
    staged_cache: Dict[str, str],
) -> List[str]:
    def get_staged(source_dir: str, target_dir: Path) -> str:
        if source_dir not in staged_cache:
            staged_cache[source_dir] = stage_model_to_local_disk(
                source_dir=source_dir,
                target_dir=target_dir,
            )
        return staged_cache[source_dir]

    if system == 5:
        if system_subtype == "":
            ft_dir = get_staged(
                config_path.mistral_3_3b_FT_directory,
                config_path.local_fast_FT_model_directory,
            )
            return [ft_dir, ft_dir]
        elif system_subtype == "a":
            # index 0: Base model, index 1: Fine-Tuned Model
            base_dir = get_staged(
                config_path.mistral_3_3b_instruct_directory,
                config_path.local_fast_instruct_model_directory,
            )
            ft_dir = get_staged(
                config_path.mistral_3_3b_FT_directory,
                config_path.local_fast_FT_model_directory,
            )
            return [base_dir, ft_dir]
        elif system_subtype in ("b", "c"):
            # index 0: Fine-Tuned Model, index 1: Fine-Tuned Model
            ft_dir = get_staged(
                config_path.mistral_3_3b_FT_directory,
                config_path.local_fast_FT_model_directory,
            )
            return [ft_dir, ft_dir]
        elif system_subtype == "d":
            # index 0: Base model, index 1: Base model
            base_dir = get_staged(
                config_path.mistral_3_3b_instruct_directory,
                config_path.local_fast_instruct_model_directory,
            )
            return [base_dir, base_dir]
        else:
            raise ValueError("system subtypes must be either a, b, c, d")

    # Systems 1, 2, 3, 4, and 6 use the base instruct model
    base_dir = get_staged(
        config_path.mistral_3_3b_instruct_directory,
        config_path.local_fast_instruct_model_directory,
    )
    return [base_dir, base_dir]

