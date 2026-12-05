from typing import List, Dict, Any
from ablation_tests.ablation import *
import shutil
from pathlib import Path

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

def get_ablation_test(test: str):

    if test == "a":
        return ablation_test_top_k_1
    elif test == "b":
        return ablation_test_base # top_k = 3
    elif test == "c":
        return ablation_test_top_k_5
    elif test == "d":
        return ablation_test_top_k_10
    elif test == "e":
        return ablation_test_ranking_metric_random
    elif test == "f":
        return ablation_test_ranking_metric_mean
    elif test == "g":
        return ablation_test_llm_fine_tuned
    elif test == "h":
        return ablation_test_prompt_cot
    else:
        return ablation_test_base


def get_sp(context)-> List[str]:
    sp = []
    for ctxt in context:
        sp.append(ctxt[0])
    return sp

