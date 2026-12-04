import json
from pathlib import Path
from typing import Any

ABLATION_PATH = Path("dataset/hotpot_ablation_500.json")
CHECKPOINTS_DIR = Path("checkpoints")
OUTPUT_PATH = Path("outputs/system_5a.json")


def load_ablation_ids(ablation_path: Path) -> list[str]:
    """Return ordered question IDs from the ablation dataset."""
    with ablation_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    return [str(item["_id"]) for item in data if "_id" in item]


def extract_from_checkpoint(
    payload: dict[str, Any],
) -> tuple[dict[str, str], dict[str, list[Any]]]:
    """Extract {id: predicted_answer} and {id: sp_list} from payload['results']."""
    answers: dict[str, str] = {}
    sp_map: dict[str, list[Any]] = {}
    results = payload.get("results", [])

    for item in results:
        qid = item.get("id") or item.get("_id")
        if qid is None:
            continue
        qid_str = str(qid)

        pred = item.get("predicted_answer")
        if pred is not None:
            answers[qid_str] = str(pred)

        # Support common key names in case 'sp' is stored under an alias
        sp_val = item.get("sp")
        if sp_val is None:
            sp_val = item.get("sp_list")
        if sp_val is None:
            sp_val = item.get("supporting_facts")

        if sp_val is not None:
            sp_map[qid_str] = sp_val if isinstance(sp_val, list) else [sp_val]

    return answers, sp_map


def merge_checkpoints() -> None:
    ablation_ids = load_ablation_ids(ABLATION_PATH)
    all_predictions: dict[str, str] = {}
    all_sp: dict[str, list[Any]] = {}

    # Sort numerically by batch index so later batches overwrite earlier ones if duplicated
    checkpoint_files = sorted(
        CHECKPOINTS_DIR.glob("checkpoint_*batch_*.json"),
        key=lambda p: int(p.stem.split("_batch_")[-1]),
    )

    for ckpt_path in checkpoint_files:
        with ckpt_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        ckpt_answers, ckpt_sp = extract_from_checkpoint(payload)
        all_predictions.update(ckpt_answers)
        all_sp.update(ckpt_sp)

    filtered_answers = {
        qid: all_predictions[qid]
        for qid in ablation_ids
        if qid in all_predictions
    }
    filtered_sp = {
        qid: all_sp[qid]
        for qid in ablation_ids
        if qid in all_sp
    }

    output_payload = {
        "answer": filtered_answers,
        "sp": filtered_sp,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    missing_answers = len(ablation_ids) - len(filtered_answers)
    missing_sp = len(ablation_ids) - len(filtered_sp)
    print(f"Loaded {len(checkpoint_files)} checkpoint files.")
    print(f"Wrote {len(filtered_answers)}/{len(ablation_ids)} ablation answers to {OUTPUT_PATH}.")
    print(f"Wrote {len(filtered_sp)}/{len(ablation_ids)} ablation sp entries to {OUTPUT_PATH}.")
    if missing_answers > 0:
        print(f"Warning: {missing_answers} ablation IDs were missing answers in the checkpoints.")
    if missing_sp > 0:
        print(f"Warning: {missing_sp} ablation IDs were missing sp in the checkpoints.")


if __name__ == "__main__":
    merge_checkpoints()