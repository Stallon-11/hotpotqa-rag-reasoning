import json
import argparse
from src.checkpoints import create_batches
from src.classes.metadata import MetaData
from src.config import PathConfig, PipelineConfig
from src.mistral_3_3b import get_gpu_workers, query_model


def run_rag_for_item(item: dict) -> dict:
    # TODO: Query Model -> VectorDB -> Mistral LLM
    qid = item["id"]
    question = item["question"]
    predicted_answer = ""
    return {"id": qid, "predicted_answer": predicted_answer, "sp": []}


def main() -> None:
    config_path = PathConfig()
    config_pipeline = PipelineConfig()
    meta_data = MetaData()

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
        batch_results = [run_rag_for_item(item) for item in batch]
        meta_data.save_batch_checkpoint(batch_idx=batch_idx, results=batch_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HotpotQA Pipeline")
    parser.add_argument(
        ""
    )


    main()