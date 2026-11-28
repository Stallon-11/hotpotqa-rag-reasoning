import os
import torch
# from src.config import 
from typing import Tuple
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

# MISTRAL_3_3B_DIRECTORY = "/kaggle/input/datasets/stallonfernandes/mistral-3-3b"


def load_model(model_directory: str, device: str, dtype=torch.float16):
    if not os.path.isdir(model_directory):
        raise FileNotFoundError(f"Model Directory not found: {model_directory}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_directory,
        local_files_only=True,
        fix_mistral_regex=True,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = Mistral3ForConditionalGeneration.from_pretrained(
        model_directory,
        local_files_only=True,
        dtype=dtype,
    ).to(device)
    model.eval()
    return tokenizer, model


def get_gpu_workers(model_directory: str) -> Tuple[AutoTokenizer, Mistral3ForConditionalGeneration]:
    gpu_workers = []
    for i in range(torch.cuda.device_count()):
        tokenizer, model = load_model(model_directory, f"cuda:{i}", dtype=torch.float16)
        gpu_workers.append((tokenizer, model))
    return gpu_workers


def query_model(
    tokenizer: AutoTokenizer,
    model: Mistral3ForConditionalGeneration,
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.1,
) -> str:
 
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0][input_len:]
    answer = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    
    return answer.split("\n\n")[0].strip()


# def main():
#     gpu_workers = get_gpu_workers(model_directory=MISTRAL_3_3B_DIRECTORY)
#     assert len(gpu_workers) > 0, "No CUDA GPUs found."

#     tok_0, model_0 = gpu_workers[0]
#     reply = query_model(
#         tok_0,
#         model_0,
#         question="What does the policy say about late submissions?",
#         context="Late submissions within 24 hours receive a 10% penalty; after 24 hours they score 0.",
#     )
#     print(reply)

