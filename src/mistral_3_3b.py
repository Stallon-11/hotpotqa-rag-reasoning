import json
import os
from typing import List, Tuple

import torch
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

try:
    from transformers import FineGrainedFP8Config
except ImportError:
    FineGrainedFP8Config = None

GpuWorker = Tuple[AutoTokenizer, Mistral3ForConditionalGeneration]


def _has_fp8_quantization(model_directory: str) -> bool:
    """Check whether config.json declares a quantisation configuration."""
    cfg_path = os.path.join(model_directory, "config.json")
    if not os.path.exists(cfg_path):
        return False
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return "quantization_config" in cfg


def load_model(
    model_directory: str,
    device: str,
    dtype: torch.dtype = torch.float16,
) -> GpuWorker:
    """Load a local Ministral 3 3B model and tokenizer onto the target device."""
    if not os.path.isdir(model_directory):
        raise FileNotFoundError(f"Model directory not found: {model_directory}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_directory,
        local_files_only=True,
        fix_mistral_regex=True,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    load_kwargs = {
        "local_files_only": True,
        "dtype": dtype,
        "device_map": device,
        "low_cpu_mem_usage": True,
    }
    if _has_fp8_quantization(model_directory) and FineGrainedFP8Config is not None:
        load_kwargs["quantization_config"] = FineGrainedFP8Config(dequantize=True)

    model = Mistral3ForConditionalGeneration.from_pretrained(
        model_directory,
        **load_kwargs,
    )
    # Keep all layers aligned to the requested dtype and target device
    model = model.to(device=device, dtype=dtype)
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None
    model.eval()
    return tokenizer, model


def get_gpu_workers(
    model_directory_list: List[str],
    dtype: torch.dtype = torch.float16,
) -> List[GpuWorker]:
    """Instantiate one model and tokenizer replica per available CUDA device."""
    gpu_workers: List[GpuWorker] = []
    n_gpu_workers = torch.cuda.device_count()
    dual_gpu = False

    if n_gpu_workers == 2:
        dual_gpu = True
    
    model_directory = model_directory_list[0]

    for i in range(n_gpu_workers):
        tokenizer, model = load_model(model_directory, f"cuda:{i}", dtype=dtype)
        gpu_workers.append((tokenizer, model))

        if dual_gpu and len(model_directory_list) > 1:
            model_directory = model_directory_list[1]

    return gpu_workers


def query_model(
    tokenizer: AutoTokenizer,
    model: Mistral3ForConditionalGeneration,
    prompt: str,
    max_new_tokens: int = 32,
    temperature: float = 0.0,
    return_raw: bool = False,
) -> str:
    """Generate a response from the model; return full text when return_raw=True."""
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        text_input = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        text_input = prompt

    inputs = tokenizer(text_input, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    input_len = inputs["input_ids"].shape[1]

    with torch.inference_mode():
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

    # Preserve multi-line CoT reasoning and labels for parsers such as System 5
    if return_raw:
        return answer

    first_line = next((line.strip() for line in answer.splitlines() if line.strip()), "")
    for prefix in ("Answer:", "Final Answer:", "The answer is "):
        if first_line.lower().startswith(prefix.lower()):
            first_line = first_line[len(prefix):].strip()
    return first_line.rstrip(".")