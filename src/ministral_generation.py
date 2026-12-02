"""Build chat messages and generate answers with a local Ministral checkpoint."""


def make_messages(prompt, question, passages=None):
    user_text = question
    # Put the retrieved passages before the question when they are available.
    if passages is not None:
        if not isinstance(passages, list) or not passages or not all(
            isinstance(p, str) and p.strip() for p in passages
        ):
            raise ValueError("Each selected question needs a nonempty list of retrieved passages.")
        user_text = "Retrieved passages:\n" + "\n\n".join(passages) + "\n\nQuestion: " + question
    return [{"role": "system", "content": prompt}, {"role": "user", "content": user_text}]


def load_generator(folder, precision):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not (folder / "config.json").is_file():
        raise SystemExit(f"Point --model-dir at the extracted folder containing config.json: {folder}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Select the Python environment with the CUDA build of PyTorch.")
    if not torch.cuda.is_bf16_supported():
        raise SystemExit("This runner needs a CUDA GPU that supports BF16 computation.")
    options = {}
    # NF4 stores the model weights in 4 bits to use less GPU memory.
    if precision == "nf4":
        from transformers import BitsAndBytesConfig

        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
    processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
    tokenizer = processor.tokenizer
    template = processor.chat_template or tokenizer.chat_template
    model = AutoModelForImageTextToText.from_pretrained(
        folder, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}, **options
    ).eval()

    @torch.inference_mode()
    def generate(messages, budget):
        # Use the chat template to mark where the model's reply should start.
        ids = tokenizer.apply_chat_template(
            messages, chat_template=template, tokenize=True,
            add_generation_prompt=True, return_dict=False,
        )
        inputs = torch.tensor([ids], device="cuda:0")
        sequence = model.generate(
            input_ids=inputs, attention_mask=torch.ones_like(inputs), do_sample=False,
            max_new_tokens=budget, pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )[0]
        # The output starts with the input tokens. Decode only the new tokens.
        completion = sequence[len(ids):].tolist()
        hit_limit = len(completion) >= budget and completion[-1] != tokenizer.eos_token_id
        text = tokenizer.decode(completion, skip_special_tokens=True).strip()
        return text, "length" if hit_limit else "stop", len(ids) + len(completion)

    return generate
