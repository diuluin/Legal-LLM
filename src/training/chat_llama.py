from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "meta-llama/Llama-3.1-70B"


def load_model_and_tokenizer(model_name: str = MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def chat_once(prompt: str, model=None, tokenizer=None, max_new_tokens: int = 256) -> str:
    if model is None or tokenizer is None:
        model, tokenizer = load_model_and_tokenizer()

    messages = [
        {"role": "system", "content": "Tu esi lietuvių kalbos teisinis DI advokatas. Atsakyk trumpai, tiksliai ir remkis teisiniais principais."},
        {"role": "user", "content": prompt},
    ]
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.2,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    return decoded.strip()


if __name__ == "__main__":
    example = "Ką reiškia nekilnojamojo turto pardavimo sutartis Lietuvoje?"
    print(chat_once(example))
