"""LLaMA 3.1 pokalbių (inference) modulis.

Pataisyta versija:
- palaiko 4-bit krovimą (bitsandbytes) mažesniam VRAM naudojimui;
- palaiko RAG kontekstą (paieškos rezultatai įterpiami į sistemos žinutę);
- palaiko LoRA adapterio įkėlimą virš bazinio modelio.
"""

from __future__ import annotations

import os
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = os.environ.get("LLM_MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")

SYSTEM_PROMPT = (
    "Tu esi lietuvių kalbos teisinis DI asistentas. Atsakyk trumpai, tiksliai "
    "ir remkis teisiniais principais. Jei pateiktas kontekstas, remkis juo ir "
    "cituok atitinkamas nuostatas. Jei atsakymo nežinai, aiškiai tai nurodyk."
)


def _get_bnb_config():
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def load_model_and_tokenizer(
    model_name: str = MODEL_NAME,
    load_in_4bit: bool = False,
    adapter_path: Optional[str] = None,
):
    """Įkelia modelį ir tokenizatorių, pasirinktinai 4-bit režimu su LoRA adapteriu."""
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {"device_map": "auto", "trust_remote_code": True}
    if load_in_4bit:
        kwargs["quantization_config"] = _get_bnb_config()
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer


def _build_messages(prompt: str, context: Optional[List[str]] = None) -> List[dict]:
    """Sukonstruoja žinučių sąrašą, pasirinktinai su RAG kontekstu."""
    system_content = SYSTEM_PROMPT
    if context:
        joined = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(context))
        system_content = (
            f"{SYSTEM_PROMPT}\n\n"
            f"Naudok šį teisinį kontekstą atsakymui (jei aktualu):\n{joined}"
        )
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": prompt},
    ]


def chat_once(
    prompt: str,
    model=None,
    tokenizer=None,
    max_new_tokens: int = 512,
    context: Optional[List[str]] = None,
) -> str:
    """Sugeneruoja vieną atsakymą. ``context`` – RAG paieškos fragmentai."""
    if model is None or tokenizer is None:
        model, tokenizer = load_model_and_tokenizer()

    messages = _build_messages(prompt, context=context)
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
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

    decoded = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
    )
    return decoded.strip()


def chat_with_rag(
    prompt: str,
    index=None,
    model=None,
    tokenizer=None,
    top_k: int = 4,
    max_new_tokens: int = 512,
) -> str:
    """Atsakymas su RAG: pirmiausia ieškoma kontekstas, tada generuojama."""
    context: Optional[List[str]] = None
    if index is not None:
        try:
            context = index.search(prompt, top_k=top_k)
        except Exception as exc:  # pragma: no cover
            print(f"[chat_llama] RAG paieškos klaida: {exc}")
            context = None
    return chat_once(
        prompt,
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_new_tokens,
        context=context,
    )


if __name__ == "__main__":
    example = "Ką reiškia nekilnojamojo turto pardavimo sutartis Lietuvoje?"
    print(chat_once(example))
