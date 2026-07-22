"""Bendros modelio įkėlimo funkcijos: LoRA / QLoRA / 4-bit kvantavimas.

Šis modulis centralizuoja LLaMA 3.1 modelio įkėlimą su:
- 4-bit kvantavimu (``bitsandbytes``) – būtina 70B modelio fine-tuning'ui;
- LoRA/QLoRA adapteriais (``peft``);
- gradient checkpointing palaikymu.

Visos priklausomybės importuojamos „tingiai" (lazy), kad modulį būtų galima
importuoti aplinkoje be GPU / bitsandbytes.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch

# Numatyti LoRA tiksliniai moduliai LLaMA architektūrai.
DEFAULT_LORA_TARGET_MODULES: List[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def get_bnb_config(load_in_4bit: bool = True):
    """Grąžina BitsAndBytesConfig 4-bit kvantavimui arba None."""
    if not load_in_4bit:
        return None
    try:
        from transformers import BitsAndBytesConfig
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Reikalingi 'transformers' ir 'bitsandbytes'. "
            "Įdiekite: pip install bitsandbytes"
        ) from exc

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def load_tokenizer(model_name: str):
    """Įkelia tokenizatorių ir sukonfigūruoja pad token'ą."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # LLaMA treniruojant geriau naudoti dešininį padding'ą.
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(
    model_name: str,
    load_in_4bit: bool = False,
    gradient_checkpointing: bool = False,
    torch_dtype: str = "bfloat16",
):
    """Įkelia priežastinį (causal) LM modelį su pasirinktomis optimizacijomis."""
    from transformers import AutoModelForCausalLM

    dtype = getattr(torch, torch_dtype, torch.bfloat16)
    quantization_config = get_bnb_config(load_in_4bit)

    kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "trust_remote_code": True,
    }
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
        kwargs["device_map"] = "auto"
    else:
        # Be kvantavimo taip pat naudojame automatinį įrenginių paskirstymą.
        kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    return model


def apply_lora(
    model,
    lora_config: Optional[Dict[str, Any]] = None,
    prepare_for_kbit: bool = False,
):
    """Prideda LoRA adapterius prie modelio naudojant peft.

    ``prepare_for_kbit`` – nustatykite True, kai modelis įkeltas 4-bit režimu
    (QLoRA), kad būtų teisingai paruoštas treniravimui.
    """
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    lora_config = lora_config or {}

    if prepare_for_kbit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=lora_config.get("gradient_checkpointing", True),
        )

    peft_config = LoraConfig(
        r=lora_config.get("r", 16),
        lora_alpha=lora_config.get("lora_alpha", 32),
        lora_dropout=lora_config.get("lora_dropout", 0.05),
        bias=lora_config.get("bias", "none"),
        task_type="CAUSAL_LM",
        target_modules=lora_config.get("target_modules", DEFAULT_LORA_TARGET_MODULES),
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model


def build_peft_config(lora_config: Optional[Dict[str, Any]] = None):
    """Sukuria LoraConfig objektą (naudojama su TRL SFTTrainer ``peft_config``)."""
    from peft import LoraConfig

    lora_config = lora_config or {}
    return LoraConfig(
        r=lora_config.get("r", 16),
        lora_alpha=lora_config.get("lora_alpha", 32),
        lora_dropout=lora_config.get("lora_dropout", 0.05),
        bias=lora_config.get("bias", "none"),
        task_type="CAUSAL_LM",
        target_modules=lora_config.get("target_modules", DEFAULT_LORA_TARGET_MODULES),
    )
