from __future__ import annotations

import importlib
import logging
import os
from typing import Any

from src.utils.prompts import fallback_render_chat

LOGGER = logging.getLogger(__name__)


def infer_model_family(model_id: str) -> str:
    lowered = model_id.lower()
    if "qwen" in lowered:
        return "qwen"
    if "mistral" in lowered:
        return "mistral"
    if "llama" in lowered:
        return "llama"
    if "gemma" in lowered:
        return "gemma"
    return model_id.split("/", 1)[0].lower()


def is_package_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def get_hf_token(explicit_token: str | None = None) -> str | None:
    return explicit_token or os.getenv("HF_TOKEN")


def check_model_access(model_id: str, token: str | None) -> tuple[bool, str]:
    try:
        from huggingface_hub import model_info
    except ImportError:
        return False, "huggingface_hub is not installed"

    try:
        model_info(model_id, token=token)
    except Exception as exc:  # pragma: no cover - network and auth dependent
        return False, str(exc)
    return True, "ok"


def load_tokenizer_and_model(
    model_id: str,
    token: str | None,
    use_4bit: bool = False,
    device_map: str = "auto",
    trust_remote_code: bool = False,
) -> tuple[Any, Any, Any]:
    if not is_package_available("transformers"):
        raise RuntimeError("transformers is not installed. Run setup with the train extra.")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    quantization_config = None
    kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code, "token": token}
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs["torch_dtype"] = dtype
        kwargs["device_map"] = device_map
        if use_4bit:
            if not is_package_available("bitsandbytes"):
                LOGGER.warning("bitsandbytes is not installed; falling back to non-quantized load")
            else:
                from transformers import BitsAndBytesConfig

                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                kwargs["quantization_config"] = quantization_config
    else:
        kwargs["torch_dtype"] = torch.float32
        kwargs["device_map"] = None

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        token=token,
        trust_remote_code=trust_remote_code,
        use_fast=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    return tokenizer, model, quantization_config


def render_chat(tokenizer: Any, messages: list[dict[str, Any]], add_generation_prompt: bool = True) -> str:
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    return fallback_render_chat(messages, add_generation_prompt=add_generation_prompt)


def generate_text_batch(
    tokenizer: Any,
    model: Any,
    messages_batch: list[list[dict[str, Any]]],
    generation_config: dict[str, Any],
) -> list[dict[str, Any]]:
    if not is_package_available("torch"):
        raise RuntimeError("torch is not installed")
    import torch

    prompts = [render_chat(tokenizer, messages, add_generation_prompt=True) for messages in messages_batch]
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    device = getattr(model, "device", None)
    if device is not None:
        encoded = {key: value.to(device) for key, value in encoded.items()}

    generation_kwargs = {
        "max_new_tokens": int(generation_config.get("max_new_tokens", 96)),
        "do_sample": bool(generation_config.get("do_sample", False)),
        "temperature": float(generation_config.get("temperature", 0.0)),
        "top_p": float(generation_config.get("top_p", 1.0)),
        "num_return_sequences": int(generation_config.get("num_return_sequences", 1)),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    with torch.no_grad():
        outputs = model.generate(**encoded, **generation_kwargs)

    input_lengths = encoded["attention_mask"].sum(dim=1).tolist()
    num_return_sequences = generation_kwargs["num_return_sequences"]
    rows: list[dict[str, Any]] = []
    for index in range(outputs.shape[0]):
        prompt_index = index // num_return_sequences
        prompt_length = int(input_lengths[prompt_index])
        generated_tokens = outputs[index][prompt_length:]
        text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        rows.append(
            {
                "prompt_index": prompt_index,
                "candidate_index": index % num_return_sequences,
                "text": text,
                "prompt_text": prompts[prompt_index],
                "generated_token_count": int(generated_tokens.shape[0]),
            }
        )
    return rows
