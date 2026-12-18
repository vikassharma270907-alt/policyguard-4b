"""Qwen3.5 loader for standard PEFT LoRA safetensors checkpoints."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import PurePosixPath
from typing import Any

LANG_MODEL_KEY_RE = re.compile(r"\.language_model\.")
LAYER_SEGMENT_RE = re.compile(r"(?<!\.language_model)\.layers\.")
LORA_DEFAULT_RE = re.compile(r"\.lora_([AB])\.default\.weight$")
BASE_MODEL_ALIASES: dict[str, set[str]] = {
    "Qwen/Qwen3.5-4B": {"Qwen/Qwen3.5-4B", "togethercomputer/Qwen3.5-4B"},
}


def _canonical_model_slug(model_id_or_path: str) -> str:
    """Normalize repo IDs, mirrors, or local/HF-cache paths to a lowercase model slug."""
    norm = model_id_or_path.strip().replace("\\", "/").rstrip("/")
    if not norm:
        return ""
    parts = PurePosixPath(norm).parts
    for part in reversed(parts):
        if part.startswith("models--") and "--" in part:
            return part.split("--")[-1].lower()
    return PurePosixPath(norm).name.lower()


def _is_local_or_cache_path(model_id_or_path: str) -> bool:
    norm = model_id_or_path.strip()
    return (
        norm.startswith(("/", "./", "../", ".\\", "~"))
        or "\\" in norm
        or (len(norm) >= 2 and norm[1] == ":" and norm[0].isalpha())
        or "models--" in norm
    )


def _allowed_model_ids(requested_base: str) -> set[str]:
    allowed = {requested_base}
    allowed.update(BASE_MODEL_ALIASES.get(requested_base, ()))
    for canonical, aliases in BASE_MODEL_ALIASES.items():
        if requested_base == canonical or requested_base in aliases:
            allowed.add(canonical)
            allowed.update(aliases)
    return allowed


def _is_compatible_base_model(adapter_base: str | None, requested_base: str) -> bool:
    if not adapter_base or not adapter_base.strip():
        return False
    cleaned_adapter = adapter_base.strip()
    cleaned_requested = requested_base.strip()
    allowed = _allowed_model_ids(cleaned_requested)
    req_slug = _canonical_model_slug(cleaned_requested)
    if _is_local_or_cache_path(cleaned_requested):
        for canonical, aliases in BASE_MODEL_ALIASES.items():
            if _canonical_model_slug(canonical) == req_slug:
                allowed.add(canonical)
                allowed.update(aliases)
    allowed_lower = {a.lower() for a in allowed}
    if cleaned_adapter.lower() in allowed_lower:
        return True
    # Remote Hub repo IDs must match an explicit allowlisted ID; only local/cache paths fall back to slug/cache checks.
    if not _is_local_or_cache_path(cleaned_adapter):
        return False
    # Inspect HF cache `models--org--name` directory names when present so foreign owners cannot spoof local slugs.
    for part in PurePosixPath(cleaned_adapter.replace("\\", "/")).parts:
        if part.startswith("models--") and part.count("--") >= 2:
            repo_id = part[len("models--") :].replace("--", "/", 1)
            return repo_id.lower() in allowed_lower
    adapter_slug = _canonical_model_slug(cleaned_adapter)
    return bool(adapter_slug and adapter_slug == req_slug)


def _resolve_pad_token_id(tokenizer: Any) -> int | None:
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if isinstance(pad_token_id, int) and not isinstance(pad_token_id, bool):
        return pad_token_id
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_token_id, int) and not isinstance(eos_token_id, bool):
        return eos_token_id
    if isinstance(eos_token_id, (list, tuple)) and eos_token_id:
        first = eos_token_id[0]
        if isinstance(first, int) and not isinstance(first, bool):
            return first
    return None


def remap_qwen35_adapter_keys(
    state_dict: dict[str, Any],
    target_is_multimodal: bool = False,
    target_keys: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Normalize LoRA state_dict keys bidirectionally between multimodal and CausalLM architectures."""
    str_target_keys = (
        [k for k in target_keys if isinstance(k, str)]
        if target_keys is not None
        else []
    )
    layer_target_keys = [k for k in str_target_keys if ".layers." in k]
    use_multimodal = (
        any(".language_model." in k for k in layer_target_keys)
        if layer_target_keys
        else target_is_multimodal
    )
    norm_target_set = {
        LORA_DEFAULT_RE.sub(r".lora_\1.weight", k)
        for k in str_target_keys
        if ".lora_" in k
    }

    remapped: dict[str, Any] = {}
    for key, tensor in state_dict.items():
        new_key = LORA_DEFAULT_RE.sub(r".lora_\1.weight", key)
        if use_multimodal:
            if ".language_model." not in new_key and ".layers." in new_key:
                new_key = LAYER_SEGMENT_RE.sub(".language_model.layers.", new_key)
        else:
            new_key = LANG_MODEL_KEY_RE.sub(".", new_key)

        if norm_target_set and new_key not in norm_target_set:
            if new_key.startswith("base_model.model.model."):
                alt = "base_model.model." + new_key[len("base_model.model.model.") :]
            elif new_key.startswith("base_model.model."):
                alt = "base_model.model.model." + new_key[len("base_model.model.") :]
            else:
                alt = ""
            if alt and alt in norm_target_set:
                new_key = alt

        if new_key in remapped:
            raise ValueError(f"Adapter keys collide after normalization: {new_key}")
        remapped[new_key] = tensor
    return remapped


def _check_lora_pairs(keys: list[str]) -> None:
    """Only standard, paired LoRA weights may enter the base model."""
    pairs = {"A": set(), "B": set()}
    for key in keys:
        match = re.fullmatch(r"(.+)\.lora_([AB])\.weight", key)
        if not match:
            raise ValueError(f"Unsupported tensor in plain LoRA adapter: {key}")
        pairs[match[2]].add(match[1])
    if not pairs["A"] or pairs["A"] != pairs["B"]:
        raise ValueError("Expected matching LoRA A and B matrices per target module")


def _verify_adapter(keys: list[str], result: Any) -> None:
    # PEFT reports frozen base weights as missing when loading adapter-only files.
    missing = [key for key in result.missing_keys if ".lora_" in key]
    _check_lora_pairs(keys)
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"Adapter mismatch: missing {missing[:5]}, unexpected {result.unexpected_keys[:5]}"
        )


def load_policyguard_model(
    base_model_id: str = "Qwen/Qwen3.5-4B",
    adapter_id_or_path: str | None = None,
    load_in_4bit: bool = True,
    use_causal_lm_fallback: bool = False,
    revision: str | None = None,
    adapter_revision: str | None = None,
) -> tuple[Any, Any]:
    """Load base Qwen3.5-4B and optionally attach the PolicyGuard LoRA adapter safely."""
    import torch  # type: ignore
    from transformers import (  # type: ignore
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    quant_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        if load_in_4bit
        else None
    )

    # Adapter-only exports may omit tokenizer files. Use one template in all benchmark modes.
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_id, revision=revision, trust_remote_code=False
    )

    model_cls = (
        AutoModelForCausalLM if use_causal_lm_fallback else AutoModelForImageTextToText
    )
    base_model = model_cls.from_pretrained(
        base_model_id,
        quantization_config=quant_config,
        revision=revision,
        device_map="auto",
        dtype=torch.float16 if load_in_4bit else torch.bfloat16,
        trust_remote_code=False,
        use_safetensors=True,
    )

    if not adapter_id_or_path:
        base_model.eval()
        return base_model, tokenizer

    from pathlib import Path

    from huggingface_hub import snapshot_download  # type: ignore
    from peft import PeftConfig, get_peft_model, set_peft_model_state_dict  # type: ignore
    from safetensors.torch import load_file  # type: ignore

    adapter_path = Path(adapter_id_or_path)
    if adapter_path.is_symlink():
        raise ValueError("Unsafe symlink adapter path")
    if adapter_path.exists():
        if not adapter_path.is_dir():
            raise ValueError("Adapter path must be a directory")
        local_dir = adapter_path
    elif _is_local_or_cache_path(adapter_id_or_path):
        raise FileNotFoundError(
            f"Missing local adapter directory: {adapter_id_or_path}"
        )
    else:
        local_dir = Path(
            snapshot_download(
                adapter_id_or_path,
                revision=adapter_revision,
                allow_patterns=["adapter_config.json", "adapter_model.safetensors"],
            )
        )
    for req_name in ("adapter_config.json", "adapter_model.safetensors"):
        req_file = local_dir / req_name
        if req_file.is_symlink() or not req_file.is_file():
            raise ValueError(f"Missing or unsafe adapter file: {req_name}")
    peft_cfg = PeftConfig.from_pretrained(str(local_dir))
    if peft_cfg.peft_type != "LORA":
        raise ValueError("Expected a LoRA adapter")
    if not _is_compatible_base_model(peft_cfg.base_model_name_or_path, base_model_id):
        raise ValueError(
            "Adapter base_model_name_or_path does not match the requested base model"
        )
    peft_cfg.inference_mode = True
    model = get_peft_model(base_model, peft_cfg)
    raw_sd = load_file(str(local_dir / "adapter_model.safetensors"))
    target_keys = model.state_dict().keys() if hasattr(model, "state_dict") else None
    clean_sd = remap_qwen35_adapter_keys(
        raw_sd,
        target_is_multimodal=not use_causal_lm_fallback,
        target_keys=target_keys,
    )
    keys = list(clean_sd)
    _check_lora_pairs(keys)
    incompatible = set_peft_model_state_dict(model, clean_sd)
    _verify_adapter(keys, incompatible)
    model.eval()
    return model, tokenizer


def _build_greedy_kwargs(tokenizer: Any, max_new_tokens: int) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "temperature": None,
        "top_p": None,
        "top_k": None,
    }
    pad_token_id = _resolve_pad_token_id(tokenizer)
    if pad_token_id is not None:
        kwargs["pad_token_id"] = pad_token_id
    return kwargs


def generate_greedy(
    model: Any,
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int = 512,
) -> str:
    """Run deterministic greedy decoding (`do_sample=False`) with the model's chat template."""
    import torch  # type: ignore

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(
        model.device
    )
    generate_kwargs = _build_greedy_kwargs(tokenizer, max_new_tokens)
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generate_kwargs)
    gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def generate_greedy_batch(
    model: Any,
    tokenizer: Any,
    system_prompt: str,
    user_prompts: Sequence[str],
    max_new_tokens: int = 512,
) -> list[str]:
    """Run deterministic left-padded batched greedy decoding for higher GPU throughput."""
    if not user_prompts:
        return []
    if len(user_prompts) == 1:
        return [
            generate_greedy(
                model,
                tokenizer,
                system_prompt,
                user_prompts[0],
                max_new_tokens=max_new_tokens,
            )
        ]

    import torch  # type: ignore

    texts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for prompt in user_prompts
    ]
    pad_token_id = _resolve_pad_token_id(tokenizer)
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    orig_pad_token_id = getattr(tokenizer, "pad_token_id", None)
    try:
        tokenizer.padding_side = "left"
        if orig_pad_token_id is None and pad_token_id is not None:
            tokenizer.pad_token_id = pad_token_id
        inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(model.device)
        generate_kwargs = _build_greedy_kwargs(tokenizer, max_new_tokens)
        with torch.inference_mode():
            output_ids = model.generate(**inputs, **generate_kwargs)
        prompt_width = inputs["input_ids"].shape[1]
        return [
            tokenizer.decode(row_ids[prompt_width:], skip_special_tokens=True).strip()
            for row_ids in output_ids
        ]
    finally:
        tokenizer.padding_side = orig_padding_side
        tokenizer.pad_token_id = orig_pad_token_id
