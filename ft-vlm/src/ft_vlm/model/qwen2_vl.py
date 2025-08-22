from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import importlib.metadata
import platform
import torch
from transformers import (
    BitsAndBytesConfig,
    Qwen2VLForConditionalGeneration,
    Qwen2VLProcessor,
)


@dataclass
class QLoRAConfig:
    use_qlora: bool = True
    bnb_4bit_compute_dtype: torch.dtype = torch.bfloat16
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Optional[List[str]] = None


def build_model_and_processor(
    model_id: str,
    qlora: Optional[QLoRAConfig] = None,
    device_map: Optional[str | Dict[str, int]] = "auto",
) -> tuple[Qwen2VLForConditionalGeneration, Qwen2VLProcessor, Optional[Any]]:
    qlora = qlora or QLoRAConfig()

    # Detect bitsandbytes availability (not present on macOS usually)
    has_bnb = False
    try:
        importlib.metadata.version("bitsandbytes")
        has_bnb = True
    except importlib.metadata.PackageNotFoundError:
        has_bnb = False

    use_4bit = bool(qlora.use_qlora and has_bnb)

    # Choose dtype suitable for the platform
    if platform.system() == "Darwin":
        # Prefer float16 on Apple Silicon
        preferred_dtype = torch.float16
    else:
        preferred_dtype = torch.bfloat16

    quantization_config = None
    if use_4bit:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=qlora.bnb_4bit_use_double_quant,
            bnb_4bit_quant_type=qlora.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=qlora.bnb_4bit_compute_dtype,
        )

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=preferred_dtype,
        device_map=device_map,
        quantization_config=quantization_config,
    )
    processor = Qwen2VLProcessor.from_pretrained(model_id)

    return model, processor, quantization_config
