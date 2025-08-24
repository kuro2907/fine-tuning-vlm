from __future__ import annotations

from typing import Any, Dict, List, Optional
from pathlib import Path

import torch
from PIL import Image


class VLMDataCollator:
    def __init__(
        self,
        processor,
        max_length: int | None = None,
        images_base_dir: Optional[str] = None,
    ) -> None:
        self.processor = processor
        self.max_length = max_length
        self.images_base_dir = images_base_dir

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts: List[str] = []
        images_batch: List[List[Any]] = []
        for feat in features:
            messages = feat["messages"]
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            texts.append(text)

            images: List[Any] = []
            for turn in messages:
                for item in turn.get("content", []):
                    if isinstance(item, dict) and item.get("type") == "image":
                        img = item.get("image")
                        if isinstance(img, str):
                            p = Path(img)
                            if not p.is_absolute() and self.images_base_dir:
                                p = Path(self.images_base_dir) / p
                            try:
                                img = Image.open(p).convert("RGB")
                            except Exception:
                                # Keep as original if opening fails
                                pass
                        images.append(img)
            images_batch.append(images)

        batch = self.processor(
            text=texts,
            images=images_batch,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        # Labels are input_ids for SFT
        batch["labels"] = batch["input_ids"].clone()
        return batch
