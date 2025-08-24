from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List

from peft import LoraConfig, get_peft_model
from transformers import TrainingArguments
from trl import SFTTrainer

from ft_vlm.dataset.chartqa import load_chartqa_dataset
from ft_vlm.dataset.local_json import load_local_json_dataset
from ft_vlm.model.qwen2_vl import QLoRAConfig, build_model_and_processor
from ft_vlm.fine_tuning.collator import VLMDataCollator


@dataclass
class TrainConfig:
    model_id: str = "Qwen/Qwen2-VL-7B-Instruct"
    output_dir: str = "./outputs/qwen2-vl-7b-trl-sft-chartqa"
    wandb_project: Optional[str] = None
    wandb_run_name: Optional[str] = None
    max_train_samples: Optional[int] = None

    # SFT arguments
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    save_steps: int = 200
    save_total_limit: int = 2
    bf16: bool = True
    gradient_checkpointing: bool = True

    # Dataset
    dataset_name: str = "chartqa"  # "chartqa" or "local_json"
    dataset_split: str = "train"
    dataset_config: Optional[str] = None
    local_json_path: Optional[str] = None
    images_base_dir: Optional[str] = None

    # QLoRA
    use_qlora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: Optional[List[str]] = None


def _maybe_init_wandb(project: Optional[str], run_name: Optional[str]) -> None:
    if project:
        import wandb

        wandb.init(project=project, name=run_name)


def _build_sft_config(cfg: TrainConfig) -> TrainingArguments:
    return TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type=cfg.lr_scheduler_type,
        warmup_ratio=cfg.warmup_ratio,
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        bf16=cfg.bf16,
        gradient_checkpointing=cfg.gradient_checkpointing,
    )


def _build_lora_config(cfg: TrainConfig) -> LoraConfig:
    # Sensible defaults for Qwen2 / Qwen2.5 VL text modules
    default_targets = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    return LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_target_modules or default_targets,
        task_type="CAUSAL_LM",
    )


def run_training(cfg: TrainConfig) -> None:
    _maybe_init_wandb(cfg.wandb_project, cfg.wandb_run_name)

    qlora_cfg = QLoRAConfig(use_qlora=cfg.use_qlora)
    model, processor, _ = build_model_and_processor(cfg.model_id, qlora_cfg)

    if cfg.use_qlora:
        lora_config = _build_lora_config(cfg)
        model = get_peft_model(model, lora_config)

    if cfg.dataset_name.lower() == "chartqa":
        train_dataset = load_chartqa_dataset(
            split=cfg.dataset_split,
            name=cfg.dataset_config,
            sample_size=cfg.max_train_samples,
        )
    elif cfg.dataset_name.lower() == "local_json":
        if not cfg.local_json_path:
            raise ValueError(
                "For dataset_name=local_json, set local_json_path in config"
            )
        train_dataset = load_local_json_dataset(
            json_path=cfg.local_json_path,
            images_base_dir=cfg.images_base_dir,
            sample_size=cfg.max_train_samples,
        )
    else:
        raise ValueError(f"Unsupported dataset: {cfg.dataset_name}")

    training_args = _build_sft_config(cfg)
    data_collator = VLMDataCollator(processor, images_base_dir=cfg.images_base_dir)

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        args=training_args,
        data_collator=data_collator,
    )

    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    trainer.train()
    trainer.save_model(cfg.output_dir)


def load_train_config(config_path: Optional[str]) -> TrainConfig:
    if config_path is None:
        return TrainConfig()
    with open(config_path, "r") as f:
        data = json.load(f)
    return TrainConfig(**data)


def cli_main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen2-VL on ChartQA with TRL SFT"
    )
    parser.add_argument(
        "--config", type=str, default=None, help="Path to JSON config file"
    )
    args = parser.parse_args()

    cfg = load_train_config(args.config)
    run_training(cfg)


if __name__ == "__main__":
    cli_main()
