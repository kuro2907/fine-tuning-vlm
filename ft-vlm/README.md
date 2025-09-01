Fine-tune Qwen2-VL on ChartQA with TRL (SFT)

## Usage

1. Ensure your conda env is active:

```
conda activate ccl
```

2. Install the project in editable mode:

```
pip install -e .
```

3. Run training with default config:

```
ft-vlm-train
```

4. Or provide a JSON config:

```
ft-vlm-train --config path/to/config.json
```

The output directory defaults to `./outputs/qwen2-vl-7b-trl-sft-chartqa`.

### Use a local JSON + images dataset

Place your dataset under `src/ft_vlm/dataset/vlm_data_dump/`:

```
src/ft_vlm/dataset/vlm_data_dump/
  ├─ data.json           # list of samples or {"data": [...]}
  └─ images/             # image files referenced in JSON
```

Supported JSON formats:

- messages-based entries:
  - Each sample has `messages: [{role, content: [{type: "text"|"image", text?|image?}]}]`
  - Image `image` fields may be relative paths to the `images/` folder.
- flat entries:
  - Fields: `image|image_path`, `question`, `answer`

Example config provided: `configs/train_local.json` (2B CPU-friendly defaults).

Run with local dataset:

```
ft-vlm-train --config configs/train_local.json
```

If you have a GPU with bitsandbytes available, set a larger `model_id` and `use_qlora: true` in your JSON config.

### Qwen2.5‑VL LoRA on local data (3B/8B)

1. Activate env and install:

```
conda activate ccl
pip install -e .
```

2. Place your local dataset at:

```
src/ft_vlm/dataset/vlm_data_dump/
  ├─ train.json
  └─ images/
```

3. Run with the provided QLoRA configs:

```
# 3B
ft-vlm-train --config configs/train_qwen25vl_3b_local.json

# 8B (requires a larger GPU)
ft-vlm-train --config configs/train_qwen25vl_8b_local.json
```

Notes:

- These configs expect `train.json` and `images/` under `src/ft_vlm/dataset/vlm_data_dump/`.
- For CPU-only machines, use the smaller example `configs/train_local.json` to validate the pipeline. Training Qwen2.5‑VL 3B/8B is recommended on a CUDA GPU.

### Single / Multi / Mixed dataset modes (Qwen2.5-VL-3B)

Datasets:

- `src/ft_vlm/dataset/dump_single_image/`
- `src/ft_vlm/dataset/dump_multi_image/`

Each folder should contain `train.json` (and optionally `test.json`) and an `images/` subfolder.

Six ready-to-run configs for Qwen/Qwen2.5-VL-3B-Instruct:

```
# Single-image dataset
ft-vlm-train --config configs/train_qwen25vl_3b_single_lora.json
ft-vlm-train --config configs/train_qwen25vl_3b_single_full.json

# Multi-image dataset
ft-vlm-train --config configs/train_qwen25vl_3b_multi_lora.json
ft-vlm-train --config configs/train_qwen25vl_3b_multi_full.json

# Mixed dataset (merge single+multi with adjustable ratio)
ft-vlm-train --config configs/train_qwen25vl_3b_mixed_lora.json
ft-vlm-train --config configs/train_qwen25vl_3b_mixed_full.json
```

Adjust ratio in mixed mode via `mixed_single_ratio` (0.0–1.0). You can also cap per-dataset sizes with `single_sample_size` and `multi_sample_size`.
