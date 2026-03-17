# Scaling Plan: 8× H100 Full Dataset Training

Full fine-tuning plan for Qwen3.5-4B LoRA on the **complete** `stepfun-ai/Step-3.5-Flash-SFT` dataset (1.82M samples, 245GB), scaling from the single-card experiment.

---

## Target Hardware

| Item | Spec |
|------|------|
| GPUs | 8× NVIDIA H100 SXM/NVLink 80GB (single node) |
| GPU interconnect | NVLink (≥600 GB/s bidirectional, critical for all-reduce) |
| System RAM | ≥512 GB (dataset caching + DataLoader workers) |
| Storage | ≥1 TB NVMe (`/ephemeral` or equivalent) |

> **NVLink vs PCIe**: the single-card experiment used H100 PCIe. For 8-card DDP, NVLink is essential — PCIe all-reduce bandwidth bottleneck would negate most of the GPU scaling benefit.

---

## Dataset Preparation

### Download all 100 chunks

```bash
pip install huggingface_hub

python3 - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="stepfun-ai/Step-3.5-Flash-SFT",
    repo_type="dataset",
    local_dir="/ephemeral/datasets/step35-flash-sft",
    ignore_patterns=["*.md"],
)
EOF
```

### Convert and filter all chunks in parallel

```bash
python3 convert_all_chunks.py
```

```python
# convert_all_chunks.py
import json, glob, os
from pathlib import Path
from multiprocessing import Pool

SRC_DIR = "/ephemeral/datasets/step35-flash-sft"
OUT_FILE = "/ephemeral/train_data_full.jsonl"
MAX_TOKENS = 4096           # rough char proxy: 4096 * 4 = 16384 chars
MAX_CHARS  = MAX_TOKENS * 4

def process_chunk(path):
    rows = []
    with open(path) as f:
        data = json.load(f)
    for sample in data:
        convs = sample.get("conversations", [])
        # Keep only role + content; drop loss_mask / reasoning_content
        clean = [{"role": t["role"], "content": t["content"]} for t in convs
                 if isinstance(t.get("content"), str)]
        total_chars = sum(len(t["content"]) for t in clean)
        if total_chars <= MAX_CHARS:
            rows.append(json.dumps({"conversations": clean}, ensure_ascii=False))
    return rows

chunks = sorted(glob.glob(f"{SRC_DIR}/chunk_*.json"))
print(f"Found {len(chunks)} chunks")

with Pool(16) as pool, open(OUT_FILE, "w") as out:
    for i, rows in enumerate(pool.imap(process_chunk, chunks)):
        for r in rows:
            out.write(r + "\n")
        print(f"  chunk {i+1}/{len(chunks)}: {len(rows)} samples kept", flush=True)
```

### Expected result

| Metric | Value |
|--------|-------|
| Raw samples | ~1,820,000 |
| After filtering (>4096 tok) | ~1,450,000–1,550,000 |
| JSONL file size | ~130–150 GB |
| Processing time (16 cores) | ~20–30 min |

---

## Training Configuration

Save as `train_qwen35_4b_lora128_8gpu.yaml`:

```yaml
base_model: /ephemeral/models/Qwen3.5-4B
strict: false
is_multimodal: false

chat_template: qwen3_5
datasets:
  - path: /ephemeral/train_data_full.jsonl
    ds_type: json
    type: chat_template
    field_messages: conversations

val_set_size: 0.01              # 1% held out = ~14-15k samples
output_dir: /ephemeral/outputs/qwen35-4b-lora128-8gpu
dataset_prepared_path: /ephemeral/outputs/prepared_data_full

sequence_len: 4096
sample_packing: true            # cu_seqlens required → micro_batch_size must be 1

adapter: lora
lora_r: 128
lora_alpha: 256
lora_dropout: 0.05
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - down_proj
  - up_proj
  - linear_attn.in_proj_qkv
  - linear_attn.in_proj_z
  - linear_attn.out_proj

# Batch size
# Effective global batch = micro_batch × grad_accum × world_size
# = 1 × 4 × 8 = 32  (8× larger than single-card run)
micro_batch_size: 1             # required by cu_seqlens sample packing
gradient_accumulation_steps: 4

num_epochs: 3
optimizer: adamw_torch
lr_scheduler: cosine
learning_rate: 1e-4
warmup_ratio: 0.05
weight_decay: 0.01

bf16: true
tf32: true

gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false

flash_attention: false
sdp_attention: true

logging_steps: 50
evals_per_epoch: 2
saves_per_epoch: 1
```

---

## Launch Command

```bash
# Single-node 8-GPU via accelerate (recommended with Axolotl)
accelerate launch \
  --multi_gpu \
  --num_processes 8 \
  --mixed_precision bf16 \
  -m axolotl.cli.train train_qwen35_4b_lora128_8gpu.yaml
```

Or via torchrun:

```bash
torchrun \
  --nproc_per_node 8 \
  --master_port 29500 \
  -m axolotl.cli.train train_qwen35_4b_lora128_8gpu.yaml
```

---

## Training Time Estimate

Based on single-card numbers (~3.7 it/s for micro_batch=1, sequence_len=4096):

| Metric | Value |
|--------|-------|
| Single H100 full dataset (3 epochs) | ~27 hours |
| 8× H100 DDP (linear scaling) | ~3.5 hours |
| 8× H100 DDP (accounting for NVLink all-reduce) | **~4–5 hours** |
| Steps per epoch (1.5M samples, packing) | ~47,000 |
| Total steps (3 epochs) | ~141,000 |
| VRAM per GPU | ~24–26 GB (same as single card) |

> DDP distributes data across GPUs; each GPU still holds the full model. With LoRA (4.13% trainable), the gradient all-reduce payload per step is small (~780 MB adapter), so NVLink overhead is minimal.

---

## Key Differences from Single-Card Run

| | Single H100 | 8× H100 |
|---|---|---|
| Dataset | chunk_0 only (14.5k samples) | All 100 chunks (~1.5M samples) |
| Effective batch | 4 | 32 |
| Parallelism | None | DDP (data parallel) |
| Training time | ~13 min | ~4–5 hours |
| Expected final eval loss | 0.787 (epoch 1 best) | Lower (more data, better generalization) |
| Overfitting risk | High (stopped at epoch 1) | Lower (full dataset, run all 3 epochs) |

---

## Environment Checklist

```bash
# Verify NVLink topology
nvidia-smi topo -m

# Verify all 8 GPUs visible
nvidia-smi -L

# Verify NCCL (comes with PyTorch)
python3 -c "import torch; print(torch.cuda.nccl.version())"

# Install/verify flash-linear-attention (same as single-card)
pip install flash-linear-attention==0.4.1

# Set CC for triton kernel compilation
export CC=/usr/bin/gcc

# Set NCCL tuning for H100 NVLink
export NCCL_IB_DISABLE=0
export NCCL_P2P_LEVEL=NVL
```

---

## Potential Issues & Fixes

### 1. Sample packing + multi-GPU
`cu_seqlens` packing is per-GPU. Each GPU independently packs its local shard. No cross-GPU adjustment needed — Axolotl handles this automatically via `patch_qwen3_5_modeling_packing()`.

### 2. Dataset sharding
When `WORLD_SIZE=8`, Axolotl/HuggingFace Datasets auto-shards the JSONL across 8 workers using `datasets.distributed.split_dataset_by_node`. No manual sharding needed.

### 3. flash-linear-attention multi-GPU
fla 0.4.1 supports CUDA multi-GPU out of the box. The GatedDeltaNet triton kernels are per-device and don't require inter-GPU communication.

### 4. Checkpoint size
Same as single-card: adapter is ~780 MB. Full training produces 3 checkpoints × ~780 MB = ~2.4 GB adapter storage.

### 5. Learning rate scaling
With 8× larger effective batch, consider linear scaling rule: `lr = 1e-4 × 8 = 8e-4`. However for LoRA fine-tuning this is often aggressive — start with `lr = 2e-4` and monitor.

---

## Recommended Monitoring

```bash
# Watch all 8 GPU utilization
watch -n 1 nvidia-smi

# Stream training logs
tail -f /ephemeral/outputs/qwen35-4b-lora128-8gpu/trainer_log.jsonl | \
  python3 -c "import sys,json; [print(f'step={d[\"current_steps\"]} loss={d[\"train_loss\"]:.4f}') for line in sys.stdin if (d := json.loads(line)) and 'train_loss' in d]"
```

---

## References

- [Single-card experiment](./README.md) — baseline this plan builds on
- [Trained adapter (epoch 1)](https://huggingface.co/FutureMa/qwen35-4b-lora-sft) — starting point / comparison
- [Axolotl multi-GPU docs](https://github.com/axolotl-ai-cloud/axolotl#multi-gpu)
- [flash-linear-attention](https://github.com/sustcsonglin/flash-linear-attention)
- [Step-3.5-Flash-SFT dataset](https://huggingface.co/datasets/stepfun-ai/Step-3.5-Flash-SFT)
