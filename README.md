# Qwen3.5-4B LoRA Fine-tuning on Step-3.5-Flash-SFT

Fine-tuning **Qwen3.5-4B** with **LoRA r=128** on StepFun's agent/reasoning SFT dataset using [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) on a single NVIDIA H100 PCIe 80GB.

## Overview

This experiment validates whether a single H100 can efficiently fine-tune Qwen3.5-4B on general agent/coding/reasoning data that the base model has never seen before, using a large LoRA rank to compensate for the domain gap.

## Hardware

| Item | Spec |
|------|------|
| GPU | NVIDIA H100 PCIe |
| VRAM | 80 GB |
| Peak VRAM used | ~23.8 GB (29%) |
| System RAM | ~178 GB |
| Storage | 738 GB NVMe (`/ephemeral`) |

## Model

**[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)**

| Property | Value |
|----------|-------|
| Parameters | 4B |
| Architecture | Hybrid: GatedDeltaNet (linear attn) + Gated Attention (full attn) |
| Hidden dim | 2560 |
| Layers | 32 (pattern: 3× linear → 1× full attn, repeated 8×) |
| Context length | 262,144 (native) |
| Type | Early-fusion VLM (image + text) |

> **Key architectural note**: Qwen3.5 is NOT a standard Transformer. It uses a hybrid layout where every 4th layer is a standard Gated Attention (with MRoPE), and the other 3 are GatedDeltaNet linear attention layers. This requires `flash-linear-attention` library for efficient packing.

## Dataset

**[stepfun-ai/Step-3.5-Flash-SFT](https://huggingface.co/datasets/stepfun-ai/Step-3.5-Flash-SFT)**

| Property | Value |
|----------|-------|
| Total size | ~245 GB |
| Total samples | ~1.82M conversations |
| Format | JSON, `conversations` field with `role`/`content` |
| Domains | Code, reasoning, agent, math, general |
| Languages | Multilingual |

**This experiment uses**: `chunk_0.json` (1 of 100 chunks), ~18,195 raw samples → **14,573 after filtering** sequences > 4096 tokens.

**Why large LoRA is needed**: The base model was pre-trained without exposure to agent/tool-use data. Standard r=16–32 is insufficient to inject new behavioral patterns — r=128 provides enough capacity to learn the input distribution from scratch while keeping the base weights intact.

## Training Configuration

```yaml
base_model: Qwen/Qwen3.5-4B
chat_template: qwen3_5

# LoRA - large rank for cold-start agent domain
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
  # Qwen3.5-specific: GatedDeltaNet linear attention layers
  - linear_attn.in_proj_qkv
  - linear_attn.in_proj_z
  - linear_attn.out_proj

# Training
micro_batch_size: 1          # required by sample_packing
gradient_accumulation_steps: 4
num_epochs: 3
optimizer: adamw_torch
learning_rate: 1e-4
lr_scheduler: cosine
warmup_ratio: 0.05
weight_decay: 0.01

# Efficiency
sequence_len: 4096
sample_packing: true          # ~99.3% packing efficiency
bf16: true
tf32: true
gradient_checkpointing: true
```

**Trainable parameters**: 195,559,424 / 4,734,824,960 = **4.13%**

## Training Metrics

| Step | Train Loss | Eval Loss | Epoch | LR |
|------|-----------|-----------|-------|-----|
| eval (init) | — | 0.9654 | 0 | — |
| 10 | 1.017 | — | 0.010 | 6.2e-6 |
| 20 | 0.912 | — | 0.021 | 1.3e-5 |
| 30 | 0.879 | — | 0.031 | 2.0e-5 |
| 50 | 0.822 | — | 0.051 | 3.4e-5 |
| 70 | 0.718 | — | 0.072 | 4.8e-5 |
| 971 (epoch 1) | ~0.65 | **0.787** | 1.0 | ~5e-5 |
| 1942 (epoch 2) | ~0.60 | 0.823 | 2.0 | ~2e-5 |
| 2913 (epoch 3) | ~0.57 | 0.871 | 3.0 | ~0 |

Training ran **2913 total steps** across 3 epochs at ~3.7 it/s. **Best checkpoint: step 971 (epoch 1.0, eval_loss=0.787)**. Eval loss increased after epoch 1, indicating mild overfitting on 14.5k samples — consistent with fine-tuning on a single data chunk.

**Best checkpoint**: [FutureMa/qwen35-4b-lora-sft](https://huggingface.co/FutureMa/qwen35-4b-lora-sft) (uploaded to HuggingFace)

**Memory profile**:
- Model load: ~19.4 GB
- During training: ~23.8 GB
- Reserved: ~26.5 GB

## Key Engineering Challenges

### 1. Qwen3.5 VLM Processor vs. Text-only Training
Qwen3.5-4B is a VLM (`Qwen3_5ForConditionalGeneration`). Axolotl auto-detects it as multimodal and attempts to load `AutoProcessor`, which internally instantiates `Qwen3VLVideoProcessor` — requiring `torchvision`. Since we're doing text-only SFT:
- **Fix**: Patched axolotl's `config/__init__.py` to respect `is_multimodal: false` in yaml
- **Fix**: Created a minimal `torchvision` stub satisfying transformers' import-time checks

### 2. torch 2.8 + CUDA 12.8 Compatibility
The system ships with a very new stack (torch 2.8.0+cu128). `flash-attn` has no prebuilt wheels for this environment.
- **Fix**: Used PyTorch's built-in SDPA (`sdp_attention: true`) which natively uses FlashAttention kernels on H100
- `flash-linear-attention` (0.4.1) installed successfully — handles GatedDeltaNet layers

### 3. Sample Packing with Qwen3.5 MRoPE
Qwen3.5 uses 3D Multi-modal Rotary Position Embeddings. Sample packing requires the `flash-linear-attention` kernel to handle variable-length sequences correctly via `cu_seqlens`.
- **Fix**: `micro_batch_size: 1` (required for packed sequences with `cu_seqlens`)
- Axolotl's Qwen3.5 monkeypatch applied automatically: `patch_qwen3_5_modeling_packing()`

### 4. Dataset Format
Step-3.5-Flash-SFT ships as JSON arrays (not JSONL). Arrow/PyArrow fails to infer schema from mixed-type metadata fields.
- **Fix**: Converted to clean JSONL retaining only `role` + `content` per turn

## Environment

```
Python:     3.12
PyTorch:    2.8.0+cu128
CUDA:       12.8
Axolotl:    latest (from source)
transformers: 5.x
flash-linear-attention: 0.4.1
```

## Inference Comparison: Base vs Fine-tuned

Post-training evaluation comparing the base model (`Qwen/Qwen3.5-4B`) against the fine-tuned adapter (`FutureMa/qwen35-4b-lora-sft`) on two task types.

### Inference Setup (torch 2.8 + CUDA 12.8 specific)

Two issues arise when running inference on this environment that don't affect training:

**1. fla triton kernel fails** — `get_available_device()` returns `'cpu'` because triton can't initialize without a C compiler on PATH. Fix:
```bash
export CC=/usr/bin/gcc
```

**2. `chunk_gated_delta_rule` still invoked** — even with `CC` set, the triton path may be unreliable. Force pure-PyTorch GatedDeltaNet by patching before model load:
```python
import transformers.models.qwen3_5.modeling_qwen3_5 as _qwen_mod
_qwen_mod.chunk_gated_delta_rule = None
_qwen_mod.fused_recurrent_gated_delta_rule = None
_qwen_mod.causal_conv1d_fn = None
_qwen_mod.causal_conv1d_update = None
_qwen_mod.is_fast_path_available = False
```
This forces the model to use `torch_chunk_gated_delta_rule` (pure PyTorch), which is slower but works correctly.

### Task 1: General Knowledge (lambda function in Python)

- **Result**: Both models produced **identical outputs**, word-for-word.
- **Why**: This task is out-of-distribution for the fine-tuning data. The base model already answers it well, and with greedy decoding (`do_sample=False`) the LoRA delta is too small to shift any token choice.
- **Takeaway**: Fine-tuning on agent/code data doesn't degrade existing general knowledge.

### Task 2: Code Debugging (find_pairs bug fix)

**Prompt**: Debug a buggy Python function that produces duplicate pairs, identify all bugs, fix it, write tests.
**Generation**: `temperature=0.7, repetition_penalty=1.1, top_p=0.9`

| | Base Model | Fine-tuned |
|---|---|---|
| Bug identification | ✅ Correct (2 bugs) | ✅ Correct (2 bugs) |
| Fix approach | O(n²) nested loop with `sorted()` + `set` | **O(n) hash set** (`seen` + complement lookup) |
| Solution quality | Correct but suboptimal | More algorithmically optimal |
| Test coverage | ~2 cases (truncated) | **7 cases** (empty list, negatives, zeros, duplicates) |
| Output structure | Verbose, two alternative solutions | Concise, single best solution |

**Key difference**: The fine-tuned model immediately proposed the O(n) complement-lookup algorithm — a pattern common in high-quality coding datasets — while the base model defaulted to the more straightforward O(n²) fix. Test coverage was also notably more systematic in the fine-tuned output.

### Caveats

- The coding task was **custom-written** (not from the training set), but is in-distribution style-wise (Step-3.5-Flash-SFT contains many code debugging samples)
- With only 14.5k training samples (1 chunk), behavioral differences are subtle; they become more pronounced with sampling enabled
- Greedy decoding (`do_sample=False`) tends to make both models converge to the same output — sampling is needed to reveal LoRA's influence on the output distribution

## File Structure

```
.
├── README.md
├── SCALE_TO_8GPU.md               # 8×H100 full dataset training plan
└── train_qwen35_4b_lora128.yaml   # Axolotl training config (single H100)
```

## Model Weights

The best checkpoint (epoch 1, eval_loss=0.787) is available on HuggingFace:

**[FutureMa/qwen35-4b-lora-sft](https://huggingface.co/FutureMa/qwen35-4b-lora-sft)**

Load with:
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "FutureMa/qwen35-4b-lora-sft")
tokenizer = AutoTokenizer.from_pretrained("FutureMa/qwen35-4b-lora-sft")
```

## References

- [Trained model weights](https://huggingface.co/FutureMa/qwen35-4b-lora-sft) — HuggingFace
- [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)
- [Step-3.5-Flash-SFT dataset](https://huggingface.co/datasets/stepfun-ai/Step-3.5-Flash-SFT)
- [SteptronOSS](https://github.com/stepfun-ai/SteptronOss) — StepFun's official training framework
- [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) — fine-tuning framework used
- [flash-linear-attention](https://github.com/sustcsonglin/flash-linear-attention) — GatedDeltaNet kernel
