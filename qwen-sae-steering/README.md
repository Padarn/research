# Qwen SAE Steering

Minimal local experiment for SAE-based activation steering using Qwen-Scope sparse autoencoders.

Loads a Qwen base model and its matching Qwen-Scope SAE, then performs feature steering during generation by adding a selected SAE decoder direction into the model's residual stream at a chosen layer.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
uv sync
```

## Usage

### Run steering experiment

```bash
uv run qwen-sae-steer \
  --model-id Qwen/Qwen3-1.7B-Base \
  --sae-id Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50 \
  --layer 12 \
  --feature 12345 \
  --alpha 10 \
  --prompt "Write a short explanation of Paris." \
  --max-new-tokens 80
```

### Discover active features for a prompt

```bash
uv run qwen-sae-steer \
  --model-id Qwen/Qwen3-1.7B-Base \
  --sae-id Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50 \
  --layer 12 \
  --find-features \
  --top-k 20 \
  --prompt "Write a short explanation of Paris."
```

Then steer one of the active features:

```bash
uv run qwen-sae-steer \
  --model-id Qwen/Qwen3-1.7B-Base \
  --sae-id Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50 \
  --layer 12 \
  --feature 7243 \
  --alpha 10 \
  --prompt "Write a short explanation of Paris." \
  --max-new-tokens 80
```

### List SAE tensors

```bash
uv run qwen-sae-steer \
  --sae-id Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50 \
  --list-sae-tensors
```

### Dry run (no generation)

```bash
uv run qwen-sae-steer \
  --model-id Qwen/Qwen3-1.7B-Base \
  --sae-id Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50 \
  --layer 12 \
  --feature 12345 \
  --dry-run
```

### All CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `--model-id` | `Qwen/Qwen3-1.7B-Base` | HuggingFace model ID |
| `--sae-id` | `Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50` | HuggingFace SAE repo ID |
| `--layer` | `12` | Transformer layer index to hook |
| `--feature` | `12345` | SAE feature index |
| `--alpha` | `20.0` | Steering coefficient |
| `--prompt` | `Write a short explanation of Paris.` | Input prompt |
| `--max-new-tokens` | `80` | Max tokens to generate |
| `--temperature` | `0.0` | Sampling temperature (0 = greedy) |
| `--top-p` | `1.0` | Top-p for nucleus sampling |
| `--seed` | `42` | Random seed |
| `--device` | `auto` | `auto`, `cpu`, `cuda`, or `mps` |
| `--dtype` | `auto` | `auto`, `float32`, `float16`, `bfloat16` |
| `--load-in-4bit` | — | Load model in 4-bit quantization (requires `pip install bitsandbytes`) |
| `--load-in-8bit` | — | Load model in 8-bit quantization (requires `pip install bitsandbytes`) |
| `--normalize-vector` | `false` | Normalize the feature vector before steering |
| `--position` | `last` | `last` or `all` token positions |
| `--list-sae-tensors` | — | Print SAE tensor names/shapes and exit |
| `--dry-run` | — | Load model and SAE, print info, skip generation |
| `--find-features` | — | Run encoder on prompt, print top active feature IDs |
| `--top-k` | `20` | Number of top features to show in find-features mode |

## How it works

1. Loads the Qwen base model and tokenizer via Transformers.
2. Downloads the Qwen-Scope SAE weights from HuggingFace.
3. Infers the decoder weight matrix from the SAE (searching for keys like `W_dec`, `decoder.weight`, etc.).
4. Extracts the unit decoder vector for the chosen feature index.
5. Hooks the output of `model.model.layers[layer_index]`.
6. At each forward pass during generation, adds `alpha * decoder_vector` to the residual stream hidden state.
7. Generates baseline (no steering) and steered output for comparison.

**Position modes:**
- `last` — adds the steering vector only to the last token position (recommended with KV-cache generation).
- `all` — adds the steering vector to every token position.

## Important caveats

- This is an **experimental interpretability/steering demo**. It is not guaranteed to reproduce Qwen-Scope's exact behavior.
- **Feature IDs are not automatically meaningful.** To steer usefully, you need to know a feature index from the Qwen-Scope dashboards or from inspecting activations yourself.
- **Alpha may need tuning** and can easily produce degraded output if too large. Start with values like 1, 3, 10, 30.
- Try several layers; the feature/layer pairing matters significantly.
- On Apple Silicon, MPS may work but CPU fallback is supported.
- If model loading fails because of memory, try `--device cpu --dtype float32` or use a smaller model.

## Running on larger models

Larger models are supported by swapping `--model-id` and `--sae-id`. The SAE naming convention is `Qwen/SAE-Res-{MODEL}-W{width}K-L{start}_{end}`.

### Available model/SAE combos

| Model | SAE | VRAM (bf16) |
|---|---|---|
| `Qwen/Qwen3.5-2B-Base` | `Qwen/SAE-Res-Qwen3.5-2B-Base-W32K-L0_50` | ~4 GB |
| `Qwen/Qwen3-8B-Base` | `Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50` | ~16 GB |
| `Qwen/Qwen3.5-9B-Base` | `Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50` | ~18 GB |
| `Qwen/Qwen3.5-27B` | `Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50` | ~54 GB |
| `Qwen/Qwen3.5-35B-A3B` | `Qwen/SAE-Res-Qwen3.5-35B-A3B-Base-W128K-L0_100` | ~70 GB (3B active) |
| `Qwen/Qwen3-30B-A3B` | `Qwen/SAE-Res-Qwen3-30B-A3B-Base-W128K-L0_100` | ~60 GB (3B active) |

### Running 8B models on a single consumer GPU (24 GB)

```bash
uv run qwen-sae-steer \
  --model-id Qwen/Qwen3-8B-Base \
  --sae-id Qwen/SAE-Res-Qwen3-8B-Base-W64K-L0_50 \
  --layer 16 --feature 12345 --alpha 10
```

### Running 27B models with quantization (fits ~18 GB)

```bash
uv sync --extra quantize   # install bitsandbytes

uv run qwen-sae-steer \
  --model-id Qwen/Qwen3.5-27B \
  --sae-id Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50 \
  --layer 24 --feature 12345 --alpha 10 --load-in-4bit
```

### Running 27B / 35B models on multi-GPU (e.g. 2x A100-40GB)

No special flags needed — `device_map="auto"` handles tensor parallelism automatically:

```bash
uv run qwen-sae-steer \
  --model-id Qwen/Qwen3.5-27B \
  --sae-id Qwen/SAE-Res-Qwen3.5-27B-W80K-L0_50 \
  --layer 24 --feature 12345 --alpha 10
```

For Qwen MoE models (35B-A3B, 30B-A3B), only 3B parameters are active per forward pass, so VRAM usage is closer to the total parameter count (storing all experts) but computation is lightweight.

### Finding the right layer for larger models

The SAE repo names encode the layer range (e.g., `L0_50` means trained on layers 0–50). For Qwen-Scope SAEs, try a layer in the middle of the SAE's range:
- `W32K-L0_50` → try layer 12–25
- `W64K-L0_50` → try layer 12–25  
- `W80K-L0_50` → try layer 12–25
- `W128K-L0_100` → try layer 24–50

## TODO

- Verify exact hook-point alignment against Qwen-Scope paper/config (currently hooks the output of `model.model.layers[layer]`, which corresponds to the residual stream at that layer).
- Support multi-feature steering (adding multiple feature directions at once).