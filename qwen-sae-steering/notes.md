# Notes

## 2025-05-03: Initial project setup

- Created project structure under `qwen-sae-steering/`
- `pyproject.toml` with uv-compatible config, console script entry point
- `steer.py` implementing full CLI with all requested flags
- SAE loading via `huggingface_hub.snapshot_download` + safetensors
- Dynamic decoder matrix discovery (searches W_dec, decoder.weight, etc.)
- Feature vector extraction handles both [n_features, hidden_size] and [hidden_size, n_features] orientations
- Forward hook on transformer layer output, handles both tensor and tuple outputs
- Clones hidden states before modification (no in-place mutation)
- Position modes: `last` (adds to last token) and `all` (adds to all tokens)
- Baseline vs steered generation comparison
- Sanity logs printed for model hidden size, decoder shape, vector norm, hook module, device/dtype
- `--list-sae-tensors` mode for inspecting SAE weight names/shapes
- `--dry-run` mode for loading model+SAE without generation

### Design notes
- Hook is placed on `model.model.layers[layer]` output. This is the residual stream at that layer. Qwen-Scope SAEs are trained on residual-stream activations, so this should be the correct hook point. TODO: verify against official config.
- For KV-cache generation, the hook fires on each new token. `position=last` adds steering only to the last position, which is the newly generated token. This is the recommended default.
- Deterministic generation by default (temperature=0 = greedy decoding). Seed is used when temperature > 0.

### Steering position modes

- **`last`**: adds `alpha * vec` only to `hidden[:, -1, :]` (the most recent token). Steers what the model writes next without distorting past tokens. Safer default for KV-cache generation.
- **`all`**: adds `alpha * vec` to every token position at every forward pass. During generation with KV-cache, the hook fires on every step, so already-steered tokens from previous steps get steered again — this compounds and can produce stronger/weirder effects.

## 2025-05-03: Added encoder activation capture mode

- `--find-features` flag runs the SAE encoder on the prompt at a given layer
- Loads W_enc (encoder.weight), b_enc (encoder.bias), b_dec (decoder.bias) from SAE weights
- Captures residual stream via `output_hidden_states=True`
- Computes `ReLU(centered @ W_enc + b_enc)` where `centered = residual - b_dec` if b_dec exists
- Handles both [hidden, n_feat] and [n_feat, hidden] W_enc orientations
- Prints top-k active feature IDs and activation values for the last token
- `--top-k` controls how many features to show (default 20)

### Usage workflow

1. `--find-features --top-k 20 --prompt "your prompt"` → discover active features
 2. `--feature 7243 --alpha 10` → steer a known-active feature
 3. Tune `--alpha`, `--layer`, `--position` from there

## 2025-05-03: Added tests and fixed bugs

- Added `tests/test_steer.py` with 41 unit tests covering all pure functions
- Fixed `find_bias` fuzzy matching: dots now stripped from both key and search name
- Fixed dtype mismatch in `encode_activations`: encoder weights now cast to residual dtype/device
- Dev dependency: `pytest>=8.0` in `[dependency-groups] dev`
- Run with: `uv run pytest tests/ -v`

### Bugs found via tests

- `encode_activations` crashed on MPS because encoder weights (float32) didn't match residual dtype (float16). Fixed by adding `.to(centered.dtype).to(centered.device)` on the weight matrix.
- `find_bias` fuzzy matching didn't strip dots from key, so `"decoder.bias"` wouldn't match `"some.package.decoder.bias"`. Fixed by also stripping dots from `k_low`.