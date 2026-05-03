import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file


@dataclass
class SAEInfo:
    decoder_matrix: torch.Tensor
    key_used: str
    shape: tuple[int, ...]


def resolve_device(device_flag: str) -> torch.device:
    if device_flag == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_flag)


def resolve_dtype(dtype_flag: str, device: torch.device) -> torch.dtype:
    if dtype_flag == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if device.type == "mps":
            return torch.float16
        return torch.float32
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return mapping[dtype_flag]


def load_sae_weights(sae_id: str) -> dict[str, torch.Tensor]:
    cache_dir = snapshot_download(sae_id)
    cache_path = Path(cache_dir)

    safetensor_files = sorted(cache_path.glob("*.safetensors"))
    if safetensor_files:
        weights = {}
        for f in safetensor_files:
            weights.update(load_file(str(f)))
        return weights

    pt_files = sorted(cache_path.glob("*.pt")) + sorted(cache_path.glob("*.bin"))
    if pt_files:
        weights = {}
        for f in pt_files:
            weights.update(torch.load(str(f), map_location="cpu", weights_only=True))
        return weights

    raise FileNotFoundError(f"No .safetensors, .pt, or .bin files found in {cache_dir}")


def find_decoder_matrix(weights: dict[str, torch.Tensor], hidden_size: int) -> SAEInfo:
    preferred_keys = ["W_dec", "decoder.weight", "W_dec.weight"]
    for key in preferred_keys:
        if key in weights:
            tensor = weights[key]
            if tensor.dim() == 2:
                return SAEInfo(decoder_matrix=tensor, key_used=key, shape=tuple(tensor.shape))

    dec_keys = [
        k for k in weights
        if any(tok in k.lower() for tok in ("dec", "w_dec"))
        and weights[k].dim() == 2
    ]
    for key in dec_keys:
        tensor = weights[key]
        if tensor.dim() == 2:
            return SAEInfo(decoder_matrix=tensor, key_used=key, shape=tuple(tensor.shape))

    print("Could not find decoder matrix. Available tensors:")
    for k, v in weights.items():
        print(f"  {k}: {tuple(v.shape)}")
    raise RuntimeError("No decoder matrix found in SAE weights")


def extract_feature_vector(sae_info: SAEInfo, feature_idx: int, hidden_size: int, normalize: bool) -> torch.Tensor:
    mat = sae_info.decoder_matrix
    shape = mat.shape

    if shape[0] == hidden_size and shape[1] > shape[0]:
        vec = mat[:, feature_idx].clone()
    elif shape[1] == hidden_size and shape[0] > shape[1]:
        vec = mat[feature_idx, :].clone()
    elif shape[0] == hidden_size and shape[1] == hidden_size:
        print(f"WARNING: decoder matrix is square ({shape}). Assuming [n_features, hidden_size] orientation.")
        vec = mat[feature_idx, :].clone()
    else:
        print(f"WARNING: decoder matrix shape {shape} doesn't match hidden_size {hidden_size}. Trying [n_features, hidden_size].")
        vec = mat[feature_idx, :].clone()

    if normalize:
        norm = vec.norm()
        if norm > 0:
            vec = vec / norm
        else:
            print("WARNING: feature vector has zero norm, skipping normalization.")

    return vec


def find_encoder_matrix(weights: dict[str, torch.Tensor]) -> tuple[torch.Tensor, str]:
    preferred = ["W_enc", "encoder.weight", "W_enc.weight"]
    for key in preferred:
        if key in weights and weights[key].dim() == 2:
            return weights[key], key
    for k, v in weights.items():
        k_low = k.lower()
        if ("enc" in k_low or "w_enc" in k_low) and v.dim() == 2:
            return v, k
    return None, ""


def find_bias(weights: dict[str, torch.Tensor], bias_names: list[str]) -> torch.Tensor:
    for key in bias_names:
        if key in weights and weights[key].dim() == 1:
            return weights[key]
    for k, v in weights.items():
        k_low = k.lower().replace(".", "")
        for name in bias_names:
            name_low = name.lower().replace(".", "")
            if name_low in k_low and v.dim() == 1:
                return v
    return None


def encode_activations(
    residual: torch.Tensor,
    w_enc: torch.Tensor,
    b_enc: torch.Tensor | None,
    b_dec: torch.Tensor | None,
    hidden_size: int,
) -> torch.Tensor:
    centered = residual.clone()
    if b_dec is not None:
        centered = centered - b_dec.to(centered.dtype).to(centered.device)

    if w_enc.shape[0] == hidden_size:
        raw = centered @ w_enc.to(centered.dtype).to(centered.device)
    elif w_enc.shape[1] == hidden_size:
        raw = centered @ w_enc.T.to(centered.dtype).to(centered.device)
    else:
        raise ValueError(f"Encoder weight shape {w_enc.shape} doesn't match hidden_size {hidden_size}")

    if b_enc is not None:
        raw = raw + b_enc.to(raw.dtype).to(raw.device)

    return torch.relu(raw)


def capture_residual_at_layer(model, tokenizer, prompt: str, layer_idx: int, device: torch.device) -> torch.Tensor:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    if hasattr(outputs, "hidden_states") and outputs.hidden_states:
        return outputs.hidden_states[layer_idx].clone()
    raise RuntimeError("Model did not return hidden_states")


def _get_model_kwargs(args, device, dtype):
    kwargs = {"trust_remote_code": True}

    if args.load_in_4bit or args.load_in_8bit:
        if args.load_in_4bit:
            kwargs["load_in_4bit"] = True
            kwargs["bnb_4bit_compute_dtype"] = dtype
        else:
            kwargs["load_in_8bit"] = True
        kwargs["device_map"] = "auto"
    else:
        kwargs["torch_dtype"] = dtype
        kwargs["device_map"] = "auto" if device.type == "cuda" else device

    return kwargs


def find_features_cmd(args) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    print(f"Model:       {args.model_id}")
    print(f"SAE:         {args.sae_id}")
    print(f"Device:      {device}")
    print(f"Dtype:       {dtype}")
    print(f"Layer:       {args.layer}")
    print(f"Top-K:       {args.top_k}")

    print(f"\nLoading tokenizer: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model: {args.model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, **_get_model_kwargs(args, device, dtype),
    )
    model.eval()

    hidden_size = model.config.hidden_size
    num_layers = len(find_transformer_layers(model))
    print(f"Model hidden_size: {hidden_size}, layers: {num_layers}")

    if args.layer < 0 or args.layer >= num_layers:
        raise ValueError(f"Layer index {args.layer} out of range [0, {num_layers - 1}]")

    print(f"\nLoading SAE: {args.sae_id}")
    weights = load_sae_weights(args.sae_id)

    sae_info = find_decoder_matrix(weights, hidden_size)
    print(f"Decoder key:   {sae_info.key_used}")
    print(f"Decoder shape: {sae_info.shape}")

    w_enc, enc_key = find_encoder_matrix(weights)
    if w_enc is None:
        print("ERROR: Could not find encoder matrix. Available tensors:")
        for k, v in sorted(weights.items()):
            print(f"  {k}: shape={tuple(v.shape)}")
        return

    print(f"Encoder key:   {enc_key}")
    print(f"Encoder shape: {w_enc.shape}")

    b_enc = find_bias(weights, ["b_enc", "encoder.bias", "b_enc.bias"])
    b_dec = find_bias(weights, ["b_dec", "decoder.bias", "b_dec.bias"])

    if b_enc is not None:
        print(f"Encoder bias:  shape={tuple(b_enc.shape)}")
    if b_dec is not None:
        print(f"Decoder bias:  shape={tuple(b_dec.shape)}")

    residual = capture_residual_at_layer(model, tokenizer, args.prompt, args.layer, device)
    print(f"\nResidual at layer {args.layer}: shape={tuple(residual.shape)}")

    latents = encode_activations(residual, w_enc, b_enc, b_dec, hidden_size)
    latents = latents[0, -1, :]  # last token

    n_active = (latents > 0).sum().item()
    print(f"Active features (last token): {n_active} / {latents.shape[0]}")

    top_vals, top_ids = torch.topk(latents, k=min(args.top_k, latents.shape[0]))
    print(f"\nTop {args.top_k} features for prompt: \"{args.prompt}\"")
    print(f"{'Feature':>10}  {'Activation':>12}")
    print("-" * 26)
    for i, val in zip(top_ids.tolist(), top_vals.tolist()):
        print(f"{i:>10}  {val:>12.6f}")


def find_transformer_layers(model) -> list:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return list(model.model.layers)
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return list(model.transformer.h)
    if hasattr(model, "model") and hasattr(model.model, "encoder") and hasattr(model.model.encoder, "layer"):
        return list(model.model.encoder.layer)
    print("Could not find transformer layers. Module tree:")
    for name, _ in model.named_modules():
        if name.count(".") <= 2:
            print(f"  {name}")
    raise RuntimeError("Cannot identify transformer layer list in model")


def get_layer_attr(model) -> str:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return "model.model.layers"
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return "model.transformer.h"
    raise RuntimeError("Cannot identify layer attribute path")


def make_steering_hook(steering_vector: torch.Tensor, alpha: float, position: str):
    def hook_fn(module, input, output):
        if isinstance(output, tuple):
            hidden = output[0]
            rest = output[1:]
        else:
            hidden = output
            rest = None

        hidden = hidden.clone()

        if position == "last":
            hidden[:, -1, :] = hidden[:, -1, :] + alpha * steering_vector.to(hidden.device, hidden.dtype)
        else:
            hidden = hidden + alpha * steering_vector.to(hidden.device, hidden.dtype)

        if rest is not None:
            return (hidden,) + rest
        return hidden

    return hook_fn


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int, temperature: float, top_p: float, seed: int, device: torch.device) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
    }
    if temperature > 0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    if temperature > 0 and seed >= 0:
        torch.manual_seed(seed)

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    input_len = inputs["input_ids"].shape[1]
    new_ids = output_ids[0, input_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True)


def list_sae_tensors(sae_id: str) -> None:
    print(f"Downloading / locating SAE: {sae_id}")
    weights = load_sae_weights(sae_id)
    print(f"Found {len(weights)} tensor(s):\n")
    for k, v in sorted(weights.items()):
        print(f"  {k}: shape={tuple(v.shape)}, dtype={v.dtype}")


def dry_run(args) -> None:
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    print(f"Model:       {args.model_id}")
    print(f"SAE:         {args.sae_id}")
    print(f"Device:      {device}")
    print(f"Dtype:       {dtype}")
    print(f"Layer:       {args.layer}")
    print(f"Feature:     {args.feature}")
    print(f"Alpha:       {args.alpha}")
    print(f"Normalize:   {args.normalize_vector}")
    print(f"Position:    {args.position}")

    print(f"\nLoading model: {args.model_id}")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, **_get_model_kwargs(args, device, dtype),
    )
    model.eval()

    hidden_size = model.config.hidden_size
    print(f"Model hidden_size: {hidden_size}")

    layers = find_transformer_layers(model)
    layer_attr = get_layer_attr(model)
    print(f"Found {len(layers)} layers via {layer_attr}")

    print(f"\nLoading SAE: {args.sae_id}")
    weights = load_sae_weights(args.sae_id)
    sae_info = find_decoder_matrix(weights, hidden_size)
    print(f"Decoder key:   {sae_info.key_used}")
    print(f"Decoder shape: {sae_info.shape}")

    vec = extract_feature_vector(sae_info, args.feature, hidden_size, False)
    print(f"Feature {args.feature} vector norm: {vec.norm().item():.6f}")

    hook_module = f"{layer_attr}[{args.layer}]"
    print(f"Hook module:   {hook_module}")
    print("\nDry run complete. No generation performed.")


def main():
    parser = argparse.ArgumentParser(description="SAE-based activation steering for Qwen models")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--sae-id", type=str, default="Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50")
    parser.add_argument("--layer", type=int, default=12)
    parser.add_argument("--feature", type=int, default=12345)
    parser.add_argument("--alpha", type=float, default=20.0)
    parser.add_argument("--prompt", type=str, default="Write a short explanation of Paris.")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--load-in-4bit", action="store_true", help="Load model in 4-bit quantization (requires bitsandbytes)")
    parser.add_argument("--load-in-8bit", action="store_true", help="Load model in 8-bit quantization (requires bitsandbytes)")
    parser.add_argument("--normalize-vector", type=str, default="false", choices=["true", "false"])
    parser.add_argument("--position", type=str, default="last", choices=["last", "all"])
    parser.add_argument("--list-sae-tensors", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--find-features", action="store_true")
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    if args.load_in_4bit and args.load_in_8bit:
        parser.error("Cannot use both --load-in-4bit and --load-in-8bit")

    args.normalize_vector = args.normalize_vector == "true"

    if args.list_sae_tensors:
        list_sae_tensors(args.sae_id)
        return

    if args.dry_run:
        dry_run(args)
        return

    if args.find_features:
        find_features_cmd(args)
        return

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    print(f"Model:       {args.model_id}")
    print(f"SAE:         {args.sae_id}")
    print(f"Device:      {device}")
    print(f"Dtype:       {dtype}")

    if args.load_in_4bit:
        print("Quantization: 4-bit")
    elif args.load_in_8bit:
        print("Quantization: 8-bit")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\nLoading tokenizer: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model: {args.model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id, **_get_model_kwargs(args, device, dtype),
    )
    model.eval()

    hidden_size = model.config.hidden_size
    print(f"Model hidden_size: {hidden_size}")

    layers = find_transformer_layers(model)
    layer_attr = get_layer_attr(model)
    print(f"Found {len(layers)} layers via {layer_attr}")

    if args.layer < 0 or args.layer >= len(layers):
        raise ValueError(f"Layer index {args.layer} out of range [0, {len(layers) - 1}]")

    target_layer = layers[args.layer]

    print(f"\nLoading SAE: {args.sae_id}")
    weights = load_sae_weights(args.sae_id)
    sae_info = find_decoder_matrix(weights, hidden_size)
    print(f"Decoder key:   {sae_info.key_used}")
    print(f"Decoder shape: {sae_info.shape}")

    vec = extract_feature_vector(sae_info, args.feature, hidden_size, args.normalize_vector)
    print(f"Feature {args.feature} vector norm (normalize={args.normalize_vector}): {vec.norm().item():.6f}")

    hook_module = f"{layer_attr}[{args.layer}]"
    print(f"Hook module:   {hook_module}")

    print("\n--- Baseline generation (no steering) ---")
    baseline = generate_text(model, tokenizer, args.prompt, args.max_new_tokens, args.temperature, args.top_p, args.seed, device)
    print(baseline)

    hook_fn = make_steering_hook(vec, args.alpha, args.position)
    handle = target_layer.register_forward_hook(hook_fn)

    print(f"\n--- Steered generation (feature={args.feature}, alpha={args.alpha}, position={args.position}, layer={args.layer}) ---")
    steered = generate_text(model, tokenizer, args.prompt, args.max_new_tokens, args.temperature, args.top_p, args.seed, device)
    print(steered)

    handle.remove()


if __name__ == "__main__":
    main()