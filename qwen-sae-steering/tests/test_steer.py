"""Tests for qwen_sae_steering.steer — pure functions only, no model downloads."""

import pytest
import torch

from qwen_sae_steering.steer import (
    SAEInfo,
    encode_activations,
    extract_feature_vector,
    find_bias,
    find_decoder_matrix,
    find_encoder_matrix,
    make_steering_hook,
    resolve_device,
    resolve_dtype,
)


# ── resolve_device ──────────────────────────────────────────────────────────

def test_resolve_device_explicit_cpu():
    dev = resolve_device("cpu")
    assert dev.type == "cpu"


def test_resolve_device_explicit_cuda():
    dev = resolve_device("cuda")
    assert dev.type == "cuda"


def test_resolve_device_explicit_mps():
    dev = resolve_device("mps")
    assert dev.type == "mps"


def test_resolve_device_auto_is_valid():
    dev = resolve_device("auto")
    assert dev.type in ("cpu", "cuda", "mps")


# ── resolve_dtype ───────────────────────────────────────────────────────────

def test_resolve_dtype_explicit_float32():
    assert resolve_dtype("float32", torch.device("cpu")) == torch.float32


def test_resolve_dtype_explicit_float16():
    assert resolve_dtype("float16", torch.device("cpu")) == torch.float16


def test_resolve_dtype_explicit_bfloat16():
    assert resolve_dtype("bfloat16", torch.device("cpu")) == torch.bfloat16


def test_resolve_dtype_auto_cpu():
    assert resolve_dtype("auto", torch.device("cpu")) == torch.float32


# ── find_decoder_matrix ─────────────────────────────────────────────────────

def test_find_decoder_by_w_dec_key():
    mat = torch.randn(32768, 2048)
    weights = {"W_dec": mat}
    info = find_decoder_matrix(weights, hidden_size=2048)
    assert info.key_used == "W_dec"
    assert info.shape == (32768, 2048)
    assert torch.equal(info.decoder_matrix, mat)


def test_find_decoder_by_decoder_weight_key():
    mat = torch.randn(2048, 32768)
    weights = {"decoder.weight": mat}
    info = find_decoder_matrix(weights, hidden_size=2048)
    assert info.key_used == "decoder.weight"
    assert info.shape == (2048, 32768)


def test_find_decoder_fuzzy_match():
    mat = torch.randn(1000, 256)
    weights = {"my_package.decoder.W_dec": mat, "encoder.weight": torch.randn(256, 1000)}
    info = find_decoder_matrix(weights, hidden_size=256)
    assert info.shape == (1000, 256)


def test_find_decoder_prefers_exact_match_over_fuzzy():
    mat_exact = torch.randn(100, 64)
    mat_fuzzy = torch.randn(100, 64)
    weights = {"some_dec_key": mat_fuzzy, "decoder.weight": mat_exact}
    info = find_decoder_matrix(weights, hidden_size=64)
    assert info.key_used == "decoder.weight"
    assert torch.equal(info.decoder_matrix, mat_exact)


def test_find_decoder_raises_on_missing():
    weights = {"encoder.weight": torch.randn(256, 1000)}
    try:
        find_decoder_matrix(weights, hidden_size=256)
        assert False, "Expected RuntimeError"
    except RuntimeError:
        pass

def test_find_decoder_skips_1d_tensors():
    mat = torch.randn(100, 64)
    weights = {"W_dec": mat, "decoder.bias": torch.randn(64)}  
    info = find_decoder_matrix(weights, hidden_size=64)
    assert info.key_used == "W_dec"


# ── extract_feature_vector ──────────────────────────────────────────────────

def test_extract_vector_features_first_dim():
    mat = torch.randn(32768, 2048)
    info = SAEInfo(decoder_matrix=mat, key_used="W_dec", shape=(32768, 2048))
    vec = extract_feature_vector(info, feature_idx=5, hidden_size=2048, normalize=False)
    assert vec.shape == (2048,)
    assert torch.equal(vec, mat[5, :])


def test_extract_vector_features_second_dim():
    mat = torch.randn(2048, 32768)
    info = SAEInfo(decoder_matrix=mat, key_used="decoder.weight", shape=(2048, 32768))
    vec = extract_feature_vector(info, feature_idx=7, hidden_size=2048, normalize=False)
    assert vec.shape == (2048,)
    assert torch.equal(vec, mat[:, 7])


def test_extract_vector_square_matrix():
    mat = torch.randn(2048, 2048)
    info = SAEInfo(decoder_matrix=mat, key_used="W_dec", shape=(2048, 2048))
    vec = extract_feature_vector(info, feature_idx=3, hidden_size=2048, normalize=False)
    assert vec.shape == (2048,)
    assert torch.equal(vec, mat[3, :])


def test_extract_vector_with_normalize():
    mat = 3.0 * torch.ones(32768, 2048)
    info = SAEInfo(decoder_matrix=mat, key_used="W_dec", shape=(32768, 2048))
    vec = extract_feature_vector(info, feature_idx=0, hidden_size=2048, normalize=True)
    assert vec.shape == (2048,)
    assert vec.norm().item() == pytest.approx(1.0, abs=1e-4)


def test_extract_vector_zero_norm_normalize():
    mat = torch.zeros(100, 64)
    info = SAEInfo(decoder_matrix=mat, key_used="W_dec", shape=(100, 64))
    vec = extract_feature_vector(info, feature_idx=0, hidden_size=64, normalize=True)
    assert vec.norm().item() == 0.0


# ── find_encoder_matrix ─────────────────────────────────────────────────────

def test_find_encoder_by_w_enc_key():
    mat = torch.randn(2048, 32768)
    weights = {"W_enc": mat}
    found, key = find_encoder_matrix(weights)
    assert key == "W_enc"
    assert torch.equal(found, mat)


def test_find_encoder_by_encoder_weight_key():
    mat = torch.randn(32768, 2048)
    weights = {"encoder.weight": mat}
    found, key = find_encoder_matrix(weights)
    assert key == "encoder.weight"
    assert torch.equal(found, mat)


def test_find_encoder_fuzzy():
    mat = torch.randn(100, 50)
    weights = {"some.encoder.W_enc": mat}
    found, key = find_encoder_matrix(weights)
    assert torch.equal(found, mat)


def test_find_encoder_returns_none_on_missing():
    weights = {"decoder.weight": torch.randn(50, 100)}
    found, key = find_encoder_matrix(weights)
    assert found is None
    assert key == ""


def test_find_encoder_skips_1d_tensors():
    mat = torch.randn(100, 50)
    weights = {"encoder.weight": mat, "encoder.bias": torch.randn(50)}
    found, key = find_encoder_matrix(weights)
    assert key == "encoder.weight"
    assert torch.equal(found, mat)


# ── find_bias ────────────────────────────────────────────────────────────────

def test_find_bias_exact_match():
    b = torch.randn(100)
    weights = {"b_enc": b}
    found = find_bias(weights, ["b_enc", "encoder.bias"])
    assert torch.equal(found, b)


def test_find_bias_with_dot_in_name():
    b = torch.randn(50)
    weights = {"b_enc.bias": b}
    found = find_bias(weights, ["b_enc"])
    assert torch.equal(found, b)


def test_find_bias_fuzzy_match():
    b = torch.randn(200)
    weights = {"some.package.decoder.bias": b}
    found = find_bias(weights, ["decoder.bias"])
    assert torch.equal(found, b)


def test_find_bias_returns_first_match():
    b1 = torch.randn(100)
    b2 = torch.randn(100)
    weights = {"b_enc": b1, "encoder.bias": b2}
    found = find_bias(weights, ["b_enc", "encoder.bias"])
    assert torch.equal(found, b1)


def test_find_bias_returns_none_on_missing():
    weights = {"encoder.weight": torch.randn(50, 100)}
    found = find_bias(weights, ["b_enc", "encoder.bias"])
    assert found is None


def test_find_bias_skips_2d_tensors():
    b = torch.randn(100)
    weights = {"encoder.bias": b, "encoder.weight": torch.randn(100, 50)}
    found = find_bias(weights, ["encoder.bias"])
    assert torch.equal(found, b)


# ── encode_activations ──────────────────────────────────────────────────────

def test_encode_activations_w_enc_first_dim_is_hidden():
    hidden_size = 64
    n_features = 128
    residual = torch.randn(2, 5, hidden_size)
    w_enc = torch.randn(hidden_size, n_features)
    latents = encode_activations(residual, w_enc, b_enc=None, b_dec=None, hidden_size=hidden_size)
    assert latents.shape == (2, 5, n_features)
    assert torch.all(latents >= 0)


def test_encode_activations_w_enc_second_dim_is_hidden():
    hidden_size = 64
    n_features = 128
    residual = torch.randn(2, 5, hidden_size)
    w_enc = torch.randn(n_features, hidden_size)
    latents = encode_activations(residual, w_enc, b_enc=None, b_dec=None, hidden_size=hidden_size)
    assert latents.shape == (2, 5, n_features)
    assert torch.all(latents >= 0)


def test_encode_activations_with_biases():
    hidden_size = 32
    n_features = 64
    residual = torch.randn(2, 3, hidden_size)
    w_enc = torch.randn(hidden_size, n_features)
    b_enc = torch.randn(n_features)
    b_dec = torch.randn(hidden_size)
    latents = encode_activations(residual, w_enc, b_enc=b_enc, b_dec=b_dec, hidden_size=hidden_size)
    assert latents.shape == (2, 3, n_features)


def test_encode_activations_relu_zeros_negatives():
    hidden_size = 4
    n_features = 8
    residual = torch.zeros(1, 1, hidden_size)
    w_enc = torch.randn(hidden_size, n_features)
    b_enc = -10.0 * torch.ones(n_features)
    latents = encode_activations(residual, w_enc, b_enc=b_enc, b_dec=None, hidden_size=hidden_size)
    assert torch.all(latents >= 0)
    assert (latents == 0).any()


def test_encode_activations_dtype_matches_residual():
    hidden_size = 16
    n_features = 32
    residual = torch.randn(1, 2, hidden_size, dtype=torch.float16)
    w_enc = torch.randn(hidden_size, n_features, dtype=torch.float32)
    latents = encode_activations(residual, w_enc, b_enc=None, b_dec=None, hidden_size=hidden_size)
    assert latents.dtype == torch.float16


# ── make_steering_hook ──────────────────────────────────────────────────────

def test_steering_hook_tensor_output_last():
    vec = torch.ones(8)
    hook = make_steering_hook(vec, alpha=2.0, position="last")
    hidden = torch.zeros(1, 4, 8)

    class FakeModule:
        pass

    result = hook(FakeModule(), None, hidden)
    assert isinstance(result, torch.Tensor)
    assert result.shape == (1, 4, 8)
    assert result[0, -1, 0].item() == pytest.approx(2.0)
    assert result[0, 0, 0].item() == pytest.approx(0.0)


def test_steering_hook_tensor_output_all():
    vec = torch.ones(8)
    hook = make_steering_hook(vec, alpha=3.0, position="all")
    hidden = torch.zeros(1, 3, 8)

    class FakeModule:
        pass

    result = hook(FakeModule(), None, hidden)
    assert result.shape == (1, 3, 8)
    assert torch.allclose(result[0, 0, :], 3.0 * torch.ones(8))
    assert torch.allclose(result[0, -1, :], 3.0 * torch.ones(8))


def test_steering_hook_tuple_output():
    vec = torch.ones(8)
    hook = make_steering_hook(vec, alpha=1.0, position="last")
    hidden = torch.zeros(1, 2, 8)
    extra = torch.tensor([42.0])

    class FakeModule:
        pass

    result = hook(FakeModule(), None, (hidden, extra))
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert result[0].shape == (1, 2, 8)
    assert result[0][0, -1, 0].item() == pytest.approx(1.0)
    assert result[1].item() == pytest.approx(42.0)


def test_steering_hook_does_not_mutate_input():
    vec = torch.ones(8)
    hook = make_steering_hook(vec, alpha=5.0, position="last")
    hidden_orig = torch.zeros(1, 2, 8)
    hidden_copy = hidden_orig.clone()

    class FakeModule:
        pass

    hook(FakeModule(), None, hidden_orig)
    assert torch.equal(hidden_orig, hidden_copy)


def test_steering_hook_dtype_and_device_handling():
    vec = torch.ones(8, dtype=torch.float32, device="cpu")
    hook = make_steering_hook(vec, alpha=1.0, position="all")
    hidden = torch.zeros(1, 2, 8, dtype=torch.float16)

    class FakeModule:
        pass

    result = hook(FakeModule(), None, hidden)
    assert result.dtype == torch.float16


# ── SAEInfo ──────────────────────────────────────────────────────────────────

def test_sae_info_dataclass():
    mat = torch.randn(10, 5)
    info = SAEInfo(decoder_matrix=mat, key_used="W_dec", shape=(10, 5))
    assert info.key_used == "W_dec"
    assert info.shape == (10, 5)
    assert torch.equal(info.decoder_matrix, mat)