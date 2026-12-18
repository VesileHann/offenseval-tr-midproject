import math

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from offenseval_tr.moe_quant import (
    NF4_LEVELS,
    dequantize_expert,
    is_gemma4_expert_param,
    quantize_expert_weight,
    set_quantized_expert_param,
    install_quantized_experts_forward,
    quantized_experts_forward,
)


def test_nf4_roundtrip_has_expected_chunk_layout():
    levels = torch.tensor(NF4_LEVELS, dtype=torch.float32)
    block = levels.repeat(4)  # 64 values, one full block with absmax 1
    weight = block.view(1, 8, 8)

    packed, absmax, shape = quantize_expert_weight(weight)

    assert shape == (8, 8)
    assert packed.dtype == torch.uint8
    assert packed.shape == (1, 1, 32)
    assert absmax.dtype == torch.float32
    assert absmax.shape == (1, 1)
    assert absmax.item() == pytest.approx(1.0)

    restored = dequantize_expert(packed[0], absmax[0], shape, torch.float32)
    assert restored.shape == shape
    assert torch.allclose(restored.view(-1), block, atol=1e-5)


def test_packing_uses_bitsandbytes_nibble_order():
    weight = torch.zeros(1, 1, 64, dtype=torch.float32)
    weight[0, 0, 0] = -1.0
    weight[0, 0, 1] = 1.0

    packed, absmax, shape = quantize_expert_weight(weight)

    # bitsandbytes stores the first value of a pair in the high nibble.
    assert int(packed[0, 0, 0]) == 0x0F
    restored = dequantize_expert(packed[0], absmax[0], shape, torch.float32)
    assert restored[0, 0].item() == pytest.approx(-1.0)
    assert restored[0, 1].item() == pytest.approx(1.0)


def test_nf4_roundtrip_handles_padding_and_zero_blocks():
    weight = torch.zeros(2, 3, 7)  # 21 values -> padded to 64
    weight[1] = 0.25

    packed, absmax, shape = quantize_expert_weight(weight)

    assert shape == (3, 7)
    assert packed.shape == (2, 1, 32)
    assert absmax.shape == (2, 1)
    restored = dequantize_expert(packed[1], absmax[1], shape, torch.float32)
    assert restored.shape == shape
    assert torch.isfinite(restored).all()
    assert torch.allclose(restored, weight[1], atol=0.03)
    zero_restored = dequantize_expert(packed[0], absmax[0], shape, torch.float32)
    assert torch.equal(zero_restored, torch.zeros_like(zero_restored))


def test_quantized_forward_approximates_reference():
    torch.manual_seed(3)
    num_experts, hidden, inter = 4, 32, 16
    gate_up = torch.randn(num_experts, 2 * inter, hidden, dtype=torch.float32) * 0.2
    down = torch.randn(num_experts, hidden, inter, dtype=torch.float32) * 0.2

    class FakeExperts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_experts = num_experts
            self.act_fn = F.gelu

        def forward(self, hidden_states, top_k_index, top_k_weights):
            return quantized_experts_forward(self, hidden_states, top_k_index, top_k_weights)

    module = FakeExperts()
    set_quantized_expert_param(module, "gate_up_proj", gate_up)
    set_quantized_expert_param(module, "down_proj", down)
    install_quantized_experts_forward(module)

    assert module.gate_up_proj.dtype == torch.uint8
    assert module.down_proj.dtype == torch.uint8
    assert module._gate_up_proj_absmax.shape[1] == math.ceil(2 * inter * hidden / 64)
    assert "_gate_up_proj_absmax" not in module._non_persistent_buffers_set

    tokens = 10
    x = torch.randn(tokens, hidden, dtype=torch.float32)
    top_k_index = torch.stack([
        torch.randint(0, num_experts, (tokens,)),
        torch.randint(0, num_experts, (tokens,)),
    ], dim=1)
    top_k_weights = torch.softmax(torch.randn(tokens, 2), dim=-1)

    expected = _reference_experts(x, top_k_index, top_k_weights, gate_up, down, F.gelu,num_experts)
    actual = module(x, top_k_index, top_k_weights)
    assert actual.shape == expected.shape
    cos = F.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
    assert cos > 0.98
    rel = (actual - expected).norm() / expected.norm()
    assert rel < 0.15


def test_loader_context_patches_and_restores_expert_loading():
    from transformers.integrations import bitsandbytes as bnb_integration
    from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer

    from offenseval_tr.moe_quant import gemma4_moe_expert_quantization

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = torch.nn.Module()
            self.language_model.layers = torch.nn.ModuleList([torch.nn.Module()])
            layer = self.language_model.layers[0]
            layer.experts = torch.nn.Module()
            layer.experts.num_experts = 2
            layer.experts.act_fn = F.gelu
            layer.experts.gate_up_proj = torch.nn.Parameter(
                torch.empty(2, 8, 4), requires_grad=False)

    model = Model()
    original_needs = Bnb4BitHfQuantizer.param_needs_quantization
    original_convert = bnb_integration.Bnb4bitQuantize.convert
    name = "language_model.layers.0.experts.gate_up_proj"
    weight = torch.randn(2, 8, 4)

    with gemma4_moe_expert_quantization():
        assert Bnb4BitHfQuantizer.param_needs_quantization(None, model, name)
        quantize_op = bnb_integration.Bnb4bitQuantize(None)
        result = quantize_op.convert(
            {name: [weight]}, full_layer_name=name, model=model)
    assert result[name].dtype == torch.uint8
    assert model.language_model.layers[0].experts.gate_up_proj.dtype == torch.uint8
    assert getattr(model.language_model.layers[0].experts, "_gate_up_proj_shape") == (8, 4)
    assert Bnb4BitHfQuantizer.param_needs_quantization is original_needs
    assert bnb_integration.Bnb4bitQuantize.convert is original_convert


def test_expert_param_names_are_detected():
    assert is_gemma4_expert_param("model.language_model.layers.0.experts.gate_up_proj")
    assert is_gemma4_expert_param("model.language_model.layers.29.experts.down_proj")
    assert not is_gemma4_expert_param("model.language_model.layers.0.experts.router.proj.weight")
    assert not is_gemma4_expert_param("model.language_model.layers.0.mlp.down_proj.weight")


def _reference_experts(hidden_states, top_k_index, top_k_weights, gate_up_proj, down_proj,
                       act_fn, num_experts):
    final_hidden_states = torch.zeros_like(hidden_states)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=num_experts + 1)
        expert_mask = expert_mask.permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        if expert_idx == num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        gate, up = F.linear(current_state, gate_up_proj[expert_idx]).chunk(2, dim=-1)
        current_hidden_states = act_fn(gate) * up
        current_hidden_states = F.linear(current_hidden_states, down_proj[expert_idx])
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
    return final_hidden_states
