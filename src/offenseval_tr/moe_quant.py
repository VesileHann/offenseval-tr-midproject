"""4-bit NF4 quantization for Gemma-4 MoE expert parameters.

bitsandbytes replaces and quantizes nn.Linear modules, but Gemma-4 stores each
MoE layer's experts in two custom 3-D nn.Parameters (gate_up_proj and
down_proj).  Those parameters stay in bf16 and keep Gemma-4-26B-A4B from
fitting on a 24 GB GPU.  This module packs every expert into NF4 blocks and
dequantizes only the expert selected for a forward call.
"""
from __future__ import annotations

import contextlib
import math
import types

import torch
import torch.nn.functional as F

NF4_BLOCK_SIZE = 64
NF4_LEVELS = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

_TABLE_CACHE: dict[tuple[torch.dtype, str, int | None], torch.Tensor] = {}
_QUANTIZE_CHUNK = 4


def _nf4_table(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (dtype, device.type, device.index)
    table = _TABLE_CACHE.get(key)
    if table is None:
        table = torch.tensor(NF4_LEVELS, dtype=dtype, device=device)
        _TABLE_CACHE[key] = table
    return table


def quantize_expert_weight(
    weight: torch.Tensor, block_size: int = NF4_BLOCK_SIZE
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Pack a [experts, ...] weight tensor into NF4 blocks per expert.

    Returns packed uint8 values [experts, n_blocks, block_size // 2], one fp32
    absmax per block [experts, n_blocks], and the non-expert weight shape.
    """
    if weight.ndim < 2:
        raise ValueError("expert weight must have an expert dimension and at least one more dimension")
    if block_size <= 0 or block_size % 2:
        raise ValueError("block_size must be a positive even integer")
    weight = weight.detach()
    num_experts = weight.shape[0]
    shape = tuple(int(dim) for dim in weight.shape[1:])
    flat = weight.reshape(num_experts, -1)
    n_values = flat.shape[1]
    n_blocks = (n_values + block_size - 1) // block_size
    padded = n_blocks * block_size

    packed = torch.empty(
        (num_experts, n_blocks, block_size // 2), dtype=torch.uint8, device=weight.device
    )
    absmax = torch.empty((num_experts, n_blocks), dtype=torch.float32, device=weight.device)
    levels = torch.tensor(NF4_LEVELS, dtype=torch.float32, device=weight.device)
    boundaries = (levels[:-1] + levels[1:]) * 0.5

    for start in range(0, num_experts, _QUANTIZE_CHUNK):
        end = min(start + _QUANTIZE_CHUNK, num_experts)
        chunk = flat[start:end].float()
        if padded > n_values:
            chunk = F.pad(chunk, (0, padded - n_values))
        blocks = chunk.reshape(-1, block_size)
        amax = blocks.abs().amax(dim=-1)
        safe = torch.where(amax > 0, amax, torch.ones_like(amax))
        normalized = blocks / safe.unsqueeze(-1)
        indices = torch.bucketize(normalized, boundaries).to(torch.uint8)
        # bitsandbytes stores the first value of each pair in the high nibble.
        pair = ((indices[:, 0::2] & 0x0F) << 4) | (indices[:, 1::2] & 0x0F)
        packed[start:end] = pair.reshape(end - start, n_blocks, block_size // 2)
        absmax[start:end] = amax.reshape(end - start, n_blocks)

    return packed, absmax, shape


def dequantize_expert(
    packed: torch.Tensor,
    absmax: torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize one expert from its packed NF4 bytes and per-block absmax."""
    if packed.dtype != torch.uint8 or packed.ndim != 2:
        raise ValueError("packed expert must be 2-D uint8 [n_blocks, block_size // 2]")
    if absmax.ndim != 1 or absmax.shape[0] != packed.shape[0]:
        raise ValueError("absmax must be 1-D with one value per packed block")
    block_size = packed.shape[1] * 2
    if packed.is_cuda:
        result = _dequantize_expert_bnb(packed, absmax, shape, dtype, block_size)
        if result is not None:
            return result
    high = packed >> 4
    low = packed & 0x0F
    indices = torch.stack((high, low), dim=-1).reshape(-1).to(torch.int64)
    values = _nf4_table(dtype, packed.device)[indices]
    values = values.reshape(packed.shape[0], block_size)
    scales = absmax.to(device=packed.device, dtype=dtype).reshape(-1, 1)
    values = values * scales
    numel = math.prod(shape)
    return values.reshape(-1)[:numel].reshape(shape)


def _dequantize_expert_bnb(
    packed: torch.Tensor,
    absmax: torch.Tensor,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    block_size: int,
):
    """Use the bitsandbytes CUDA kernel for the same NF4 packing layout."""
    try:
        from bitsandbytes.functional import QuantState, dequantize_4bit, get_4bit_type
    except ImportError:
        return None
    key = ("code", packed.device.type, packed.device.index)
    code = _TABLE_CACHE.get(key)
    if code is None:
        code = get_4bit_type("nf4", device=packed.device)
        _TABLE_CACHE[key] = code
    state = QuantState(
        absmax=absmax,
        shape=torch.Size(shape),
        code=code,
        blocksize=block_size,
        quant_type="nf4",
        dtype=dtype,
    )
    return dequantize_4bit(packed.reshape(-1, 1), state)


def is_gemma4_expert_param(param_name: str) -> bool:
    """True for the two custom Gemma-4 expert tensors that bitsandbytes skips."""
    return param_name.endswith((".experts.gate_up_proj", ".experts.down_proj"))


def set_quantized_expert_param(
    module: torch.nn.Module,
    name: str,
    weight: torch.Tensor,
    block_size: int = NF4_BLOCK_SIZE,
) -> torch.nn.Parameter:
    """Replace one expert parameter with packed NF4 storage and metadata."""
    packed, absmax, shape = quantize_expert_weight(weight, block_size)
    param = torch.nn.Parameter(packed.contiguous(), requires_grad=False)
    setattr(module, name, param)
    # Keep this buffer persistent: transformers re-allocates non-persistent
    # buffers from meta after loading, which would erase the quantization scales.
    module.register_buffer(f"_{name}_absmax", absmax)
    setattr(module, f"_{name}_shape", shape)
    return param


def install_quantized_experts_forward(module: torch.nn.Module) -> None:
    """Bind the dequantizing forward method to a Gemma-4 experts module."""
    module.forward = types.MethodType(quantized_experts_forward, module)


def quantized_experts_forward(
    self,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Gemma4TextExperts.forward using packed NF4 expert weights."""
    final_hidden_states = torch.zeros_like(hidden_states)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1)
        expert_mask = expert_mask.permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    gate_up_packed = self.gate_up_proj
    gate_up_absmax = self._gate_up_proj_absmax
    gate_up_shape = self._gate_up_proj_shape
    down_packed = self.down_proj
    down_absmax = self._down_proj_absmax
    down_shape = self._down_proj_shape

    for expert_idx in expert_hit:
        expert_idx = int(expert_idx[0])
        if expert_idx == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        dtype = current_state.dtype
        gate_up = dequantize_expert(
            gate_up_packed[expert_idx], gate_up_absmax[expert_idx], gate_up_shape, dtype
        )
        gate, up = F.linear(current_state, gate_up).chunk(2, dim=-1)
        current_hidden_states = self.act_fn(gate) * up
        down = dequantize_expert(
            down_packed[expert_idx], down_absmax[expert_idx], down_shape, dtype
        )
        current_hidden_states = F.linear(current_hidden_states, down)
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(
            0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
        )

    return final_hidden_states


@contextlib.contextmanager
def gemma4_moe_expert_quantization():
    """Patch the transformers bitsandbytes loader to NF4-pack Gemma-4 experts.

    The patch is active only while the quantized model is being loaded.
    """
    from transformers.integrations import bitsandbytes as bnb_integration
    from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer

    original_needs_quantization = Bnb4BitHfQuantizer.param_needs_quantization
    original_convert = bnb_integration.Bnb4bitQuantize.convert

    def param_needs_quantization(self, model, param_name, **kwargs):
        if is_gemma4_expert_param(param_name):
            return True
        return original_needs_quantization(self, model, param_name, **kwargs)

    def convert(self, input_dict, full_layer_name=None, model=None, **kwargs):
        if (
            model is not None
            and full_layer_name is not None
            and is_gemma4_expert_param(full_layer_name)
        ):
            value = input_dict.get(full_layer_name)
            if isinstance(value, list):
                value = value[0]
            if value is None:
                raise ValueError(f"missing checkpoint tensor for {full_layer_name}")
            module_path, _, param_name = full_layer_name.rpartition(".")
            module = model.get_submodule(module_path)
            param = set_quantized_expert_param(module, param_name, value)
            install_quantized_experts_forward(module)
            module._is_hf_initialized = True
            return {full_layer_name: param}
        return original_convert(
            self, input_dict, full_layer_name=full_layer_name, model=model, **kwargs
        )

    Bnb4BitHfQuantizer.param_needs_quantization = param_needs_quantization
    bnb_integration.Bnb4bitQuantize.convert = convert
    try:
        yield
    finally:
        Bnb4BitHfQuantizer.param_needs_quantization = original_needs_quantization
        bnb_integration.Bnb4bitQuantize.convert = original_convert
