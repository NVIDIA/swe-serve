# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check ModelOpt block scales before and after an in-place checkpoint reload."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.layers.moe import utils as moe
from sglang.srt.layers.quantization import fp4_utils, modelopt_quant as mq


@pytest.fixture
def nvfp4(monkeypatch):
    # Keep the real CPU tensor operations and skip only the final CUDA transfer.
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    return mq.ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=16)


def _interleaved(raw):
    # In each 128 x 4 tile the kernel reads rows 0, 32, 64, 96, then 1, 33, ...
    rows, cols = raw.shape[-2:]
    tiles = raw.reshape(-1, rows // 128, 4, 32, cols // 4, 4)
    return tiles.permute(0, 1, 4, 3, 2, 5).reshape(raw.shape)


def _refill(source, offset):
    values = torch.arange(source.numel()).reshape(source.shape).float() % 7 + offset
    source.copy_(values)
    return values


@pytest.mark.parametrize("case", ["cutlass", "trtllm", "padded"])
def test_linear_block_scale_reload(nvfp4, monkeypatch, case):
    backend = fp4_utils.Fp4GemmRunnerBackend.CUTLASS
    if case == "trtllm":
        import flashinfer

        # Replace GPU shuffles with a known permutation to test how it is stored.
        backend = fp4_utils.Fp4GemmRunnerBackend.FLASHINFER_TRTLLM
        monkeypatch.setattr(flashinfer, "shuffle_matrix_a", lambda x, tile: x.clone())
        monkeypatch.setattr(
            flashinfer, "shuffle_matrix_sf_a", lambda x, tile: x.flip(-1)
        )
    monkeypatch.setattr(fp4_utils, "FP4_GEMM_RUNNER_BACKEND", backend)
    rows = 96 if case == "padded" else 128
    method = mq.ModelOptFp4LinearMethod(nvfp4)
    layer = torch.nn.Module()
    method.create_weights(layer, 64, [rows], 64, rows, torch.float16)
    source = layer.weight_scale
    ptr = source.data_ptr()
    for offset in (1, 4):
        layer.weight.zero_()
        layer.input_scale.fill_(1)
        layer.weight_scale_2.fill_(0.5)
        raw = _refill(source, offset)
        method.process_weights_after_loading(layer)
        derived = layer.weight_scale_interleaved
        assert layer.weight_scale is source and source.data_ptr() == ptr
        assert derived.dtype == torch.float8_e4m3fn
        if case == "padded":
            assert isinstance(derived, torch.nn.Parameter)
            assert derived.untyped_storage().data_ptr() != ptr
            assert torch.equal(source.float(), raw)
            raw = torch.nn.functional.pad(raw, (0, 0, 0, 32))
        else:
            assert derived is source, "weight_scale_interleaved must reuse weight_scale"
        expected = raw.flip(-1) if case == "trtllm" else _interleaved(raw)
        assert torch.equal(derived.float(), expected)


def test_fused_moe_block_scale_reload(nvfp4, monkeypatch):
    monkeypatch.setattr(mq, "is_blackwell_supported", lambda: True)
    monkeypatch.setattr(mq, "MOE_NVFP4_DISPATCH", False)
    monkeypatch.setattr(
        moe, "MOE_RUNNER_BACKEND", moe.MoeRunnerBackend.FLASHINFER_CUTLASS
    )
    monkeypatch.setattr(moe, "DISABLE_FLASHINFER_CUTLASS_MOE_FP4_ALLGATHER", True)
    method = mq.ModelOptNvFp4FusedMoEMethod(nvfp4)
    layer = torch.nn.Module()
    layer.num_local_experts = layer.num_experts = 2
    layer.moe_ep_size, layer.moe_ep_rank = 1, 0
    layer.moe_runner_config = SimpleNamespace(is_gated=True)
    layer.dispatcher = Mock(spec=["set_quant_config"])
    method.create_weights(layer, 2, 128, 128, torch.float16)
    sources = {"w13": layer.w13_weight_scale, "w2": layer.w2_weight_scale}
    pointers = {name: src.data_ptr() for name, src in sources.items()}
    for offset in (1, 4):
        expected = {}
        for i, (name, src) in enumerate(sources.items()):
            getattr(layer, name + "_weight").zero_()
            getattr(layer, name + "_input_scale").fill_(1)
            getattr(layer, name + "_weight_scale_2").fill_(1)
            expected[name] = _interleaved(_refill(src, offset + i))
        method.process_weights_after_loading(layer)
        for name, src in sources.items():
            derived = getattr(layer, name + "_blockscale_swizzled")
            assert getattr(layer, name + "_weight_scale") is src
            assert src.data_ptr() == pointers[name]
            assert derived is src, f"{name} block scale must reuse source storage"
            assert derived.dtype == torch.float8_e4m3fn
            assert torch.equal(derived.float(), expected[name])
