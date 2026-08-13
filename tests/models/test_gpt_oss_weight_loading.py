# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.model_loader.reload.layerwise import (
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.model_executor.models.gpt_oss import (
    GptOssForCausalLM,
    GptOssModel,
    GptOssRoutedExperts,
)


class _TestExperts(torch.nn.Module):
    def __init__(self, param_name: str, shape: tuple[int, ...], tp_rank: int = 0):
        super().__init__()
        self.moe_config = SimpleNamespace(
            moe_parallel_config=SimpleNamespace(tp_size=2, tp_rank=tp_rank)
        )
        param = torch.nn.Parameter(torch.zeros(shape), requires_grad=False)
        param.weight_loader = self.weight_loader
        self.register_parameter(param_name, param)

    @staticmethod
    def _map_global_expert_id_to_local_expert_id(expert_id: int) -> int:
        return {3: 0, 7: 1}.get(expert_id, -1)

    def weight_loader(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        return_success: bool = False,
    ) -> bool | None:
        return GptOssRoutedExperts.weight_loader(
            self,
            param,
            loaded_weight,
            weight_name,
            shard_id,
            expert_id,
            return_success,
        )


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_streamed_gate_up_preserves_interleaved_layout(tp_rank: int):
    hidden_size, intermediate_size = 3, 4
    experts = _TestExperts("w13_weight", (2, intermediate_size, hidden_size), tp_rank)
    loaded = torch.arange(
        hidden_size * 2 * intermediate_size, dtype=torch.float32
    ).reshape(hidden_size, 2 * intermediate_size)

    success = experts.w13_weight.weight_loader(
        experts.w13_weight,
        loaded,
        weight_name="model.layers.0.mlp.experts.routed_experts.w13_weight",
        shard_id="gpt_oss_w13",
        expert_id=7,
        return_success=True,
    )

    start = tp_rank * intermediate_size
    assert success
    assert torch.equal(experts.w13_weight[1], loaded[:, start : start + 4].t())
    assert torch.count_nonzero(experts.w13_weight[0]) == 0


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_streamed_down_proj_uses_original_gpt_oss_orientation(tp_rank: int):
    hidden_size, intermediate_size = 3, 4
    experts = _TestExperts("w2_weight", (2, hidden_size, 2), tp_rank)
    loaded = torch.arange(intermediate_size * hidden_size, dtype=torch.float32).reshape(
        intermediate_size, hidden_size
    )

    success = experts.w2_weight.weight_loader(
        experts.w2_weight,
        loaded,
        weight_name="model.layers.0.mlp.experts.routed_experts.w2_weight",
        shard_id="gpt_oss_w2",
        expert_id=3,
        return_success=True,
    )

    start = tp_rank * 2
    assert success
    assert torch.equal(experts.w2_weight[0], loaded[start : start + 2].t())
    assert torch.count_nonzero(experts.w2_weight[1]) == 0


@pytest.mark.parametrize(
    "param_name,shape,loaded,shard_id,tp_rank,expected",
    [
        (
            "w13_bias",
            (2, 4),
            torch.arange(8, dtype=torch.float32),
            "gpt_oss_w13",
            1,
            torch.arange(4, 8, dtype=torch.float32),
        ),
        (
            "w2_bias",
            (2, 3),
            torch.arange(3, dtype=torch.float32),
            "gpt_oss_w2",
            0,
            torch.arange(3, dtype=torch.float32),
        ),
        (
            "w2_bias",
            (2, 3),
            torch.arange(3, dtype=torch.float32),
            "gpt_oss_w2",
            1,
            torch.zeros(3),
        ),
    ],
)
def test_streamed_expert_biases(param_name, shape, loaded, shard_id, tp_rank, expected):
    experts = _TestExperts(param_name, shape, tp_rank)
    param = getattr(experts, param_name)

    success = param.weight_loader(
        param,
        loaded,
        weight_name=f"model.layers.0.mlp.experts.routed_experts.{param_name}",
        shard_id=shard_id,
        expert_id=3,
        return_success=True,
    )

    assert success
    assert torch.equal(param[0], expected)


def test_streamed_expert_skips_non_local_expert():
    experts = _TestExperts("w2_bias", (2, 3))

    success = experts.w2_bias.weight_loader(
        experts.w2_bias,
        torch.ones(3),
        weight_name="model.layers.0.mlp.experts.routed_experts.w2_bias",
        shard_id="gpt_oss_w2",
        expert_id=6,
        return_success=True,
    )

    assert not success
    assert torch.count_nonzero(experts.w2_bias) == 0


@pytest.mark.parametrize(
    "checkpoint_suffix,param_suffix,shard_id",
    [
        ("gate_up_proj", "w13_weight", "gpt_oss_w13"),
        ("gate_up_proj_bias", "w13_bias", "gpt_oss_w13"),
        ("down_proj", "w2_weight", "gpt_oss_w2"),
        ("down_proj_bias", "w2_bias", "gpt_oss_w2"),
    ],
)
def test_streamed_expert_name_mapping(checkpoint_suffix, param_suffix, shard_id):
    checkpoint_name = f"model.layers.2.mlp.experts.7.{checkpoint_suffix}"
    mapped_name = GptOssForCausalLM.hf_to_vllm_mapper.apply_list([checkpoint_name])[0]

    assert GptOssModel._get_streamed_expert_info(mapped_name) == (
        2,
        7,
        f"model.layers.2.mlp.experts.routed_experts.{param_suffix}",
        shard_id,
    )


def test_streamed_expert_loader_works_with_layerwise_reload():
    hidden_size, intermediate_size = 3, 4
    experts = _TestExperts("w13_weight", (1, intermediate_size, hidden_size))
    kernel_param = experts.w13_weight
    loaded = torch.arange(
        hidden_size * 2 * intermediate_size, dtype=torch.float32
    ).reshape(hidden_size, 2 * intermediate_size)

    record_metadata_for_reloading(experts)
    initialize_layerwise_reload(experts)
    experts.w13_weight.weight_loader(
        experts.w13_weight,
        loaded,
        weight_name="model.layers.0.mlp.experts.routed_experts.w13_weight",
        shard_id="gpt_oss_w13",
        expert_id=3,
        return_success=True,
    )

    assert experts.w13_weight is kernel_param
    assert torch.equal(experts.w13_weight[0], loaded[:, :4].t())
