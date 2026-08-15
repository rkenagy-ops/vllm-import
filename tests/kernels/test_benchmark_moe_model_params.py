# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for ``benchmark_moe_utils.get_model_params()``.

Every registered MoE architecture must resolve to the correct
``(E, topk, intermediate_size, hidden_size)`` tuple, and unsupported
architectures must raise a clear ``ValueError`` instead of silently
falling back to the Mixtral field convention.
"""

import ast
import re
from pathlib import Path

import pytest

from benchmarks.kernels.benchmark_moe_utils import get_model_params


class _FakeConfig:
    def __init__(self, arch, **kwargs):
        self.architectures = [arch]
        for key, value in kwargs.items():
            setattr(self, key, value)

    def get_text_config(self):
        return getattr(self, "_text_config", self)


def _make(arch, text_config=None, **kwargs):
    cfg = _FakeConfig(arch, **kwargs)
    if text_config is not None:
        cfg._text_config = _FakeConfig(arch, **text_config)
    return cfg


def _check(arch, expected, text_config=None, **kwargs):
    got = get_model_params(_make(arch, text_config=text_config, **kwargs))
    assert got == expected, f"{arch}: {got} != {expected}"


def test_dbrx():
    _check(
        "DbrxForCausalLM",
        (1, 2, 3, 4),
        ffn_config=_FakeConfig("x", moe_num_experts=1, moe_top_k=2, ffn_hidden_size=3),
        hidden_size=4,
    )


def test_jamba():
    _check(
        "JambaForCausalLM",
        (10, 20, 30, 40),
        num_experts=10,
        num_experts_per_tok=20,
        intermediate_size=30,
        hidden_size=40,
    )


def test_deepseek_family():
    for arch in (
        "DeepseekV2ForCausalLM",
        "DeepseekV3ForCausalLM",
        "DeepseekV32ForCausalLM",
        "DeepseekV4ForCausalLM",
        "DeepseekForCausalLM",
        "LongcatFlashForCausalLM",
        "MiMoV2ForCausalLM",
        "MiMoV2FlashForCausalLM",
        "NemotronHPuzzleForCausalLM",
        "PanguEmbeddedForCausalLM",
        "PanguProMoEV2ForCausalLM",
        "PanguUltraMoEForCausalLM",
        "GlmMoeDsaForCausalLM",
        "Glm4MoeForCausalLM",
        "Glm4MoeLiteForCausalLM",
        "NemotronHForCausalLM",
        "MistralLarge3ForCausalLM",
    ):
        _check(
            arch,
            (100, 200, 300, 400),
            n_routed_experts=100,
            num_experts_per_tok=200,
            moe_intermediate_size=300,
            hidden_size=400,
        )


def test_qwen_moe_family():
    for arch in (
        "BailingMoeV3ForCausalLM",
        "Qwen2MoeForCausalLM",
        "Qwen3MoeForCausalLM",
        "Qwen3NextForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "AfmoeForCausalLM",
        "BailingMoeForCausalLM",
        "BailingMoeV2ForCausalLM",
        "BailingMoeV2_5ForCausalLM",
        "ExaoneMoeForCausalLM",
        "LagunaForCausalLM",
        "Lfm2MoeForCausalLM",
        "Param2MoEForCausalLM",
        "SarvamMLAForCausalLM",
        "SarvamMoEForCausalLM",
    ):
        _check(
            arch,
            (11, 21, 31, 41),
            num_experts=11,
            num_experts_per_tok=21,
            moe_intermediate_size=31,
            hidden_size=41,
        )


def test_num_experts_intermediate_family():
    for arch in (
        "Cohere2MoeForCausalLM",
        "FlexOlmoForCausalLM",
        "HYV3ForCausalLM",
        "JambaForSequenceClassification",
        "MiniCPMForCausalLM",
        "OlmoeForCausalLM",
    ):
        _check(
            arch,
            (50, 51, 52, 53),
            num_experts=50,
            num_experts_per_tok=51,
            intermediate_size=52,
            hidden_size=53,
        )


def test_mixtral_style_family():
    for arch in (
        "MixtralForCausalLM",
        "Llama4ForCausalLM",
        "Llama4ForConditionalGeneration",
        "ArcticForCausalLM",
        "GptOssForCausalLM",
        "GraniteMoeForCausalLM",
        "GraniteMoeHybridForCausalLM",
        "GraniteMoeSharedForCausalLM",
        "MiniMaxM2ForCausalLM",
        "PhiMoEForCausalLM",
    ):
        _check(
            arch,
            (17, 27, 37, 47),
            num_local_experts=17,
            num_experts_per_tok=27,
            intermediate_size=37,
            hidden_size=47,
        )


def test_multimodal_qwen_family():
    for arch in (
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeTextConfig",
    ):
        _check(
            arch,
            (12, 22, 32, 42),
            text_config=dict(
                num_experts=12,
                num_experts_per_tok=22,
                moe_intermediate_size=32,
                hidden_size=42,
            ),
        )


def test_diffusion_gemma():
    _check(
        "DiffusionGemmaForBlockDiffusion",
        (13, 23, 33, 43),
        text_config=dict(
            num_experts=13, top_k_experts=23, moe_intermediate_size=33, hidden_size=43
        ),
    )


def test_hunyuan_moe_v1():
    _check(
        "HunYuanMoEV1ForCausalLM",
        (14, 24, 34, 44),
        num_experts=14,
        moe_topk=[24],
        moe_intermediate_size=[34],
        hidden_size=44,
    )


def test_qwen3_omni_moe():
    thinker = _FakeConfig(
        "x",
        text_config=_FakeConfig(
            "x",
            num_experts=15,
            num_experts_per_tok=25,
            moe_intermediate_size=35,
            hidden_size=45,
        ),
    )
    _check(
        "Qwen3OmniMoeForConditionalGeneration", (15, 25, 35, 45), thinker_config=thinker
    )


def test_pixtral_recursion():
    _check(
        "PixtralForConditionalGeneration",
        (16, 26, 36, 46),
        text_config=dict(
            architectures=["MixtralForCausalLM"],
            num_local_experts=16,
            num_experts_per_tok=26,
            intermediate_size=36,
            hidden_size=46,
        ),
    )


def test_gemma4():
    # moe_intermediate_size present
    _check(
        "Gemma4ForCausalLM",
        (18, 19, 38, 48),
        num_experts=18,
        top_k_experts=19,
        moe_intermediate_size=38,
        hidden_size=48,
    )
    # fall back to intermediate_size
    _check(
        "Gemma4ForCausalLM",
        (18, 19, 58, 48),
        num_experts=18,
        top_k_experts=19,
        intermediate_size=58,
        hidden_size=48,
    )


def test_ernie45_moe():
    _check(
        "Ernie4_5_MoeForCausalLM",
        (20, 21, 39, 49),
        moe_num_experts=20,
        moe_k=21,
        moe_intermediate_size=39,
        hidden_size=49,
    )


def test_step_moe():
    for arch in ("Step3TextForCausalLM", "Step3p5ForCausalLM"):
        _check(
            arch,
            (22, 23, 40, 50),
            moe_num_experts=22,
            moe_top_k=23,
            moe_intermediate_size=40,
            hidden_size=50,
        )


def test_unsupported_architecture_raises():
    with pytest.raises(ValueError, match="Unsupported architecture"):
        get_model_params(_make("UnknownMoeForCausalLM", num_local_experts=1))


def test_whitelisted_architectures_exist_in_registry():
    """Every model architecture dispatched in get_model_params() must be a
    real entry in vllm/model_executor/models/registry.py.

    Guards against typos / dead entries in the dispatch table (which would
    silently serve no model at all). Config *class* names (e.g.
    Qwen3_5MoeTextConfig) are intentionally not registry entries, so only
    architectures following the *ForCausalLM / *ForConditionalGeneration
    naming convention are checked.
    """
    repo_root = Path(__file__).resolve().parents[2]
    utils_src = (
        repo_root / "benchmarks" / "kernels" / "benchmark_moe_utils.py"
    ).read_text()
    tree = ast.parse(utils_src)
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "get_model_params"
    )
    dispatched = {
        n.value
        for n in ast.walk(fn)
        if isinstance(n, ast.Constant)
        and isinstance(n.value, str)
        and (
            n.value.endswith("ForCausalLM")
            or n.value.endswith("ForConditionalGeneration")
        )
    }
    reg_src = (
        repo_root / "vllm" / "model_executor" / "models" / "registry.py"
    ).read_text()
    registered = set(re.findall(r'"([A-Za-z0-9_]+)":\s*\(', reg_src))
    missing = dispatched - registered
    assert not missing, (
        "architectures dispatched in get_model_params() are not registered in "
        f"registry.py: {sorted(missing)}"
    )
