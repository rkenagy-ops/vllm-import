# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dependency-free helpers for the MoE kernel benchmark (``benchmark_moe.py``).

``get_model_params`` is extracted here so the architecture dispatch table can be
unit-tested without importing the benchmark's heavy dependencies (torch, ray,
triton, ...).
"""


def get_model_params(config):
    architectures = getattr(config, "architectures", None) or [type(config).__name__]
    architecture = architectures[0]

    if architecture == "DbrxForCausalLM":
        E = config.ffn_config.moe_num_experts
        topk = config.ffn_config.moe_top_k
        intermediate_size = config.ffn_config.ffn_hidden_size
        hidden_size = config.hidden_size
    elif architecture == "JambaForCausalLM":
        E = config.num_experts
        topk = config.num_experts_per_tok
        intermediate_size = config.intermediate_size
        hidden_size = config.hidden_size
    elif architecture in (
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
        E = config.n_routed_experts
        topk = config.num_experts_per_tok
        intermediate_size = config.moe_intermediate_size
        hidden_size = config.hidden_size
    elif architecture in (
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
        E = config.num_experts
        topk = config.num_experts_per_tok
        intermediate_size = config.moe_intermediate_size
        hidden_size = config.hidden_size
    elif architecture in (
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeTextConfig",
    ):
        text_config = config.get_text_config()
        E = text_config.num_experts
        topk = text_config.num_experts_per_tok
        intermediate_size = text_config.moe_intermediate_size
        hidden_size = text_config.hidden_size
    elif architecture == "DiffusionGemmaForBlockDiffusion":
        text_config = config.get_text_config()
        E = text_config.num_experts
        topk = text_config.top_k_experts
        intermediate_size = text_config.moe_intermediate_size
        hidden_size = text_config.hidden_size
    elif architecture == "HunYuanMoEV1ForCausalLM":
        E = config.num_experts
        topk = config.moe_topk[0]
        intermediate_size = config.moe_intermediate_size[0]
        hidden_size = config.hidden_size
    elif architecture == "Qwen3OmniMoeForConditionalGeneration":
        E = config.thinker_config.text_config.num_experts
        topk = config.thinker_config.text_config.num_experts_per_tok
        intermediate_size = config.thinker_config.text_config.moe_intermediate_size
        hidden_size = config.thinker_config.text_config.hidden_size
    elif architecture == "PixtralForConditionalGeneration":
        # Pixtral can contain different LLM architectures,
        # recurse to get their parameters
        return get_model_params(config.get_text_config())
    elif architecture in (
        "Cohere2MoeForCausalLM",
        "FlexOlmoForCausalLM",
        "HYV3ForCausalLM",
        "JambaForSequenceClassification",
        "MiniCPMForCausalLM",
        "OlmoeForCausalLM",
    ):
        E = config.num_experts
        topk = config.num_experts_per_tok
        intermediate_size = config.intermediate_size
        hidden_size = config.hidden_size
    elif architecture in (
        "ArcticForCausalLM",
        "GptOssForCausalLM",
        "GraniteMoeForCausalLM",
        "GraniteMoeHybridForCausalLM",
        "GraniteMoeSharedForCausalLM",
        "Llama4ForCausalLM",
        "Llama4ForConditionalGeneration",
        "MiniMaxM2ForCausalLM",
        "MixtralForCausalLM",
        "PhiMoEForCausalLM",
    ):
        # Mixtral / Llama-4 style: num_local_experts convention.
        config = config.get_text_config()
        E = config.num_local_experts
        topk = config.num_experts_per_tok
        intermediate_size = config.intermediate_size
        hidden_size = config.hidden_size
    elif architecture == "Gemma4ForCausalLM":
        E = config.num_experts
        topk = config.top_k_experts
        intermediate_size = getattr(config, "moe_intermediate_size", None)
        if intermediate_size is None:
            intermediate_size = getattr(config, "expert_intermediate_size", None)
        if intermediate_size is None:
            intermediate_size = config.intermediate_size
        hidden_size = config.hidden_size
    elif architecture == "Ernie4_5_MoeForCausalLM":
        E = config.moe_num_experts
        topk = config.moe_k
        intermediate_size = config.moe_intermediate_size
        hidden_size = config.hidden_size
    elif architecture in ("Step3TextForCausalLM", "Step3p5ForCausalLM"):
        E = config.moe_num_experts
        topk = config.moe_top_k
        intermediate_size = config.moe_intermediate_size
        hidden_size = config.hidden_size
    else:
        raise ValueError(
            f"Unsupported architecture {architecture!r} for MoE benchmarking. "
            "Please add it to get_model_params() in "
            "benchmarks/kernels/benchmark_moe.py."
        )
    return E, topk, intermediate_size, hidden_size
