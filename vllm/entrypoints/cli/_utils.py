# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

VLLM_SUBCMD_PARSER_EPILOG = (
    "For full list:            vllm {subcmd} --help=all\n"
    "For a section:            vllm {subcmd} --help=ModelConfig    "
    "(case-insensitive)\n"
    "For a flag:               vllm {subcmd} --help=max-model-len  "
    "(_ or - accepted)\n"
    "Documentation:            https://docs.vllm.ai\n"
)


def is_plain_help(argv: list[str]) -> bool:
    return any(arg in ("-h", "--help") for arg in argv) and not any(
        arg.startswith("--help=") for arg in argv
    )
