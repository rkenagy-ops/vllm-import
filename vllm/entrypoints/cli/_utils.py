# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
from typing import TypeVar

_ParserT = TypeVar("_ParserT", bound=argparse.ArgumentParser)

VLLM_SUBCMD_PARSER_EPILOG = (
    "For full list:            vllm {subcmd} --help=all\n"
    "For a section:            vllm {subcmd} --help=ModelConfig    "
    "(case-insensitive)\n"
    "For a flag:               vllm {subcmd} --help=max-model-len  "
    "(_ or - accepted)\n"
    "Documentation:            https://docs.vllm.ai\n"
)


def add_serve_core_args(parser: _ParserT) -> _ParserT:
    parser.add_argument(
        "model_tag",
        type=str,
        nargs="?",
        help="The model tag to serve (optional if specified in config)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Run in headless mode. See multi-node data parallel "
        "documentation for more details.",
    )
    parser.add_argument(
        "--api-server-count",
        "-asc",
        type=int,
        default=None,
        help="How many API server processes to run. "
        "Defaults to data_parallel_size if not specified.",
    )
    parser.add_argument(
        "--config",
        help="Read CLI options from a config file. "
        "Must be a YAML with the following options: "
        "https://docs.vllm.ai/en/latest/configuration/serve_args.html",
    )
    parser.add_argument(
        "--grpc",
        action="store_true",
        default=False,
        help="Launch a gRPC server instead of the HTTP OpenAI-compatible "
        "server. Requires: pip install vllm[grpc].",
    )
    return parser


def is_plain_help(argv: list[str]) -> bool:
    return any(arg in ("-h", "--help") for arg in argv) and not any(
        arg.startswith("--help=") for arg in argv
    )
