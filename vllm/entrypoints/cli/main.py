# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The CLI entrypoint of vLLM."""

import argparse
import importlib
import importlib.metadata
import sys
from importlib.util import find_spec

from vllm.entrypoints.cli._utils import VLLM_SUBCMD_PARSER_EPILOG, is_plain_help
from vllm.logger import init_logger

logger = init_logger(__name__)

_COMMANDS = {
    "chat": (
        "vllm.entrypoints.cli.openai",
        "Generate chat completions via the running API server.",
    ),
    "complete": (
        "vllm.entrypoints.cli.openai",
        "Generate text completions based on the given prompt via the running "
        "API server.",
    ),
    "serve": (
        "vllm.entrypoints.cli.serve",
        "Launch a local OpenAI-compatible API server to serve LLM completions "
        "via HTTP.",
    ),
    "launch": (
        "vllm.entrypoints.cli.launch",
        "Launch individual vLLM components.",
    ),
    "bench": (
        "vllm.entrypoints.cli.benchmark.main",
        "vLLM bench subcommand.",
    ),
    "collect-env": (
        "vllm.entrypoints.cli.collect_env",
        "Start collecting environment information.",
    ),
    "run-batch": (
        "vllm.entrypoints.cli.run_batch",
        "Run batch prompts and write results to file.",
    ),
    "snapshot": (
        "vllm.entrypoints.cli.snapshot",
        "Create, inspect, or restore an initialized vLLM snapshot.",
    ),
}


def _selected_command(argv: list[str]) -> str | None:
    return next((arg for arg in argv if not arg.startswith("-")), None)


def _load_command(name: str):
    module_name, _ = _COMMANDS[name]
    module = importlib.import_module(module_name)
    for command in module.cmd_init():
        if command.name == name:
            return command
    raise RuntimeError(f"CLI module {module_name} did not register {name}")


def _build_parser(selected_name: str | None, use_flexible_parser: bool = False):
    parser_class = argparse.ArgumentParser
    if use_flexible_parser:
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        parser_class = FlexibleArgumentParser

    parser = parser_class(
        description="vLLM CLI",
        epilog=VLLM_SUBCMD_PARSER_EPILOG.format(subcmd="[subcommand]"),
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=importlib.metadata.version("vllm"),
    )
    subparsers = parser.add_subparsers(required=False, dest="subparser")

    selected_command = None
    for name, (_, help_text) in _COMMANDS.items():
        if name == selected_name:
            selected_command = _load_command(name)
            selected_command.subparser_init(subparsers).set_defaults(
                dispatch_function=selected_command.cmd
            )
        else:
            subparsers.add_parser(name, help=help_text, add_help=False)

    return parser, selected_command


def _setup_cli_environment() -> None:
    from vllm.entrypoints.serve.utils.api_utils import cli_env_setup

    cli_env_setup()


def _run_cli(argv: list[str]) -> None:
    if argv[:2] == ["snapshot", "restore"]:
        snapshot_module = importlib.import_module(_COMMANDS["snapshot"][0])
        snapshot_module.run_restore_cli(argv[2:])
        return

    if "--omni" in argv:
        _setup_cli_environment()
        if find_spec("vllm_omni") is None:
            logger.error(
                "--omni flag requires a valid instance of vllm-omni to be installed."
            )
            raise SystemExit(1)

        from vllm_omni.entrypoints.cli.main import main as omni_main

        logger.info("Delegating entrypoint handling to vllm-omni")
        omni_main()
        return

    selected_name = _selected_command(argv)
    if selected_name == "bench":
        benchmark_module = importlib.import_module(_COMMANDS["bench"][0])
        benchmark_module.maybe_exec_rust_bench()

        logger.debug(
            "Bench command detected, must ensure current platform is not "
            "UnspecifiedPlatform to avoid device type inference error"
        )
        from vllm import platforms

        if platforms.current_platform.is_unspecified():
            from vllm.platforms.cpu import CpuPlatform

            platforms.current_platform = CpuPlatform()
            logger.info(
                "Unspecified platform detected, switching to CPU Platform instead."
            )

    parser, selected_command = _build_parser(
        selected_name,
        use_flexible_parser=(
            selected_name is not None
            and not (
                (selected_name == "serve" and is_plain_help(argv))
                or (
                    selected_name == "snapshot"
                    and argv[1:2] != ["create"]
                    and is_plain_help(argv)
                )
            )
        )
        or any(arg.startswith("--help=") for arg in argv),
    )
    args = parser.parse_args(argv)
    if selected_command is not None and args.subparser == selected_command.name:
        selected_command.validate(args)

    if hasattr(args, "dispatch_function"):
        if args.subparser != "snapshot":
            _setup_cli_environment()
        args.dispatch_function(args)
    else:
        parser.print_help()


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if argv is None:
        _run_cli(args)
        return

    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], *args]
        _run_cli(args)
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main()
