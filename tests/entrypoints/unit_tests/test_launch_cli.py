# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for vLLM CLI subcommands."""

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from vllm.entrypoints.cli import snapshot as snapshot_cli
from vllm.entrypoints.cli.launch import (
    LaunchSubcommand,
    RenderSubcommand,
    cmd_init,
)
from vllm.utils.argparse_utils import FlexibleArgumentParser

_MODULE_REPORT_PREFIX = "__VLLM_MODULES__="
_CLI_COMMAND_MODULES = {
    "vllm.entrypoints.cli.benchmark.main",
    "vllm.entrypoints.cli.collect_env",
    "vllm.entrypoints.cli.launch",
    "vllm.entrypoints.cli.openai",
    "vllm.entrypoints.cli.run_batch",
    "vllm.entrypoints.cli.serve",
    "vllm.entrypoints.cli.snapshot",
}


def _run_cli_module_probe(
    argv: list[str], tracked_modules: set[str]
) -> tuple[str, set[str]]:
    script = f"""
import json
import os
import sys

vllm_environment = {{
    name: value for name, value in os.environ.items() if name.startswith("VLLM_")
}}
from vllm.entrypoints.cli.main import main

sys.argv = ["vllm", *{argv!r}]
try:
    main()
except SystemExit as exc:
    if exc.code:
        raise
finally:
    assert {{
        name: value for name, value in os.environ.items() if name.startswith("VLLM_")
    }} == vllm_environment
    loaded = sorted(name for name in {tracked_modules!r} if name in sys.modules)
    print({_MODULE_REPORT_PREFIX!r} + json.dumps(loaded))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    report = result.stdout.rsplit(_MODULE_REPORT_PREFIX, 1)[1].splitlines()[0]
    return result.stdout, set(json.loads(report))


@pytest.fixture
def launch_parser():
    parser = FlexibleArgumentParser(description="test")
    subparsers = parser.add_subparsers(required=False, dest="subparser")
    LaunchSubcommand().subparser_init(subparsers)
    return parser


def test_subcommand_name():
    assert LaunchSubcommand().name == "launch"


def test_cmd_init_returns_subcommand():
    result = cmd_init()
    assert len(result) == 1
    assert isinstance(result[0], LaunchSubcommand)


# -- Parsing: `vllm launch render` --


def test_parse_launch_render(launch_parser):
    args = launch_parser.parse_args(["launch", "render", "--model", "test-model"])
    assert args.launch_component == "render"


def test_parse_launch_requires_component(launch_parser):
    with pytest.raises(SystemExit):
        launch_parser.parse_args(["launch", "--model", "test-model"])


def test_parse_launch_invalid_component(launch_parser):
    with pytest.raises(SystemExit):
        launch_parser.parse_args(["launch", "unknown", "--model", "test-model"])


# -- Dispatch --


def test_cmd_launch_render_calls_run():
    args = argparse.Namespace(model_tag=None, model="test-model")
    with patch("vllm.entrypoints.cli.launch.uvloop.run") as mock_uvloop_run:
        RenderSubcommand.cmd(args)
        mock_uvloop_run.assert_called_once()


def test_cmd_launch_model_tag_overrides():
    args = argparse.Namespace(
        model_tag="tag-model",
        model="original-model",
        launch_command=lambda a: None,
    )
    LaunchSubcommand.cmd(args)
    assert args.model == "tag-model"


def test_cmd_launch_model_tag_none():
    args = argparse.Namespace(
        model_tag=None,
        model="original-model",
        launch_command=lambda a: None,
    )
    LaunchSubcommand.cmd(args)
    assert args.model == "original-model"


def test_cmd_dispatches():
    called = {}

    def fake_dispatch(args):
        called["args"] = args

    args = argparse.Namespace(launch_command=fake_dispatch)
    LaunchSubcommand.cmd(args)
    assert "args" in called


# -- Module registration --


def test_subparser_init_returns_parser():
    parser = FlexibleArgumentParser(description="test")
    subparsers = parser.add_subparsers(required=False, dest="subparser")
    result = LaunchSubcommand().subparser_init(subparsers)
    assert isinstance(result, FlexibleArgumentParser)


def test_launch_registered_in_main():
    """Verify that launch module is importable as a CLI module."""
    import vllm.entrypoints.cli.launch as launch_module

    assert hasattr(launch_module, "cmd_init")
    subcmds = launch_module.cmd_init()
    assert any(s.name == "launch" for s in subcmds)


def test_top_level_help_does_not_import_torch_or_command_modules():
    stdout, loaded = _run_cli_module_probe(["--help"], _CLI_COMMAND_MODULES | {"torch"})

    compact_help = "".join(stdout.split())
    assert (
        "{chat,complete,serve,launch,bench,collect-env,run-batch,snapshot}"
        in compact_help
    )
    assert loaded == set()


def test_serve_help_imports_only_parser_dependencies():
    runtime_modules = {
        "torch",
        "uvloop",
        "vllm.entrypoints.openai.cli_args",
        "vllm.entrypoints.openai.api_server",
        "vllm.v1.executor.multiproc_executor",
        "vllm.v1.executor.uniproc_executor",
        "vllm.v1.metrics",
        "vllm.v1.metrics.prometheus",
    }
    stdout, loaded = _run_cli_module_probe(
        ["serve", "--help"], _CLI_COMMAND_MODULES | runtime_modules
    )

    assert "Launch a local OpenAI-compatible API server" in stdout
    assert "Config Groups:" not in stdout
    assert "vllm serve --help=all" in stdout
    assert "vllm serve --help=ModelConfig" in stdout
    assert "vllm serve --help=max-model-len" in stdout
    assert loaded == {"vllm.entrypoints.cli.serve"}


def test_cli_main_accepts_explicit_argv_without_mutating_sys_argv():
    from vllm.entrypoints.cli.main import main

    original_argv = sys.argv.copy()
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])

    assert exc_info.value.code == 0
    assert sys.argv == original_argv


def test_snapshot_actions_preserve_the_complete_vllm_environment(monkeypatch):
    from vllm.entrypoints.cli import main as cli_main

    calls: list[str] = []
    monkeypatch.setattr(
        cli_main,
        "_setup_cli_environment",
        lambda: os.environ.__setitem__("VLLM_UNEXPECTED_SETUP", "1"),
    )
    monkeypatch.setattr(
        snapshot_cli, "run_create", lambda _args: calls.append("create")
    )
    monkeypatch.setattr(
        snapshot_cli, "run_inspect", lambda _args: calls.append("inspect")
    )
    monkeypatch.setattr(
        snapshot_cli, "run_restore", lambda _args: calls.append("restore")
    )
    monkeypatch.setenv("VLLM_USER_SETTING", "configured")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    before = {
        name: value for name, value in os.environ.items() if name.startswith("VLLM_")
    }

    cli_main.main(
        [
            "snapshot",
            "create",
            "Qwen/Qwen3-0.6B",
            "--snapshot-dir",
            "/tmp/vllm-snapshot",
        ]
    )
    cli_main.main(["snapshot", "inspect", "/tmp/vllm-snapshot"])
    cli_main.main(["snapshot", "restore", "/tmp/vllm-snapshot"])

    after = {
        name: value for name, value in os.environ.items() if name.startswith("VLLM_")
    }
    assert calls == ["create", "inspect", "restore"]
    assert after == before


def test_rust_bench_sets_up_cli_environment_before_exec(monkeypatch):
    from vllm.entrypoints.cli.benchmark import main as benchmark_main
    from vllm.entrypoints.serve.utils import api_utils

    calls: list[str | tuple[str, list[str]]] = []
    monkeypatch.setattr(sys, "argv", ["vllm", "bench", "serve", "--port", "8000"])
    monkeypatch.setattr(benchmark_main.envs, "VLLM_USE_RUST_BENCH", True)
    monkeypatch.setattr(benchmark_main.envs, "VLLM_RUST_FRONTEND_PATH", "/vllm-rs")
    monkeypatch.setattr(api_utils, "cli_env_setup", lambda: calls.append("setup"))
    monkeypatch.setattr(
        benchmark_main.os,
        "execv",
        lambda path, argv: calls.append((path, argv)),
    )

    benchmark_main.maybe_exec_rust_bench()

    assert calls == [
        "setup",
        ("/vllm-rs", ["/vllm-rs", "bench", "serve", "--port", "8000"]),
    ]


def test_runtime_imports_cross_environment_override_barrier():
    runtime_imports = [
        "import vllm\nvllm.RequestOutput",
        "import vllm.compilation.compiler_interface",
        "import vllm.config",
        "import vllm.v1.worker.gpu_model_runner",
        "import vllm.v1.worker.gpu.model_runner",
    ]
    for runtime_import in runtime_imports:
        script = f"""
import os
{runtime_import}
from torch._inductor.lowering import FALLBACK_ALLOW_LIST

assert "vllm::runtime_override_probe" in FALLBACK_ALLOW_LIST
assert os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] == "1"
assert os.environ["TORCHINDUCTOR_COMPILE_THREADS"] == "1"
"""
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )

        assert result.returncode == 0, f"{runtime_import}\n{result.stderr}"


def test_vllm_entry_point_and_package_discovery_use_vllm_namespace():
    from setuptools import find_packages

    repository_root = Path(__file__).parents[3]
    configuration = tomllib.loads((repository_root / "pyproject.toml").read_text())
    entry_point = configuration["project"]["scripts"]["vllm"]
    assert entry_point == "vllm.entrypoints.cli.main:main"

    package_find = configuration["tool"]["setuptools"]["packages"]["find"]
    packages = find_packages(
        where=repository_root / package_find["where"][0],
        include=package_find["include"],
    )
    assert "vllm.snapshot" in packages
    assert not any(package.startswith("vllm_bootstrap") for package in packages)
    assert not (repository_root / "vllm_bootstrap").exists()

    module_name, _, attribute = entry_point.partition(":")
    assert callable(getattr(importlib.import_module(module_name), attribute))

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import vllm.snapshot; "
            "assert not {'torch', 'vllm.snapshot.controller', "
            "'vllm.snapshot.manifest', 'vllm.snapshot.server', "
            "'vllm.snapshot.types'}.intersection(sys.modules)",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def parse_snapshot(*argv: str):
    with patch.object(sys, "argv", ["vllm", "snapshot", *argv]):
        parser = FlexibleArgumentParser()
        subparsers = parser.add_subparsers(dest="subparser", required=True)
        snapshot_cli.SnapshotSubcommand().subparser_init(subparsers)
        return parser.parse_args(["snapshot", *argv])


def test_only_snapshot_restore_bypasses_the_general_parser(monkeypatch):
    from vllm.entrypoints.cli import main as cli_main

    calls: list[tuple[str, list[str]]] = []
    real_build_parser = cli_main._build_parser

    def build_parser(selected_name: str | None, use_flexible_parser: bool = False):
        calls.append(("parser", [selected_name or ""]))
        return real_build_parser(selected_name, use_flexible_parser)

    monkeypatch.setattr(cli_main, "_build_parser", build_parser)
    monkeypatch.setattr(
        snapshot_cli,
        "run_restore_cli",
        lambda argv: calls.append(("restore", argv)),
    )
    monkeypatch.setattr(snapshot_cli, "run_create", lambda _args: None)
    monkeypatch.setattr(snapshot_cli, "run_inspect", lambda _args: None)

    cli_main.main(["snapshot", "restore", "/tmp/qwen-snapshot"])
    cli_main.main(
        [
            "snapshot",
            "create",
            "Qwen/Qwen3-0.6B",
            "--snapshot-dir",
            "/tmp/qwen-snapshot",
        ]
    )
    cli_main.main(["snapshot", "inspect", "/tmp/qwen-snapshot"])

    assert calls[0] == ("restore", ["/tmp/qwen-snapshot"])
    assert calls[1][0] == "parser"
    assert calls[2][0] == "parser"


@pytest.mark.parametrize(
    "argv",
    [
        ["snapshot", "--help"],
        ["snapshot", "inspect", "--help"],
        ["snapshot", "restore", "--help"],
    ],
)
def test_snapshot_help_stays_stdlib_light(argv: list[str]):
    runtime_modules = {
        "torch",
        "uvloop",
        "vllm.entrypoints.openai.cli_args",
        "vllm.snapshot.controller",
        "vllm.snapshot.server",
        "vllm.v1.worker.gpu_model_runner",
    }

    stdout, loaded = _run_cli_module_probe(argv, runtime_modules)

    assert "snapshot" in stdout.lower()
    assert loaded == set()


def test_snapshot_create_help_uses_canonical_engine_parser():
    stdout, loaded = _run_cli_module_probe(
        ["snapshot", "create", "--help"],
        {
            "torch",
            "vllm.entrypoints.openai.cli_args",
            "vllm.snapshot.controller",
            "vllm.snapshot.server",
        },
    )

    assert "--tensor-parallel-size" in stdout
    assert loaded == {"torch", "vllm.entrypoints.openai.cli_args"}


def test_snapshot_help_is_registered():
    result = subprocess.run(
        [sys.executable, "-m", "vllm.entrypoints.cli.main", "snapshot", "--help"],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "create" in result.stdout
    assert "inspect" in result.stdout
    assert "restore" in result.stdout


def test_snapshot_create_parses_model_and_directory():
    args = parse_snapshot(
        "create", "Qwen/Qwen3-0.6B", "--snapshot-dir", "/tmp/qwen-snapshot"
    )

    assert args.snapshot_action == "create"
    assert args.model_tag == "Qwen/Qwen3-0.6B"
    assert args.snapshot_dir == "/tmp/qwen-snapshot"


def test_snapshot_create_parses_minimized_state_mode():
    args = parse_snapshot(
        "create",
        "Qwen/Qwen3-0.6B",
        "--snapshot-dir",
        "/tmp/qwen-snapshot",
        "--minimize-snapshot-state",
    )

    assert args.minimize_snapshot_state


def test_snapshot_inspect_parses_directory():
    args = parse_snapshot("inspect", "/tmp/qwen-snapshot")

    assert args.snapshot_action == "inspect"
    assert args.snapshot_dir == "/tmp/qwen-snapshot"


def test_snapshot_restore_parses_listener():
    args = parse_snapshot(
        "restore", "/tmp/qwen-snapshot", "--host", "127.0.0.1", "--port", "9000"
    )

    assert args.snapshot_action == "restore"
    assert args.snapshot_dir == "/tmp/qwen-snapshot"
    assert args.host == "127.0.0.1"
    assert args.port == 9000


def test_create_rejects_tp2():
    args = parse_snapshot(
        "create",
        "Qwen/Qwen3-0.6B",
        "--snapshot-dir",
        "/tmp/qwen-snapshot",
        "--revision",
        "model-sha",
        "--tensor-parallel-size",
        "2",
    )

    with pytest.raises(ValueError, match="tensor parallel size 1"):
        snapshot_cli.validate_create_args(args)


def test_create_requires_pinned_model_revision():
    args = parse_snapshot(
        "create", "Qwen/Qwen3-0.6B", "--snapshot-dir", "/tmp/qwen-snapshot"
    )

    with pytest.raises(ValueError, match="--revision"):
        snapshot_cli.validate_create_args(args)


@pytest.mark.parametrize(
    ("extra_args", "message"),
    [
        (("--api-key", "secret"), "API authentication"),
        (("--uds", "/tmp/vllm.sock"), "Unix domain sockets"),
        (
            ("--ssl-keyfile", "/tmp/key.pem", "--ssl-certfile", "/tmp/cert.pem"),
            "TLS",
        ),
        (("--middleware", "example.middleware"), "custom middleware"),
    ],
)
def test_create_rejects_frontends_the_restore_oracle_cannot_reach(
    extra_args: tuple[str, ...], message: str
):
    args = parse_snapshot(
        "create",
        "Qwen/Qwen3-0.6B",
        "--snapshot-dir",
        "/tmp/qwen-snapshot",
        "--revision",
        "model-sha",
        *extra_args,
    )

    with pytest.raises(ValueError, match=message):
        snapshot_cli.validate_create_args(args)


def test_create_rejects_environment_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_API_KEY", "secret")
    args = parse_snapshot(
        "create",
        "Qwen/Qwen3-0.6B",
        "--snapshot-dir",
        "/tmp/qwen-snapshot",
        "--revision",
        "model-sha",
    )

    with pytest.raises(ValueError, match="API authentication"):
        snapshot_cli.validate_create_args(args)
