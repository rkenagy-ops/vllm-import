# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for vLLM CLI subcommands."""

import argparse
import builtins
import importlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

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


def test_snapshot_dispatch_uses_cli_environment_setup(monkeypatch):
    from vllm.entrypoints.cli import main as cli_main

    calls = []
    monkeypatch.setattr(
        cli_main, "_setup_cli_environment", lambda: calls.append("setup")
    )
    monkeypatch.setattr(
        snapshot_cli, "run_inspect", lambda _args: calls.append("inspect")
    )

    cli_main.main(["snapshot", "inspect", "/tmp/vllm-snapshot"])

    assert calls == ["setup", "inspect"]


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


def test_vllm_entry_point_uses_bundled_bootstrap_package():
    from setuptools import find_packages
    from setuptools.config.pyprojecttoml import read_configuration

    repository_root = Path(__file__).parents[3]
    configuration = read_configuration(repository_root / "pyproject.toml", expand=False)
    entry_point = configuration["project"]["scripts"]["vllm"]
    assert entry_point == "vllm_bootstrap.main:main"

    package_find = configuration["tool"]["setuptools"]["packages"]["find"]
    packages = find_packages(
        where=repository_root / package_find["where"][0],
        include=package_find["include"],
    )
    assert "vllm_bootstrap" in packages
    assert "vllm_cli" not in packages
    entry_point_module = importlib.import_module(entry_point.partition(":")[0])
    assert entry_point_module.__file__ is not None
    assert Path(entry_point_module.__file__).resolve() == (
        repository_root / "vllm_bootstrap" / "main.py"
    )


def parse_snapshot(*argv: str):
    parser = FlexibleArgumentParser()
    subparsers = parser.add_subparsers(dest="subparser", required=True)
    snapshot_cli.SnapshotSubcommand().subparser_init(subparsers)
    return parser.parse_args(["snapshot", *argv])


def test_snapshot_restore_dispatches_without_runtime_imports(monkeypatch):
    dispatched: list[list[str]] = []
    snapshot_module = types.ModuleType("vllm_bootstrap.snapshot")
    snapshot_module.capture_snapshot_environment = lambda _env: None  # type: ignore[attr-defined]
    snapshot_module.main = lambda argv: dispatched.append(argv)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm_bootstrap.snapshot", snapshot_module)

    real_import = builtins.__import__

    def reject_runtime_import(name, *args, **kwargs):
        if name == "vllm" or name.startswith("vllm.") or name == "torch":
            raise AssertionError(f"lightweight restore imported {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_runtime_import)

    from vllm_bootstrap.main import main

    main(["snapshot", "restore", "/tmp/qwen-snapshot"])

    assert dispatched == [["restore", "/tmp/qwen-snapshot"]]


def test_non_snapshot_commands_use_the_existing_vllm_cli(monkeypatch):
    received_argv: list[list[str]] = []

    def fake_vllm_main() -> None:
        received_argv.append(sys.argv.copy())

    monkeypatch.setattr("vllm.entrypoints.cli.main.main", fake_vllm_main)

    from vllm_bootstrap.main import main

    main(["serve", "Qwen/Qwen3-0.6B"])

    assert received_argv == [
        [sys.argv[0], "serve", "Qwen/Qwen3-0.6B"],
    ]


def test_snapshot_environment_is_captured_before_runtime_imports(monkeypatch):
    from vllm_bootstrap.snapshot import (
        capture_snapshot_environment,
        snapshot_environment,
    )

    prior_environment = snapshot_environment()
    monkeypatch.setenv("VLLM_USER_SETTING", "configured")
    monkeypatch.delenv("TRITON_CACHE_AUTOTUNING", raising=False)

    def fake_vllm_main() -> None:
        os.environ["TRITON_CACHE_AUTOTUNING"] = "1"

    monkeypatch.setattr("vllm.entrypoints.cli.main.main", fake_vllm_main)

    from vllm_bootstrap.main import main

    try:
        main(["snapshot", "create", "Qwen/Qwen3-0.6B"])

        assert snapshot_environment()["VLLM_USER_SETTING"] == "configured"
        assert "TRITON_CACHE_AUTOTUNING" not in snapshot_environment()
    finally:
        capture_snapshot_environment(prior_environment)


def test_snapshot_restore_parser_stays_lightweight(monkeypatch, tmp_path: Path):
    from vllm_bootstrap.snapshot import cli

    restored: list[argparse.Namespace] = []
    monkeypatch.setattr(cli, "restore_snapshot", restored.append)
    artifact = tmp_path / "snapshot"

    cli.main(
        [
            "restore",
            str(artifact),
            "--host",
            "127.0.0.1",
            "--port",
            "9000",
        ]
    )

    assert len(restored) == 1
    assert restored[0].snapshot_dir == str(artifact)
    assert restored[0].host == "127.0.0.1"
    assert restored[0].port == 9000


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
