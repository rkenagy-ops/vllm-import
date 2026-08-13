# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for vLLM CLI subcommands."""

import argparse
import json
import os
import subprocess
import sys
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
_MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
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


def test_cmd_init_returns_subcommand():
    result = cmd_init()
    assert len(result) == 1
    assert isinstance(result[0], LaunchSubcommand)
    assert result[0].name == "launch"


def test_parse_launch_render(launch_parser):
    args = launch_parser.parse_args(["launch", "render", "--model", "test-model"])
    assert args.launch_component == "render"


def test_parse_launch_requires_component(launch_parser):
    with pytest.raises(SystemExit):
        launch_parser.parse_args(["launch", "--model", "test-model"])


def test_parse_launch_invalid_component(launch_parser):
    with pytest.raises(SystemExit):
        launch_parser.parse_args(["launch", "unknown", "--model", "test-model"])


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

    assert (
        "{chat,complete,serve,launch,bench,collect-env,run-batch,snapshot}"
        in "".join(stdout.split())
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
    for argument in (
        "model_tag",
        "--headless",
        "--api-server-count",
        "-asc",
        "--config",
        "--grpc",
    ):
        assert argument in stdout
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


def test_snapshot_create_preserves_the_complete_vllm_environment(monkeypatch):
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

    after = {
        name: value for name, value in os.environ.items() if name.startswith("VLLM_")
    }
    assert calls == ["create"]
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


def parse_snapshot(*argv: str):
    with patch.object(sys, "argv", ["vllm", "snapshot", *argv]):
        parser = FlexibleArgumentParser()
        subparsers = parser.add_subparsers(dest="subparser", required=True)
        snapshot_cli.SnapshotSubcommand().subparser_init(subparsers)
        return parser.parse_args(["snapshot", *argv])


def test_snapshot_restore_forwards_to_lightweight_cli(monkeypatch):
    from vllm.entrypoints.cli import main as cli_main

    calls: list[list[str]] = []
    monkeypatch.setattr(
        snapshot_cli,
        "run_restore_cli",
        calls.append,
    )

    cli_main.main(["snapshot", "restore", "/tmp/qwen-snapshot"])

    assert calls == [["/tmp/qwen-snapshot"]]


@pytest.mark.parametrize(
    "argv",
    [
        ["snapshot", "--help"],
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


def test_snapshot_create_parses_model_directory_and_include_state():
    base_args = ("create", "Qwen/Qwen3-0.6B", "--snapshot-dir", "/tmp/qwen-snapshot")
    args = parse_snapshot(*base_args)

    assert args.snapshot_action == "create"
    assert args.model_tag == "Qwen/Qwen3-0.6B"
    assert args.snapshot_dir == "/tmp/qwen-snapshot"
    assert not args.include_model_state
    assert parse_snapshot(*base_args, "--include-model-state").include_model_state


def test_create_rejects_multi_worker_topology():
    for option, message in (
        ("--tensor-parallel-size", "tensor parallel size 1"),
        ("--prefill-context-parallel-size", "prefill context parallel size 1"),
    ):
        args = parse_snapshot(
            "create",
            "Qwen/Qwen3-0.6B",
            "--snapshot-dir",
            "/tmp/qwen-snapshot",
            "--revision",
            _MODEL_REVISION,
            option,
            "2",
        )

        with pytest.raises(ValueError, match=message):
            snapshot_cli.validate_create_args(args)


def test_compact_create_requires_immutable_remote_model(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    local_model = tmp_path / "model"
    local_model.mkdir()
    invalid_sources = (
        ("Qwen/Qwen3-0.6B", None),
        ("Qwen/Qwen3-0.6B", "main"),
        (str(local_model), _MODEL_REVISION),
    )
    for model, revision in invalid_sources:
        argv = ["create", model, "--snapshot-dir", "/tmp/qwen-snapshot"]
        if revision is not None:
            argv.extend(("--revision", revision))
        with pytest.raises(ValueError, match="immutable remote model"):
            snapshot_cli.validate_create_args(parse_snapshot(*argv))

    monkeypatch.setattr(snapshot_cli.platform, "system", lambda: "Linux")
    monkeypatch.setattr(snapshot_cli.platform, "machine", lambda: "x86_64")
    full_state = parse_snapshot(
        "create",
        str(local_model),
        "--snapshot-dir",
        "/tmp/qwen-snapshot",
        "--include-model-state",
    )
    snapshot_cli.validate_create_args(full_state)


@pytest.mark.parametrize(
    ("extra_args", "message"),
    [
        (("--api-key", "secret"), "API authentication"),
        (
            ("--ssl-keyfile", "/tmp/key.pem", "--ssl-certfile", "/tmp/cert.pem"),
            "TLS",
        ),
        (
            (
                "--speculative-config",
                '{"method":"ngram","num_speculative_tokens":3}',
            ),
            r"speculative decoding.*--include-model-state",
        ),
        (("--logprobs-mode", "raw_logits"), "log-probability mode"),
    ],
)
def test_create_rejects_unsupported_runtime_features(
    extra_args: tuple[str, ...],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
):
    args = parse_snapshot(
        "create",
        "Qwen/Qwen3-0.6B",
        "--snapshot-dir",
        "/tmp/qwen-snapshot",
        "--revision",
        _MODEL_REVISION,
        *extra_args,
    )

    with pytest.raises(ValueError, match=message):
        snapshot_cli.validate_create_args(args)

    if "--speculative-config" in extra_args:
        monkeypatch.setattr(snapshot_cli.platform, "system", lambda: "Linux")
        monkeypatch.setattr(snapshot_cli.platform, "machine", lambda: "x86_64")
        args.include_model_state = True
        snapshot_cli.validate_create_args(args)


def test_create_rejects_environment_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_API_KEY", "secret")
    args = parse_snapshot(
        "create",
        "Qwen/Qwen3-0.6B",
        "--snapshot-dir",
        "/tmp/qwen-snapshot",
        "--revision",
        _MODEL_REVISION,
    )

    with pytest.raises(ValueError, match="API authentication"):
        snapshot_cli.validate_create_args(args)
