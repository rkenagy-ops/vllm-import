# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for vLLM CLI subcommands."""

import argparse
import dataclasses
import io
import json
import os
import select
import signal
import socket
import stat
import subprocess
import sys
import urllib.request
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import create_autospec, patch

import pytest

import vllm.snapshot.controller as snapshot_controller
from vllm.entrypoints.cli import snapshot as snapshot_cli
from vllm.entrypoints.cli.launch import (
    LaunchSubcommand,
    RenderSubcommand,
    cmd_init,
)
from vllm.snapshot.controller import (
    LocalSnapshotTools,
    ProcessInventory,
    SnapshotCreateError,
    SnapshotRestoreError,
    SnapshotTools,
    _TcpSocketRecord,
    create_snapshot,
    restore_snapshot,
)
from vllm.snapshot.manifest import (
    SnapshotCompatibilityError,
    SnapshotManifest,
    SnapshotSecurityError,
    read_manifest,
    validate_artifact_root,
    write_manifest_atomic,
)
from vllm.snapshot.server import (
    SnapshotCanaryError,
    run_engine_canary,
    run_snapshot_child,
)
from vllm.snapshot.types import Oracle, oracles_match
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
import sys

from vllm.entrypoints.cli.main import main

sys.argv = ["vllm", *{argv!r}]
try:
    main()
except SystemExit as exc:
    if exc.code:
        raise
finally:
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


def test_serve_help_imports_only_parser_dependencies():
    runtime_modules = {
        "torch",
        "uvloop",
        "vllm.entrypoints.openai.cli_args",
        "vllm.entrypoints.openai.api_server",
        "vllm.config",
        "vllm.engine.arg_utils",
        "vllm.v1.executor.multiproc_executor",
        "vllm.v1.executor.uniproc_executor",
        "vllm.v1.metrics",
        "vllm.v1.metrics.prometheus",
    }
    stdout, loaded = _run_cli_module_probe(
        ["serve", "--help"], _CLI_COMMAND_MODULES | runtime_modules
    )

    assert "Launch a local OpenAI-compatible API server" in stdout
    assert "Config Groups:" in stdout
    for group in (
        "Frontend",
        "ModelConfig",
        "LoadConfig",
        "AttentionConfig",
        "MambaConfig",
        "StructuredOutputsConfig",
        "ParallelConfig",
        "CacheConfig",
        "OffloadConfig",
        "MultiModalConfig",
        "LoRAConfig",
        "ObservabilityConfig",
        "SchedulerConfig",
        "CompilationConfig",
        "KernelConfig",
        "VllmConfig",
    ):
        assert group in stdout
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


@pytest.mark.parametrize("action", ["create", "restore"])
def test_snapshot_actions_preserve_the_complete_vllm_environment(
    monkeypatch: pytest.MonkeyPatch, action: str
):
    from vllm.entrypoints.cli import main as cli_main

    calls: list[str] = []
    monkeypatch.setattr(
        cli_main,
        "_setup_cli_environment",
        lambda: os.environ.__setitem__("VLLM_UNEXPECTED_SETUP", "1"),
    )
    callback = "run_create" if action == "create" else "run_restore_cli"
    monkeypatch.setattr(snapshot_cli, callback, lambda _args: calls.append(action))
    monkeypatch.setenv("VLLM_USER_SETTING", "configured")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    before = {
        name: value for name, value in os.environ.items() if name.startswith("VLLM_")
    }

    argv = (
        ["snapshot", "restore", "/tmp/vllm-snapshot"]
        if action == "restore"
        else [
            "snapshot",
            "create",
            "Qwen/Qwen3-0.6B",
            "--snapshot-dir=/tmp/vllm-snapshot",
        ]
    )
    cli_main.main(argv)

    after = {
        name: value for name, value in os.environ.items() if name.startswith("VLLM_")
    }
    assert calls == [action]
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


def test_snapshot_help_and_restore_dispatch_stay_lazy(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.entrypoints.cli import main as cli_main

    stdout, loaded = _run_cli_module_probe(["--help"], _CLI_COMMAND_MODULES | {"torch"})
    assert (
        "{chat,complete,serve,launch,bench,collect-env,run-batch,snapshot}"
        in "".join(stdout.split())
    )
    assert loaded == set()
    runtime_modules = {
        "torch",
        "uvloop",
        "vllm.entrypoints.openai.cli_args",
        "vllm.snapshot.controller",
        "vllm.snapshot.server",
        "vllm.v1.worker.gpu_model_runner",
    }
    for argv in (["snapshot", "--help"], ["snapshot", "restore", "--help"]):
        stdout, loaded = _run_cli_module_probe(argv, runtime_modules)
        assert "snapshot" in stdout.lower()
        assert loaded == set()

    calls: list[list[str]] = []
    monkeypatch.setattr(snapshot_cli, "run_restore_cli", calls.append)
    cli_main.main(["snapshot", "restore", "/tmp/qwen-snapshot"])
    assert calls == [["/tmp/qwen-snapshot"]]


def test_snapshot_create_cli_accepts_compact_and_full_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(snapshot_cli.platform, "system", lambda: "Linux")
    monkeypatch.setattr(snapshot_cli.platform, "machine", lambda: "x86_64")
    base = ("create", "Qwen/Qwen3-0.6B", "--snapshot-dir=/tmp/snapshot")
    compact = parse_snapshot(*base, "--revision", _MODEL_REVISION)
    local_model = tmp_path / "model"
    local_model.mkdir()
    full = parse_snapshot(
        "create",
        str(local_model),
        "--snapshot-dir=/tmp/snapshot",
        "--include-model-state",
    )

    snapshot_cli.validate_create_args(compact)
    snapshot_cli.validate_create_args(full)
    assert (compact.model_tag, compact.include_model_state) == (
        "Qwen/Qwen3-0.6B",
        False,
    )
    assert (full.model_tag, full.include_model_state) == (str(local_model), True)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("pcp2", "prefill context parallel size 1"),
        ("remote-missing", "immutable remote model"),
        ("remote-mutable", "immutable remote model"),
        ("local-compact", "immutable remote model"),
        ("raw-logits", "log-probability mode"),
        ("speculative", r"speculative decoding.*--include-model-state"),
        ("env-api-key", "API authentication"),
    ],
)
def test_snapshot_create_rejects_invalid_config(
    case: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    model = "Qwen/Qwen3-0.6B"
    argv = ["create", model, "--snapshot-dir=/tmp/snapshot"]
    if case == "local-compact":
        local_model = tmp_path / "model"
        local_model.mkdir()
        argv[1] = str(local_model)
    if case not in {"remote-missing", "local-compact"}:
        argv += ["--revision", "main" if case == "remote-mutable" else _MODEL_REVISION]
    extras = {
        "pcp2": ["--prefill-context-parallel-size", "2"],
        "raw-logits": ["--logprobs-mode", "raw_logits"],
        "speculative": [
            "--speculative-config",
            '{"method":"ngram","num_speculative_tokens":3}',
        ],
    }
    argv += extras.get(case, [])
    if case == "env-api-key":
        monkeypatch.setenv("VLLM_API_KEY", "secret")

    with pytest.raises(ValueError, match=message):
        snapshot_cli.validate_create_args(parse_snapshot(*argv))


def _oracle(
    token_ids: tuple[int, ...] = (12095,),
    text: str = " Paris",
    logprob: float = -0.125,
) -> Oracle:
    return Oracle(token_ids, text, logprob)


def _manifest(**changes: object) -> SnapshotManifest:
    manifest = SnapshotManifest(
        schema_version=1,
        boundary="post-engine-init-pre-http-bind",
        complete=True,
        created_at="2026-08-06T00:00:00Z",
        artifact_bytes=8,
        source_revision="source-sha",
        binary_revision="binary-sha",
        python_version="3.12.3",
        torch_version="2.9.0",
        cuda_runtime="12.9",
        driver_version="575.57.08",
        criu_version="4.1",
        cuda_checkpoint_sha256="a" * 64,
        kernel_release="6.8.0",
        host_id="host-a",
        gpu_name="NVIDIA A10",
        gpu_uuid="GPU-abc",
        model="Qwen/Qwen3-0.6B",
        served_model_name="Qwen/Qwen3-0.6B",
        model_revision="model-sha",
        tokenizer_revision="tokenizer-sha",
        engine_argv=("Qwen/Qwen3-0.6B",),
        environment=(("VLLM_USE_V1", "1"),),
        process_tree=(100, 101),
        cuda_holders=(101,),
        socket_inventory=(),
        oracle_token_ids=(12095,),
        oracle_text=" Paris",
        oracle_sampled_token_logprob=-0.125,
    )
    return dataclasses.replace(manifest, **changes)


def _fake_snapshot_tools(*, fail_dump: bool = False) -> Any:
    tools = create_autospec(SnapshotTools, instance=True)
    tools.launch_child.return_value = 100
    tools.wait_ready.return_value = _oracle()
    tools.inventory.return_value = ProcessInventory(100, (100, 101), (101,), ())

    def make_manifest(args, engine_argv, inventory, oracle, _workdir):
        return _manifest(
            boundary=(
                "post-engine-init-pre-http-bind"
                if args.include_model_state
                else "post-engine-init-reloadable-state-released"
            ),
            engine_argv=engine_argv,
            process_tree=inventory.process_tree,
            cuda_holders=inventory.cuda_holders,
            oracle_token_ids=oracle.token_ids,
            oracle_text=oracle.text,
            oracle_sampled_token_logprob=oracle.sampled_token_logprob,
        )

    tools.make_manifest.side_effect = make_manifest
    tools.publish.side_effect = write_manifest_atomic
    tools.current_identity.side_effect = lambda manifest: manifest
    tools.restore.return_value = 100
    tools.request_oracle.return_value = _oracle()
    if fail_dump:
        tools.dump.side_effect = RuntimeError("dump failed")
    return tools


async def _record(events: list[str], event: str, value=None):
    events.append(event)
    return value


async def _return_none() -> None:
    return None


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.asyncio
async def test_snapshot_child_lifecycle_and_failure_nonpublication(compact: bool):
    events: list[str] = []

    @asynccontextmanager
    async def engine_context():
        events.append("engine-ready")
        yield object()

    await run_snapshot_child(
        engine_context=engine_context(),
        run_canary=lambda _engine: _record(events, "canary", _oracle()),
        prepare_snapshot=lambda: events.append("streams-detached"),
        write_ready=lambda _oracle: events.append("ready-written"),
        wait_for_release=lambda: _record(events, "released"),
        bind_and_serve=lambda _engine: _record(events, "http-bound"),
        release_reloadable_state=(
            (lambda _engine: _record(events, "release-state")) if compact else None
        ),
        restore_reloadable_state=(
            (lambda _engine: _record(events, "restore-state")) if compact else None
        ),
    )
    expected = ["engine-ready", "canary"]
    if compact:
        expected += ["release-state", "restore-state", "canary", "release-state"]
    expected += ["streams-detached", "ready-written", "released"]
    if compact:
        expected.append("restore-state")
    assert events == [*expected, "http-bound"]

    if not compact:
        return

    failure_events: list[str] = []
    canaries = iter((_oracle(), _oracle((42,), " Lyon")))

    @asynccontextmanager
    async def failing_context():
        yield object()

    async def next_canary(_engine: object) -> Oracle:
        return next(canaries)

    with pytest.raises(SnapshotCanaryError, match="--include-model-state"):
        await run_snapshot_child(
            engine_context=failing_context(),
            run_canary=next_canary,
            prepare_snapshot=lambda: failure_events.append("streams-detached"),
            write_ready=lambda _oracle: failure_events.append("ready-written"),
            wait_for_release=_return_none,
            bind_and_serve=lambda _engine: _return_none(),
            release_reloadable_state=lambda _engine: _return_none(),
            restore_reloadable_state=lambda _engine: _return_none(),
        )
    assert failure_events == []


@pytest.mark.asyncio
async def test_snapshot_canary_records_logprob_alias_and_fixed_tolerance(
    monkeypatch: pytest.MonkeyPatch,
):
    candidate = SimpleNamespace(
        token_ids=[12095],
        text=" Paris",
        logprobs=[{12095: SimpleNamespace(logprob=-0.125)}],
    )

    class FakeEngine:
        sampling_params = None

        async def generate(self, _prompt, sampling_params, **_kwargs):
            self.sampling_params = sampling_params
            yield SimpleNamespace(outputs=[candidate])

    engine = FakeEngine()
    assert await run_engine_canary(engine, "The capital of France is") == _oracle()
    assert engine.sampling_params is not None
    assert (
        engine.sampling_params.temperature,
        engine.sampling_params.min_tokens,
        engine.sampling_params.max_tokens,
        engine.sampling_params.seed,
        engine.sampling_params.logprobs,
    ) == (0, 1, 1, 0, 0)

    captured: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, timeout: int):
        assert timeout == 120
        captured.append(request)
        return io.BytesIO(
            b'{"choices":[{"token_ids":[12095],"text":" Paris",'
            b'"logprobs":{"token_logprobs":[-0.125]}}]}'
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    manifest = _manifest(model="source-model", served_model_name="snapshot-alias")
    assert LocalSnapshotTools().request_oracle("::", 8000, manifest) == _oracle()
    assert isinstance(captured[0].data, bytes)
    payload = json.loads(captured[0].data)
    assert (payload["model"], payload["logprobs"], payload["min_tokens"]) == (
        "snapshot-alias",
        0,
        1,
    )
    assert oracles_match(_oracle(logprob=-100.0), _oracle(logprob=-100.0005))
    assert not oracles_match(_oracle(logprob=-100.0), _oracle(logprob=-100.002))


def test_snapshot_create_outcomes_and_child_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    old_umask = os.umask(0)
    try:
        for include_model_state in (False, True):
            target = (
                tmp_path / "private-parent" / "full"
                if include_model_state
                else tmp_path / "compact"
            )
            tools = _fake_snapshot_tools()
            create_snapshot(
                argparse.Namespace(
                    snapshot_dir=str(target),
                    model_tag="Qwen/Qwen3-0.6B",
                    include_model_state=include_model_state,
                ),
                engine_argv=(
                    "Qwen/Qwen3-0.6B",
                    "--snapshot-dir",
                    str(target),
                    "--dtype",
                    "float16",
                    *(("--include-model-state",) if include_model_state else ()),
                ),
                tools=tools,
            )
            manifest = read_manifest(target)
            expected_argv: tuple[str, ...] = (
                "Qwen/Qwen3-0.6B",
                "--dtype",
                "float16",
            )
            if not include_model_state:
                expected_argv += ("--enable-sleep-mode",)
            assert manifest.engine_argv == expected_argv
            assert manifest.boundary == (
                "post-engine-init-pre-http-bind"
                if include_model_state
                else "post-engine-init-reloadable-state-released"
            )
            tools.launch_child.assert_called_once_with(
                target, expected_argv, include_model_state=include_model_state
            )
            assert stat.S_IMODE(target.stat().st_mode) == 0o700
            assert stat.S_IMODE((target / "manifest.json").stat().st_mode) == 0o600
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE((tmp_path / "private-parent").stat().st_mode) == 0o700

    captured: dict[str, object] = {}

    class Child:
        pid = 123

    def fake_popen(command: list[str], **kwargs: object) -> Child:
        captured["command"] = command
        captured.update(kwargs)
        return Child()

    workdir = tmp_path / "child"
    workdir.mkdir()
    monkeypatch.setattr(snapshot_controller.subprocess, "Popen", fake_popen)
    assert (
        LocalSnapshotTools().launch_child(
            workdir, ("Qwen/Qwen3-0.6B",), include_model_state=False
        )
        == 123
    )
    command = captured["command"]
    assert isinstance(command, list)
    assert str(workdir / "ready.json") in command
    assert str(workdir / "release.json") in command
    assert "cwd" not in captured


def test_snapshot_create_cleanup_preserves_live_child_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def args(target: Path) -> argparse.Namespace:
        return argparse.Namespace(
            snapshot_dir=str(target),
            model_tag="Qwen/Qwen3-0.6B",
            include_model_state=False,
        )

    failed = tmp_path / "failed"
    failing_tools = _fake_snapshot_tools(fail_dump=True)
    with pytest.raises(RuntimeError, match="dump failed"):
        create_snapshot(args(failed), tools=failing_tools)
    failing_tools.abort_create.assert_called_once()
    assert not failed.exists()

    for failure_stage in ("make_manifest", "publish"):
        target = tmp_path / f"failed-{failure_stage}"
        failed_after_dump = _fake_snapshot_tools()
        getattr(failed_after_dump, failure_stage).side_effect = RuntimeError(
            f"{failure_stage} failed"
        )
        with pytest.raises(RuntimeError, match=f"{failure_stage} failed"):
            create_snapshot(args(target), tools=failed_after_dump)
        failed_after_dump.verify_dead.assert_called_once()
        failed_after_dump.abort_create.assert_not_called()
        assert not target.exists()

    signals: list[tuple[int, signal.Signals]] = []
    active_tools = LocalSnapshotTools()

    def record_signal(pid: int, signum: signal.Signals) -> None:
        assert pid in active_tools._children
        signals.append((pid, signum))

    monkeypatch.setattr(snapshot_controller.os, "killpg", record_signal)
    active_tools._children[99] = cast(
        Any, SimpleNamespace(poll=lambda: 0, wait=lambda _timeout: None)
    )
    active_tools.abort_create(98, None)
    active_tools.abort_create(99, None)
    assert signals == []

    def configure(
        tools: LocalSnapshotTools,
        inventory: ProcessInventory,
        wait: Any,
        poll: Any = None,
    ) -> None:
        tools._children[inventory.root_pid] = cast(
            Any, SimpleNamespace(poll=poll or (lambda: None), wait=wait)
        )
        monkeypatch.setattr(tools, "preflight", lambda *_args: None)
        monkeypatch.setattr(
            tools, "launch_child", lambda *_args, **_kwargs: inventory.root_pid
        )
        monkeypatch.setattr(tools, "wait_ready", lambda *_args: _oracle())
        monkeypatch.setattr(tools, "inventory", lambda _pid: inventory)
        monkeypatch.setattr(tools, "dump", lambda *_args: None)

    timeout_waits: list[float] = []

    def timeout_once(timeout: float) -> None:
        timeout_waits.append(timeout)
        if len(timeout_waits) == 1:
            raise subprocess.TimeoutExpired("snapshot child", timeout)

    active_tools = LocalSnapshotTools()
    configure(active_tools, ProcessInventory(100, (100,), (100,), ()), timeout_once)
    with pytest.raises(subprocess.TimeoutExpired):
        create_snapshot(args(tmp_path / "timeout"), tools=active_tools)
    assert signals[-1] == (100, signal.SIGKILL)
    assert timeout_waits == [10, 10]

    survivor_waits: list[float] = []
    active_tools = LocalSnapshotTools()

    def reaped_root() -> int:
        assert 200 in active_tools._children
        return 0

    configure(
        active_tools,
        ProcessInventory(200, (200, 201), (201,), ()),
        lambda timeout: survivor_waits.append(timeout),
        reaped_root,
    )

    def survivor(pid: int, _signal: int) -> None:
        if pid == 200:
            raise ProcessLookupError

    monkeypatch.setattr(snapshot_controller.os, "kill", survivor)
    signal_count = len(signals)
    with pytest.raises(SnapshotCreateError, match="process survived.*201"):
        create_snapshot(args(tmp_path / "survivor"), tools=active_tools)
    assert len(signals) == signal_count
    assert survivor_waits == [10]


def test_snapshot_restore_rejects_identity_and_manages_pinned_lifecycle(tmp_path: Path):
    artifact = tmp_path / "snapshot"
    artifact.mkdir(mode=0o700)
    write_manifest_atomic(artifact, _manifest())
    args = argparse.Namespace(snapshot_dir=str(artifact), host="127.0.0.1", port=9000)

    identity_mismatch = _fake_snapshot_tools()
    identity_mismatch.current_identity.side_effect = lambda manifest: (
        dataclasses.replace(manifest, model_revision="different")
    )
    with pytest.raises(SnapshotCompatibilityError, match="model_revision"):
        restore_snapshot(args, tools=identity_mismatch)
    identity_mismatch.restore.assert_not_called()

    successful = _fake_snapshot_tools()
    restore_snapshot(args, tools=successful)
    successful.complete_restore.assert_called_once_with(100)
    successful.cleanup.assert_not_called()

    oracle_mismatch = _fake_snapshot_tools()
    oracle_mismatch.request_oracle.return_value = _oracle(logprob=-0.5)
    with pytest.raises(SnapshotRestoreError, match="oracle mismatch"):
        restore_snapshot(args, tools=oracle_mismatch)
    oracle_mismatch.cleanup.assert_called_once()
    oracle_mismatch.complete_restore.assert_not_called()

    primary = RuntimeError("canary failed")
    failed_cleanup = _fake_snapshot_tools()
    failed_cleanup.request_oracle.side_effect = primary
    failed_cleanup.cleanup.side_effect = RuntimeError("pidfd cleanup incomplete")
    with pytest.raises(
        SnapshotRestoreError,
        match="canary failed.*pidfd cleanup incomplete",
    ) as caught:
        restore_snapshot(args, tools=failed_cleanup)
    assert caught.value.__cause__ is primary


def test_snapshot_identity_ignores_an_unrelated_enclosing_git_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package = tmp_path / "outer" / ".venv" / "site-packages" / "vllm"
    package.mkdir(parents=True)
    origin = package / "__init__.py"
    origin.write_text("")
    tools = LocalSnapshotTools()

    monkeypatch.setattr(
        snapshot_controller.importlib.util,
        "find_spec",
        lambda _name: SimpleNamespace(origin=str(origin)),
    )
    monkeypatch.setattr(tools, "_binary_revision", lambda: "wheel-version")
    monkeypatch.setattr(tools, "_gpu_identity", lambda: ("gpu", "uuid", "driver"))
    monkeypatch.setattr(tools, "_torch_identity", lambda: ("torch", "cuda"))
    monkeypatch.setattr(tools, "_version", lambda _command: "criu")
    monkeypatch.setattr(tools, "_sha256", lambda _path: "sha256")
    monkeypatch.setattr(tools, "_environment_identity", lambda: ())
    read_text = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *args, **kwargs: (
            "machine-id"
            if path == Path("/etc/machine-id")
            else read_text(path, *args, **kwargs)
        ),
    )

    def git(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        if "ls-files" in command:
            raise subprocess.CalledProcessError(1, command)
        output = "" if "status" in command else "unrelated-sha\n"
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(tools, "_run", git)
    identity = tools.current_identity(_manifest())

    assert identity.source_revision == "wheel-version"


@pytest.mark.parametrize(
    ("change", "message", "via_restore"),
    [
        ("{", "JSON", True),
        ({"schema_version": 2}, "schema_version", False),
        ({"complete": 1}, "complete", False),
        ({"boundary": "future-boundary"}, "boundary", False),
        ({"process_tree": []}, "process_tree", False),
        ({"process_tree": [0]}, "process_tree", False),
        ({"process_tree": [2**31]}, "process_tree", False),
        ({"process_tree": [100, 100]}, "process_tree", False),
        ({"cuda_holders": [0, 101, 101, 999]}, "cuda_holders", False),
        ({"oracle_token_ids": []}, "oracle", False),
        ({"oracle_sampled_token_logprob": 10**1000}, "oracle", False),
        ({"oracle_sampled_token_logprob": float("nan")}, "oracle", False),
    ],
)
def test_snapshot_manifest_rejects_invalid_runtime_state_before_restore(
    tmp_path: Path,
    change: str | dict[str, object],
    message: str,
    via_restore: bool,
):
    artifact = tmp_path / "snapshot"
    artifact.mkdir(mode=0o700)
    payload = dataclasses.asdict(_manifest())
    if isinstance(change, dict):
        payload.update(change)
    manifest_path = artifact / "manifest.json"
    manifest_path.write_text(change if isinstance(change, str) else json.dumps(payload))
    manifest_path.chmod(0o600)

    if via_restore:
        tools = _fake_snapshot_tools()
        args = argparse.Namespace(
            snapshot_dir=str(artifact), host="127.0.0.1", port=9000
        )
        with pytest.raises(SnapshotCompatibilityError, match=message):
            restore_snapshot(args, tools=tools)
        tools.restore.assert_not_called()
    else:
        with pytest.raises(SnapshotCompatibilityError, match=message):
            read_manifest(artifact)


def _local_restore_artifact(tmp_path: Path, name: str = "snapshot") -> Path:
    artifact = tmp_path / name
    artifact.mkdir(mode=0o700)
    (artifact / "child.log").write_bytes(b"startup log")
    (artifact / "child.log.snapshot-size").write_text("11\n")
    return artifact


def _read_restored_pid(artifact: Path, command: list[str], **_kwargs: object):
    return subprocess.CompletedProcess(
        command, 0, (artifact / "restored.pid").read_text(), ""
    )


def _fake_restored_tree(
    tools: LocalSnapshotTools,
    monkeypatch: pytest.MonkeyPatch,
    artifact: Path,
    states: dict[int, tuple[int, int, int, int]],
    state_reader: Any = None,
) -> None:
    command: tuple[str, ...] = (sys.executable, "-m", "vllm.snapshot.server")
    command += ("--release-file", str(artifact / "release.json"))
    monkeypatch.setattr(tools, "_process_state", state_reader or states.__getitem__)
    monkeypatch.setattr(tools, "_process_states", lambda: dict(states))
    monkeypatch.setattr(tools, "_process_command", lambda _pid: command)


def _fake_pidfds(
    monkeypatch: pytest.MonkeyPatch, *pids: int
) -> tuple[list[tuple[int, signal.Signals]], dict[int, tuple[int, int]]]:
    pipes = {pid: os.pipe() for pid in pids}
    pid_by_fd = {read_fd: pid for pid, (read_fd, _write_fd) in pipes.items()}
    signals: list[tuple[int, signal.Signals]] = []
    monkeypatch.setattr(
        snapshot_controller.os,
        "pidfd_open",
        lambda pid: pipes[pid][0],
        raising=False,
    )

    def send(pidfd: int, signum: signal.Signals, _siginfo: None, _flags: int) -> None:
        pid = pid_by_fd[pidfd]
        signals.append((pid, signum))
        if signum == signal.SIGKILL:
            os.write(pipes[pid][1], b"x")

    monkeypatch.setattr(
        snapshot_controller.signal, "pidfd_send_signal", send, raising=False
    )
    return signals, pipes


def _close_pipes(pipes: dict[int, tuple[int, int]]) -> None:
    for pipe in pipes.values():
        for descriptor in pipe:
            with suppress(OSError):
                os.close(descriptor)


def test_snapshot_restore_failure_aborts_without_signaling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    artifact = _local_restore_artifact(tmp_path)
    tools = LocalSnapshotTools()
    cleaned: list[int] = []
    monkeypatch.setattr(tools, "cleanup", cleaned.append)
    primary = RuntimeError("criu failed")

    def failed_restore(action: str, root: Path, _arguments: list[str]) -> None:
        assert action == "restore"
        (root / "restored.pid").write_text("222\n")
        raise primary

    monkeypatch.setattr(tools, "_criu", failed_restore)
    with pytest.raises(RuntimeError, match="criu failed") as caught:
        tools.restore(artifact, _manifest())
    assert caught.value is primary
    assert cleaned == []
    assert json.loads((artifact / "release.json").read_text())["release"] is False


@pytest.mark.parametrize(
    ("payload", "message"),
    [(None, "missing"), ("invalid\n", "invalid"), ("333\n", "does not match")],
)
def test_snapshot_restore_rejects_unpinned_pidfiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    payload: str | None,
    message: str,
):
    artifact = _local_restore_artifact(tmp_path)
    tools = LocalSnapshotTools()
    monkeypatch.setattr(
        tools, "_run", lambda command, **kwargs: _read_restored_pid(artifact, command)
    )
    signaled: list[int] = []
    monkeypatch.setattr(tools, "cleanup", signaled.append)

    def restore(_action: str, root: Path, _arguments: list[str]) -> None:
        if payload is not None:
            (root / "restored.pid").write_text(payload)

    monkeypatch.setattr(tools, "_criu", restore)
    with pytest.raises(SnapshotRestoreError, match=message):
        tools.restore(artifact, _manifest())
    assert signaled == []
    assert json.loads((artifact / "release.json").read_text())["release"] is False


def test_snapshot_restore_pins_and_cleans_the_exact_process_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    artifact = _local_restore_artifact(tmp_path)
    tools = LocalSnapshotTools()
    states = {100: (1, 100, 100, 10), 101: (100, 101, 100, 11)}
    monkeypatch.setattr(tools, "_read_restored_pid", lambda _path: 100)
    _fake_restored_tree(tools, monkeypatch, artifact, states)
    monkeypatch.setattr(tools, "_criu", lambda *_args: None)

    signals, pipes = _fake_pidfds(monkeypatch, *states)
    monkeypatch.setattr(snapshot_controller.time, "sleep", lambda _seconds: None)
    try:
        assert tools.restore(artifact, _manifest()) == 100
        with socket.socket() as available:
            available.bind(("127.0.0.1", 0))
            port = available.getsockname()[1]
        tools.release(artifact, "127.0.0.1", port)
        close_calls: list[int] = []
        real_close = os.close

        def flaky_close(descriptor: int) -> None:
            close_calls.append(descriptor)
            if len(close_calls) == 2:
                raise OSError("close failed")
            real_close(descriptor)

        with monkeypatch.context() as cleanup_patch:
            cleanup_patch.setattr(snapshot_controller.os, "close", flaky_close)
            tools.cleanup(100)
        assert len(close_calls) == 2
        assert signals == [
            (100, signal.SIGTERM),
            (101, signal.SIGTERM),
            (100, signal.SIGKILL),
            (101, signal.SIGKILL),
        ]
        with pytest.raises(SnapshotRestoreError, match="no pinned restore"):
            tools.cleanup(100)
    finally:
        _close_pipes(pipes)


def test_snapshot_restore_rejects_pidfd_poll_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    artifact = _local_restore_artifact(tmp_path)
    tools = LocalSnapshotTools()
    states = {100: (1, 100, 100, 10), 101: (100, 101, 100, 11)}
    monkeypatch.setattr(tools, "_read_restored_pid", lambda _path: 100)
    monkeypatch.setattr(tools, "_criu", lambda *_args: None)
    _fake_restored_tree(tools, monkeypatch, artifact, states)
    _signals, pipes = _fake_pidfds(monkeypatch, *states)
    try:
        tools.restore(artifact, _manifest())

        class ErrorPoll:
            def __init__(self) -> None:
                self.descriptors: list[int] = []

            def register(self, descriptor: int, _events: int) -> None:
                self.descriptors.append(descriptor)

            def poll(self, _timeout: int) -> list[tuple[int, int]]:
                return [(descriptor, select.POLLERR) for descriptor in self.descriptors]

        monkeypatch.setattr(snapshot_controller.select, "poll", ErrorPoll)
        with pytest.raises(SnapshotRestoreError, match="poll failed"):
            tools.cleanup(100)
        assert 100 in tools._restored_processes
    finally:
        _close_pipes(pipes)


def test_snapshot_restore_closes_partial_pin_on_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    artifact = _local_restore_artifact(tmp_path)
    tools = LocalSnapshotTools()
    states = {100: (1, 100, 100, 10), 101: (100, 101, 100, 11)}
    monkeypatch.setattr(tools, "_read_restored_pid", lambda _path: 100)
    monkeypatch.setattr(tools, "_criu", lambda *_args: None)
    state_reads: list[int] = []

    def read_state(pid: int) -> tuple[int, int, int, int]:
        state_reads.append(pid)
        return states[pid]

    _fake_restored_tree(tools, monkeypatch, artifact, states, read_state)
    read_fd, write_fd = os.pipe()

    def interrupt_after_root(pid: int) -> int:
        if pid == 100:
            return read_fd
        raise KeyboardInterrupt

    monkeypatch.setattr(
        snapshot_controller.os, "pidfd_open", interrupt_after_root, raising=False
    )
    try:
        with pytest.raises(KeyboardInterrupt):
            tools.restore(artifact, _manifest())
        assert state_reads == []
        with pytest.raises(OSError):
            os.fstat(read_fd)
        with pytest.raises(SnapshotRestoreError, match="no pinned restore"):
            tools.cleanup(100)
    finally:
        for descriptor in (read_fd, write_fd):
            with suppress(OSError):
                os.close(descriptor)


def test_snapshot_restore_never_targets_a_reused_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    artifact = _local_restore_artifact(tmp_path)
    tools = LocalSnapshotTools()
    original = (1, 100, 100, 10)
    reused = (1, 100, 100, 20)
    root_states = iter((original, reused))
    live_states = {100: original, 101: (100, 101, 100, 11)}

    def read_state(pid: int) -> tuple[int, int, int, int]:
        return next(root_states) if pid == 100 else live_states[pid]

    monkeypatch.setattr(tools, "_read_restored_pid", lambda _path: 100)
    _fake_restored_tree(tools, monkeypatch, artifact, live_states, read_state)
    monkeypatch.setattr(tools, "_criu", lambda *_args: None)
    signals, pipes = _fake_pidfds(monkeypatch, *live_states)
    try:
        with pytest.raises(SnapshotRestoreError, match="changed during verification"):
            tools.restore(artifact, _manifest())
        with pytest.raises(SnapshotRestoreError, match="no pinned restore"):
            tools.cleanup(100)
        assert signals == []
    finally:
        _close_pipes(pipes)


@pytest.mark.parametrize(
    ("parents", "message"),
    [
        ({100: 1}, "could not be pinned"),
        ({100: 1, 101: 100, 102: 100}, "restored session"),
        ({100: 1, 101: 100, 102: 1}, "restored session"),
    ],
)
def test_snapshot_restore_rejects_missing_or_unexpected_session_processes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parents: dict[int, int],
    message: str,
):
    artifact = _local_restore_artifact(tmp_path)
    tools = LocalSnapshotTools()
    live_states = {pid: (parent, pid, 100, pid - 90) for pid, parent in parents.items()}
    monkeypatch.setattr(tools, "_read_restored_pid", lambda _path: 100)
    monkeypatch.setattr(tools, "_criu", lambda *_args: None)
    _fake_restored_tree(tools, monkeypatch, artifact, live_states)
    signals, pipes = _fake_pidfds(monkeypatch, *live_states)
    try:
        with pytest.raises(SnapshotRestoreError, match=message):
            tools.restore(artifact, _manifest())
        assert signals == []
    finally:
        _close_pipes(pipes)


def test_snapshot_release_replaces_a_stale_temporary_file(
    tmp_path: Path,
):
    artifact = _local_restore_artifact(tmp_path)
    tools = LocalSnapshotTools()

    (artifact / "release.json.tmp").write_text("stale")
    with socket.socket() as available:
        available.bind(("127.0.0.1", 0))
        port = available.getsockname()[1]
    tools.release(artifact, "127.0.0.1", port)
    assert (artifact / "release.json").is_file()
    assert not (artifact / "release.json.tmp").exists()


def test_snapshot_private_path_and_link_remap_security(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)
    with pytest.raises(SnapshotSecurityError, match="symlink"):
        validate_artifact_root(linked, creating=False)

    unsafe = tmp_path / "unsafe"
    unsafe.mkdir()
    unsafe.chmod(0o777)
    with pytest.raises(SnapshotSecurityError, match="world-writable"):
        validate_artifact_root(unsafe / "snapshot", creating=True)

    capture_artifact = _local_restore_artifact(tmp_path, "capture-fault")
    capture_shm = tmp_path / "capture-shm"
    capture_shm.mkdir()
    capture_tools = LocalSnapshotTools()
    capture_tools.shm_dir = capture_shm

    def create_capture_remaps(*_args: object) -> None:
        for name in ("link_remap.1", "link_remap.2"):
            (capture_shm / name).write_bytes(name.encode())

    def fail_mid_capture(_artifact: Path, names: set[str]) -> None:
        (capture_shm / min(names)).unlink()
        raise RuntimeError("capture failed")

    monkeypatch.setattr(capture_tools, "_criu", create_capture_remaps)
    monkeypatch.setattr(capture_tools, "_capture_link_remaps", fail_mid_capture)
    with pytest.raises(RuntimeError, match="capture failed"):
        capture_tools.dump(capture_artifact, ProcessInventory(250, (250,), (250,), ()))
    assert not any(capture_shm.iterdir())

    rollback_artifact = _local_restore_artifact(tmp_path, "rollback-snapshot")
    rollback_saved = rollback_artifact / "link-remaps"
    rollback_saved.mkdir()
    (rollback_saved / "link_remap.270").write_bytes(b"preexisting")
    (rollback_saved / "link_remap.271").write_bytes(b"new")
    (rollback_saved / "link_remap.272").write_bytes(b"new")
    rollback_shm = tmp_path / "rollback-shm"
    rollback_shm.mkdir()
    (rollback_shm / "link_remap.270").write_bytes(b"preexisting")
    rollback_tools = LocalSnapshotTools()
    rollback_tools.shm_dir = rollback_shm

    def failed_rollback_restore(
        _action: str, _root: Path, _arguments: list[str]
    ) -> None:
        (rollback_shm / "link_remap.271").unlink()
        (rollback_shm / "link_remap.271").write_bytes(b"replacement")
        raise RuntimeError("restore failed")

    monkeypatch.setattr(rollback_tools, "_criu", failed_rollback_restore)
    with pytest.raises(RuntimeError, match="restore failed"):
        rollback_tools.restore(rollback_artifact, _manifest())
    assert (rollback_shm / "link_remap.270").read_bytes() == b"preexisting"
    assert (rollback_shm / "link_remap.271").read_bytes() == b"replacement"
    assert not (rollback_shm / "link_remap.272").exists()

    artifact = _local_restore_artifact(tmp_path)
    saved_remaps = artifact / "link-remaps"
    saved_remaps.mkdir()
    (saved_remaps / "link_remap.270").write_bytes(b"semaphore state")
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    target = shm_dir / "link_remap.270"
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"semaphore state")
    target.symlink_to(replacement)
    tools = LocalSnapshotTools()
    tools.shm_dir = shm_dir
    criu_calls: list[str] = []
    monkeypatch.setattr(
        tools, "_criu", lambda action, *_args: criu_calls.append(action)
    )
    with pytest.raises(SnapshotRestoreError, match="conflicting CRIU link remap"):
        tools.restore(artifact, _manifest())
    assert criu_calls == []


@pytest.mark.parametrize(
    ("blocked_state", "message"),
    [("tcp", "external established TCP"), ("io_uring", "kernel.io_uring_disabled=1")],
)
def test_snapshot_rejects_unsafe_process_state_before_criu(
    monkeypatch: pytest.MonkeyPatch, blocked_state: str, message: str
):
    tools = LocalSnapshotTools()
    monkeypatch.setattr(tools, "_tree_pids", lambda _root_pid: (100, 101))
    monkeypatch.setattr(tools, "_cuda_pids", lambda: (101,))
    monkeypatch.setattr(
        tools,
        "_io_uring_pids",
        lambda _tree: (101,) if blocked_state == "io_uring" else (),
    )
    monkeypatch.setattr(tools, "_socket_inodes", lambda _tree: {41})
    monkeypatch.setattr(
        tools,
        "_tcp_records",
        lambda: (
            _TcpSocketRecord(
                family="AF_INET",
                local_raw="3C00000A:D6F6",
                remote_raw=(
                    "01010101:01BB" if blocked_state == "tcp" else "00000000:0000"
                ),
                inode=41,
            ),
        ),
    )
    with pytest.raises(SnapshotCreateError, match=message):
        tools.inventory(100)
