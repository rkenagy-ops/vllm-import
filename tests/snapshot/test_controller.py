# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import builtins
import dataclasses
import importlib.metadata
import importlib.util
import io
import json
import os
import socket
import stat
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

import vllm.snapshot.controller as snapshot_controller
from vllm.snapshot.controller import (
    LocalSnapshotTools,
    ProcessInventory,
    SnapshotCreateError,
    SnapshotRestoreError,
    _TcpSocketRecord,
    create_snapshot,
    restore_snapshot,
)
from vllm.snapshot.manifest import (
    SnapshotCompatibilityError,
    SnapshotManifest,
    SnapshotSecurityError,
    inspect_snapshot,
    read_manifest,
    validate_artifact_root,
    validate_identity,
    write_manifest_atomic,
)
from vllm.snapshot.server import (
    ListenerConfig,
    SnapshotBarrierError,
    SnapshotCanaryError,
    oracle_from_request_output,
    parse_control_args,
    read_release_marker,
    run_engine_canary,
    run_snapshot_child,
    wait_for_release_marker,
    write_ready_atomic,
)
from vllm.snapshot.types import Oracle, oracles_match


def _oracle(
    *,
    token_ids: tuple[int, ...] = (12095,),
    text: str = " Paris",
    sampled_token_logprob: float = -0.125,
) -> Oracle:
    return Oracle(token_ids, text, sampled_token_logprob)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.asyncio
async def test_snapshot_child_lifecycle_contract(compact: bool):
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


@pytest.mark.parametrize("failure", ["mismatch", "final-release"])
@pytest.mark.asyncio
async def test_compact_rehearsal_rejects_bad_output_or_final_release(failure: str):
    events: list[str] = []
    canary_count = 0
    release_count = 0

    @asynccontextmanager
    async def engine_context():
        yield object()

    async def run_canary(_engine: object) -> Oracle:
        nonlocal canary_count
        canary_count += 1
        if canary_count == 2 and failure == "mismatch":
            return _oracle(token_ids=(42,), text=" Lyon")
        return _oracle()

    async def release_state(_engine: object) -> None:
        nonlocal release_count
        release_count += 1
        if failure == "final-release" and release_count == 2:
            raise RuntimeError("final release failed")

    guidance = "retry create with --include-model-state"
    message = (
        f"compact snapshot rehearsal changed canary output; {guidance}"
        if failure == "mismatch"
        else f"compact snapshot rehearsal failed; {guidance}"
    )
    with pytest.raises(SnapshotCanaryError, match=message):
        await run_snapshot_child(
            engine_context=engine_context(),
            run_canary=run_canary,
            prepare_snapshot=lambda: events.append("streams-detached"),
            write_ready=lambda _oracle: events.append("ready-written"),
            wait_for_release=_return_none,
            bind_and_serve=lambda _engine: _return_none(),
            release_reloadable_state=release_state,
            restore_reloadable_state=lambda _engine: _return_none(),
        )

    assert "streams-detached" not in events
    assert "ready-written" not in events


async def _return_none() -> None:
    return None


async def _record(events: list[str], event: str, value=None):
    events.append(event)
    return value


def test_ready_marker_is_atomic_and_private(tmp_path: Path):
    ready_path = tmp_path / "ready.json"
    oracle = _oracle()

    write_ready_atomic(ready_path, oracle)

    assert json.loads(ready_path.read_text()) == {
        "sampled_token_logprob": -0.125,
        "token_ids": [12095],
        "text": " Paris",
    }
    assert LocalSnapshotTools().wait_ready(tmp_path, 100) == oracle
    assert stat.S_IMODE(ready_path.stat().st_mode) == 0o600
    assert not (tmp_path / "ready.json.tmp").exists()


@pytest.mark.asyncio
async def test_release_wait_does_not_count_time_spent_frozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    release_path = tmp_path / "release.json"

    class FrozenLoop:
        def __init__(self) -> None:
            self.times = iter((0.0, 3600.0))

        def time(self) -> float:
            return next(self.times)

    async def release_after_poll(_delay: float) -> None:
        release_path.write_text(
            json.dumps({"release": True, "host": "127.0.0.1", "port": 9000})
        )

    monkeypatch.setattr("vllm.snapshot.server.asyncio.get_running_loop", FrozenLoop)
    monkeypatch.setattr("vllm.snapshot.server.asyncio.sleep", release_after_poll)

    listener = await wait_for_release_marker(
        release_path,
        timeout_s=1.0,
        poll_interval_s=0.05,
    )

    assert listener == ListenerConfig(host="127.0.0.1", port=9000)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"release": True, "host": "127.0.0.1", "port": 0},
    ],
)
def test_malformed_release_marker_is_rejected(
    tmp_path: Path, payload: dict[str, object]
):
    release_path = tmp_path / "release.json"
    release_path.write_text(json.dumps(payload))

    with pytest.raises(SnapshotBarrierError, match="release marker"):
        read_release_marker(release_path)


@pytest.mark.asyncio
async def test_engine_canary_records_one_sampled_logprob():
    def request_output(token_ids: list[int], logprobs: object):
        candidate = SimpleNamespace(
            token_ids=token_ids, text=" Paris", logprobs=logprobs
        )
        return SimpleNamespace(outputs=[candidate])

    output = request_output(
        [12095],
        [
            {
                42: SimpleNamespace(logprob=-9.0),
                12095: SimpleNamespace(logprob=-0.125),
            }
        ],
    )

    class FakeEngine:
        sampling_params = None

        async def generate(self, _prompt, sampling_params, **_kwargs):
            self.sampling_params = sampling_params
            yield output

    engine = FakeEngine()
    oracle = await run_engine_canary(engine, "The capital of France is")

    assert engine.sampling_params is not None
    assert (
        engine.sampling_params.temperature,
        engine.sampling_params.min_tokens,
        engine.sampling_params.max_tokens,
        engine.sampling_params.seed,
        engine.sampling_params.logprobs,
    ) == (0, 1, 1, 0, 0)
    assert oracle == _oracle()

    invalid_outputs = (
        request_output(
            [12095, 12096],
            [
                {12095: SimpleNamespace(logprob=-0.125)},
                {12096: SimpleNamespace(logprob=-0.25)},
            ],
        ),
        request_output([12095], [{12095: SimpleNamespace(logprob=float("nan"))}]),
    )
    for invalid_output in invalid_outputs:
        with pytest.raises(SnapshotCanaryError):
            oracle_from_request_output(invalid_output)


def test_child_control_flags_are_removed_from_vllm_args():
    control, remaining = parse_control_args(
        [
            "--ready-file=ready.json",
            "--release-file=release.json",
            "--include-model-state",
            "--",
            "Qwen/Qwen3-0.6B",
        ]
    )

    assert control.include_model_state
    assert remaining == ["Qwen/Qwen3-0.6B"]


@pytest.mark.parametrize(
    ("include_model_state", "expected_argv", "boundary"),
    [
        (
            False,
            ("Qwen/Qwen3-0.6B", "--dtype", "float16", "--enable-sleep-mode"),
            "post-engine-init-reloadable-state-released",
        ),
        (
            True,
            ("Qwen/Qwen3-0.6B", "--dtype", "float16"),
            "post-engine-init-pre-http-bind",
        ),
    ],
)
def test_snapshot_create_contract(
    tmp_path: Path,
    include_model_state: bool,
    expected_argv: tuple[str, ...],
    boundary: str,
):
    target = tmp_path / "snapshot"
    tools = FakeSnapshotTools()

    create_snapshot(
        argparse.Namespace(
            snapshot_dir=str(target),
            model_tag="Qwen/Qwen3-0.6B",
            include_model_state=include_model_state,
        ),
        engine_argv=(
            "Qwen/Qwen3-0.6B",
            f"--snapshot-dir={target}",
            "--dtype",
            "float16",
            *(("--include-model-state",) if include_model_state else ()),
        ),
        tools=tools,
    )

    manifest = read_manifest(target)
    assert tools.include_model_state is include_model_state
    assert manifest.boundary == boundary
    assert manifest.engine_argv == expected_argv
    assert tools.events == [
        "preflight",
        "launch-child",
        "wait-ready",
        "inventory",
        "criu-dump",
        "verify-dead",
        "publish",
    ]


def test_snapshot_create_aborts_a_launched_child_on_failure(tmp_path: Path):
    class FailingTools(FakeSnapshotTools):
        def dump(self, _workdir: Path, _inventory: ProcessInventory) -> None:
            raise RuntimeError("dump failed")

    target = tmp_path / "snapshot"
    tools = FailingTools()

    with pytest.raises(RuntimeError, match="dump failed"):
        create_snapshot(
            argparse.Namespace(snapshot_dir=str(target), model_tag="Qwen/Qwen3-0.6B"),
            engine_argv=("Qwen/Qwen3-0.6B",),
            tools=tools,
        )

    assert tools.events[-1] == "abort-create"
    assert not target.exists()


class FakeSnapshotTools:
    def __init__(self):
        self.events: list[str] = []
        self.identity_change: dict[str, object] = {}
        self.include_model_state = False
        self.restore_oracle = _oracle()

    def preflight(self, _action: str, _artifact: Path) -> None:
        self.events.append("preflight")

    def launch_child(
        self,
        workdir: Path,
        engine_argv: tuple[str, ...],
        *,
        include_model_state: bool,
    ):
        self.events.append("launch-child")
        self.include_model_state = include_model_state
        return 100

    def wait_ready(self, _workdir: Path, _root_pid: int) -> Oracle:
        self.events.append("wait-ready")
        return _oracle()

    def inventory(self, root_pid: int) -> ProcessInventory:
        self.events.append("inventory")
        return ProcessInventory(
            root_pid=root_pid,
            process_tree=(root_pid, 101),
            cuda_holders=(101,),
            sockets=(),
        )

    def dump(self, workdir: Path, _inventory: ProcessInventory) -> None:
        self.events.append("criu-dump")

    def verify_dead(self, _inventory: ProcessInventory) -> None:
        self.events.append("verify-dead")

    def make_manifest(
        self,
        args: argparse.Namespace,
        engine_argv: tuple[str, ...],
        inventory: ProcessInventory,
        oracle: Oracle,
        _workdir: Path,
    ) -> SnapshotManifest:
        return _controller_manifest(
            boundary=(
                "post-engine-init-pre-http-bind"
                if getattr(args, "include_model_state", False)
                else "post-engine-init-reloadable-state-released"
            ),
            process_tree=inventory.process_tree,
            cuda_holders=inventory.cuda_holders,
            oracle_token_ids=oracle.token_ids,
            oracle_text=oracle.text,
            oracle_sampled_token_logprob=oracle.sampled_token_logprob,
            engine_argv=engine_argv,
        )

    def publish(self, workdir: Path, manifest: SnapshotManifest) -> None:
        self.events.append("publish")
        write_manifest_atomic(workdir, manifest)

    def abort_create(self, _root_pid: int, _inventory: ProcessInventory | None) -> None:
        self.events.append("abort-create")

    def current_identity(self, manifest: SnapshotManifest) -> SnapshotManifest:
        return dataclasses.replace(manifest, **self.identity_change)

    def restore(self, _artifact: Path, _manifest: SnapshotManifest) -> int:
        self.events.append("criu-restore")
        return 100

    def release(self, _artifact: Path, _host: str | None, _port: int) -> None:
        self.events.append("release-barrier")

    def wait_listener(self, _root_pid: int, _host: str | None, _port: int) -> None:
        self.events.append("wait-listener")

    def request_oracle(
        self, _host: str | None, _port: int, _manifest: SnapshotManifest
    ) -> Oracle:
        self.events.append("request-oracle")
        return self.restore_oracle

    def cleanup(self, _root_pid: int, _manifest: SnapshotManifest) -> None:
        self.events.extend(["kill-process-group", "kill-cuda", "verify-clear"])


def _controller_manifest(**changes: object) -> SnapshotManifest:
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
        engine_argv=("Qwen/Qwen3-0.6B", "--tensor-parallel-size", "1"),
        environment=(("VLLM_USE_V1", "1"),),
        process_tree=(100, 101),
        cuda_holders=(101,),
        socket_inventory=(),
        oracle_token_ids=(12095,),
        oracle_text=" Paris",
        oracle_sampled_token_logprob=-0.125,
    )
    return dataclasses.replace(manifest, **changes)


def test_manifest_round_trip_is_private(tmp_path: Path):
    artifact = tmp_path / "snapshot"
    artifact.mkdir(mode=0o700)
    manifest = _controller_manifest()

    write_manifest_atomic(artifact, manifest)

    assert read_manifest(artifact) == manifest
    assert stat.S_IMODE((artifact / "manifest.json").stat().st_mode) == 0o600


def test_recording_metadata_does_not_change_identity():
    expected = _controller_manifest()
    actual = dataclasses.replace(
        expected,
        created_at="2026-08-07T00:00:00Z",
        artifact_bytes=9999,
        served_model_name="canary-alias",
        oracle_sampled_token_logprob=-0.5,
    )

    validate_identity(expected, actual)


def test_artifact_paths_reject_symlinks_and_unsafe_parents(tmp_path: Path):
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

    private_parent = tmp_path / "private-parent"
    old_umask = os.umask(0)
    try:
        create_snapshot(
            argparse.Namespace(
                snapshot_dir=str(private_parent / "snapshot"),
                model_tag="Qwen/Qwen3-0.6B",
                include_model_state=True,
            ),
            engine_argv=("Qwen/Qwen3-0.6B",),
            tools=FakeSnapshotTools(),
        )
    finally:
        os.umask(old_umask)
    assert stat.S_IMODE(private_parent.stat().st_mode) == 0o700

    artifact = tmp_path / "snapshot"
    artifact.mkdir(mode=0o700)
    target = tmp_path / "target.json"
    target.write_text("not a manifest")
    (artifact / "manifest.json").symlink_to(target)

    with pytest.raises(SnapshotSecurityError, match="already exists"):
        write_manifest_atomic(artifact, _controller_manifest())


def test_inspect_is_json_safe(tmp_path: Path):
    artifact = tmp_path / "snapshot"
    artifact.mkdir(mode=0o700)
    write_manifest_atomic(artifact, _controller_manifest())

    inspected = inspect_snapshot(artifact)

    assert inspected.pop("support_boundary") == "same-host Linux x86_64 TP1"
    assert inspected.pop("private_artifact_path_validated") is True
    assert inspected == dataclasses.asdict(_controller_manifest())
    json.dumps(inspected)


def test_restore_mismatch_stops_before_criu(tmp_path: Path):
    target = tmp_path / "snapshot"
    target.mkdir(mode=0o700)
    write_manifest_atomic(target, _controller_manifest())
    tools = FakeSnapshotTools()
    tools.identity_change = {"model_revision": "different"}

    with pytest.raises(SnapshotCompatibilityError, match="model_revision"):
        restore_snapshot(
            argparse.Namespace(snapshot_dir=str(target), host="127.0.0.1", port=9000),
            tools=tools,
        )

    assert "criu-restore" not in tools.events


def test_restore_logprob_tolerance_and_mismatch_cleanup(tmp_path: Path):
    assert oracles_match(
        _oracle(sampled_token_logprob=-100.0),
        _oracle(sampled_token_logprob=-100.0005),
    )
    assert not oracles_match(
        _oracle(sampled_token_logprob=-100.0),
        _oracle(sampled_token_logprob=-100.01),
    )

    target = tmp_path / "snapshot"
    target.mkdir(mode=0o700)
    write_manifest_atomic(target, _controller_manifest())
    args = argparse.Namespace(snapshot_dir=str(target), host="127.0.0.1", port=9000)

    near_tools = FakeSnapshotTools()
    near_tools.restore_oracle = _oracle(sampled_token_logprob=-0.1250001)
    restore_snapshot(args, tools=near_tools)
    assert "kill-process-group" not in near_tools.events

    tools = FakeSnapshotTools()
    tools.restore_oracle = _oracle(sampled_token_logprob=-0.5)

    with pytest.raises(SnapshotRestoreError, match="oracle mismatch"):
        restore_snapshot(args, tools=tools)

    assert tools.events[-3:] == [
        "kill-process-group",
        "kill-cuda",
        "verify-clear",
    ]


def test_failed_child_is_reaped_and_reported(tmp_path: Path):
    (tmp_path / "child.log").write_text("engine init failed")
    tools = LocalSnapshotTools()
    tools._children[100] = SimpleNamespace(poll=lambda: 17)  # type: ignore[assignment]

    with pytest.raises(SnapshotCreateError, match="engine init failed"):
        tools.wait_ready(tmp_path, 100)

    assert 100 not in tools._children


@pytest.mark.parametrize(
    ("parent_method", "child_method"),
    [(None, "spawn"), ("fork", "fork")],
)
def test_launch_child_preserves_the_complete_parent_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    parent_method: str | None,
    child_method: str,
):
    captured: dict[str, object] = {}

    class Child:
        pid = 123

    def fake_popen(command: list[str], **kwargs: object) -> Child:
        captured["command"] = command
        captured.update(kwargs)
        return Child()

    monkeypatch.setenv("VLLM_USER_SETTING", "configured")
    monkeypatch.setenv("SNAPSHOT_UNRELATED_SETTING", "preserved")
    if parent_method is None:
        monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    else:
        monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", parent_method)
    monkeypatch.setattr(snapshot_controller.subprocess, "Popen", fake_popen)

    tools = LocalSnapshotTools()
    root_pid = tools.launch_child(
        tmp_path,
        ("Qwen/Qwen3-0.6B",),
        include_model_state=False,
    )

    child_environment = captured["env"]
    command = captured["command"]
    assert isinstance(child_environment, dict)
    assert isinstance(command, list)
    assert root_pid == 123
    assert str(tmp_path / "ready.json") in command
    assert str(tmp_path / "release.json") in command
    assert "cwd" not in captured
    assert child_environment["VLLM_USER_SETTING"] == "configured"
    assert child_environment["SNAPSHOT_UNRELATED_SETTING"] == "preserved"
    assert child_environment["VLLM_WORKER_MULTIPROC_METHOD"] == child_method
    assert os.environ.get("VLLM_WORKER_MULTIPROC_METHOD") == parent_method

    monkeypatch.setattr(tools, "_plugin_identity", lambda: ())
    monkeypatch.setenv("VLLM_USER_SETTING", "updated")
    assert dict(tools._environment_identity())["VLLM_USER_SETTING"] == "updated"


def test_inventory_rejects_external_tcp(
    monkeypatch: pytest.MonkeyPatch,
):
    tools = LocalSnapshotTools()
    monkeypatch.setattr(tools, "_tree_pids", lambda _root_pid: (100, 101))
    monkeypatch.setattr(tools, "_cuda_pids", lambda: (101,))
    monkeypatch.setattr(tools, "_io_uring_pids", lambda _process_tree: ())
    monkeypatch.setattr(tools, "_socket_inodes", lambda _process_tree: {41})
    monkeypatch.setattr(
        tools,
        "_tcp_records",
        lambda: (
            _TcpSocketRecord(
                family="AF_INET",
                local_raw="3C00000A:D6F6",
                remote_raw="01010101:01BB",
                inode=41,
            ),
        ),
    )
    with pytest.raises(SnapshotCreateError, match="external established TCP"):
        tools.inventory(100)


def test_inventory_rejects_io_uring_state_before_criu(
    monkeypatch: pytest.MonkeyPatch,
):
    tools = LocalSnapshotTools()
    monkeypatch.setattr(tools, "_tree_pids", lambda _root_pid: (100, 101))
    monkeypatch.setattr(tools, "_cuda_pids", lambda: (101,))
    monkeypatch.setattr(tools, "_io_uring_pids", lambda _process_tree: (101,))

    with pytest.raises(SnapshotCreateError, match="kernel.io_uring_disabled=1"):
        tools.inventory(100)


def test_manifest_records_engine_argv_and_distinct_revisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tools = LocalSnapshotTools()
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "binary-build")
    monkeypatch.setattr(Path, "read_text", lambda _path: "host-a")
    monkeypatch.setattr(tools, "_source_revision", lambda: "source-sha")
    monkeypatch.setattr(tools, "_torch_identity", lambda: ("torch-build", "13.0"))
    monkeypatch.setattr(
        tools,
        "_gpu_identity",
        lambda: ("NVIDIA A10", "GPU-abc", "575.57.08"),
    )
    monkeypatch.setattr(tools, "_version", lambda _command: "4.1")
    monkeypatch.setattr(tools, "_sha256", lambda _path: "checkpoint-sha")
    monkeypatch.setattr(tools, "_environment_identity", lambda: ())

    inventory = ProcessInventory(
        root_pid=100,
        process_tree=(100, 101),
        cuda_holders=(101,),
        sockets=(),
    )
    manifest = tools.make_manifest(
        argparse.Namespace(
            model_tag="Qwen/Qwen3-0.6B",
            revision="model-sha",
            tokenizer_revision="tokenizer-sha",
        ),
        ("Qwen/Qwen3-0.6B", "--dtype", "float16"),
        inventory,
        _oracle(),
        tmp_path,
    )

    assert manifest.source_revision == "source-sha"
    assert manifest.binary_revision == "binary-build"
    assert manifest.cuda_checkpoint_sha256 == "checkpoint-sha"
    assert manifest.engine_argv == (
        "Qwen/Qwen3-0.6B",
        "--dtype",
        "float16",
    )


def test_current_identity_does_not_import_torch_or_vllm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    torch_package = tmp_path / "torch"
    vllm_init = tmp_path / "vllm" / "__init__.py"
    tools = LocalSnapshotTools()
    versions = {"torch": "2.9.0", "vllm": "binary-build"}
    monkeypatch.setattr(importlib.metadata, "version", versions.__getitem__)
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name: (
            SimpleNamespace(submodule_search_locations=[str(torch_package)])
            if name == "torch"
            else SimpleNamespace(origin=str(vllm_init))
        ),
    )
    monkeypatch.setattr(
        tools,
        "_run",
        lambda command, **_kwargs: SimpleNamespace(
            stdout="source-sha\n" if "rev-parse" in command else ""
        ),
    )
    monkeypatch.setattr(tools, "_gpu_identity", lambda: ("gpu", "uuid", "driver"))
    monkeypatch.setattr(tools, "_version", lambda _command: "criu")
    monkeypatch.setattr(tools, "_sha256", lambda _path: "checkpoint")
    monkeypatch.setattr(tools, "_environment_identity", lambda: ())
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path: "host-a" if path == Path("/etc/machine-id") else 'cuda = "13.0"\n',
    )
    real_import = builtins.__import__

    def reject_runtime_import(name, *args, **kwargs):
        if name in {"torch", "vllm"} or name.startswith(("vllm.", "torch.")):
            raise AssertionError(f"snapshot identity imported {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_runtime_import)

    identity = tools.current_identity(_controller_manifest())
    assert (
        identity.source_revision,
        identity.binary_revision,
        identity.torch_version,
        identity.cuda_runtime,
    ) == ("source-sha", "binary-build", "2.9.0", "13.0")


def test_source_revision_rejects_a_dirty_editable_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package_init = tmp_path / "vllm" / "__init__.py"
    tools = LocalSnapshotTools()
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda _name: SimpleNamespace(origin=str(package_init)),
    )

    def fake_run(command: list[str], **_kwargs):
        if "rev-parse" in command:
            return SimpleNamespace(stdout="source-sha\n")
        return SimpleNamespace(stdout=" M vllm/config.py\n")

    monkeypatch.setattr(tools, "_run", fake_run)

    with pytest.raises(SnapshotCompatibilityError, match="dirty checkout"):
        tools._source_revision()


def test_restore_resets_child_log_to_captured_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    artifact = tmp_path / "snapshot"
    artifact.mkdir()
    child_log = artifact / "child.log"
    child_log.write_bytes(b"startup log")
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    tools = LocalSnapshotTools()
    tools.shm_dir = shm_dir

    def fake_dump(action: str, _artifact: Path, arguments: list[str]) -> None:
        assert action == "dump"
        assert "--tcp-established" in arguments
        (shm_dir / "link_remap.270").write_bytes(b"semaphore state")

    monkeypatch.setattr(tools, "_criu", fake_dump)
    tools.dump(
        artifact,
        ProcessInventory(
            root_pid=100,
            process_tree=(100, 101),
            cuda_holders=(101,),
            sockets=(),
        ),
    )
    assert (artifact / "link-remaps/link_remap.270").read_bytes() == (
        b"semaphore state"
    )
    assert not (shm_dir / "link_remap.270").exists()
    child_log.write_bytes(b"startup log\nrestored output")

    def fake_restore(action: str, artifact: Path, arguments: list[str]) -> None:
        assert action == "restore"
        assert "--tcp-established" in arguments
        assert child_log.read_bytes() == b"startup log"
        assert (shm_dir / "link_remap.270").read_bytes() == b"semaphore state"
        (artifact / "restored.pid").write_text("100")

    monkeypatch.setattr(tools, "_criu", fake_restore)
    monkeypatch.setattr(
        tools,
        "_run",
        lambda *_args, **_kwargs: SimpleNamespace(stdout="100"),
    )

    manifest = _controller_manifest(process_tree=(100, 101), cuda_holders=(101,))
    assert tools.restore(artifact, manifest) == 100

    cleanup_calls: list[tuple[int, SnapshotManifest]] = []
    monkeypatch.setattr(
        tools,
        "_run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("pidfile unreadable")
        ),
    )
    monkeypatch.setattr(
        tools,
        "cleanup",
        lambda root_pid, restored_manifest: cleanup_calls.append(
            (root_pid, restored_manifest)
        ),
    )
    with pytest.raises(RuntimeError, match="pidfile unreadable"):
        tools.restore(artifact, manifest)
    assert cleanup_calls == [(100, manifest)]


def test_restore_checks_existing_link_remap_through_open_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    artifact = tmp_path / "snapshot"
    artifact.mkdir()
    (artifact / "child.log").write_bytes(b"startup log")
    (artifact / "child.log.snapshot-size").write_text("11\n")
    saved_remaps = artifact / "link-remaps"
    saved_remaps.mkdir()
    (saved_remaps / "link_remap.270").write_bytes(b"semaphore state")

    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    target = shm_dir / "link_remap.270"
    target.write_bytes(b"semaphore state")
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"semaphore state")

    tools = LocalSnapshotTools()
    tools.shm_dir = shm_dir
    original_open = os.open
    target_open_count = 0

    def replace_before_existing_open(path, flags, *args, **kwargs):
        nonlocal target_open_count
        if Path(path) == target:
            target_open_count += 1
        if Path(path) == target and target_open_count == 2:
            target.unlink()
            target.symlink_to(replacement)
        return original_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(snapshot_controller.os, "open", replace_before_existing_open)

    with pytest.raises(SnapshotRestoreError, match="conflicting CRIU link remap"):
        tools.restore(artifact, _controller_manifest())

    assert target_open_count == 2


def test_release_refuses_an_occupied_listener(tmp_path: Path):
    artifact = tmp_path / "snapshot"
    artifact.mkdir(mode=0o700)
    tools = LocalSnapshotTools()

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]

        with pytest.raises(SnapshotRestoreError, match="already in use"):
            tools.release(artifact, "127.0.0.1", port)

    assert not (artifact / "release.json").exists()

    (artifact / "release.json.tmp").write_text("stale")
    with socket.socket() as available:
        available.bind(("127.0.0.1", 0))
        available_port = available.getsockname()[1]
    tools.release(artifact, "127.0.0.1", available_port)
    assert (artifact / "release.json").is_file()
    assert not (artifact / "release.json.tmp").exists()


def test_http_canary_uses_ipv6_loopback_and_served_alias(
    monkeypatch: pytest.MonkeyPatch,
):
    tools = LocalSnapshotTools()
    captured_request: urllib.request.Request | None = None

    def fake_urlopen(request: urllib.request.Request, timeout: int):
        nonlocal captured_request
        assert timeout == 120
        captured_request = request
        return io.BytesIO(
            b'{"choices":[{"token_ids":[12095],"text":" Paris",'
            b'"logprobs":{"token_logprobs":[-0.125]}}]}'
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    manifest = _controller_manifest(
        model="source-model",
        served_model_name="snapshot-alias",
    )
    assert tools.request_oracle("::", 8000, manifest) == _oracle()

    assert captured_request is not None
    assert captured_request.full_url == "http://[::1]:8000/v1/completions"
    assert isinstance(captured_request.data, bytes)
    assert json.loads(captured_request.data)["model"] == "snapshot-alias"
