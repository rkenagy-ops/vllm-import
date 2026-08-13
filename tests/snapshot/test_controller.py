# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import builtins
import dataclasses
import importlib.metadata
import importlib.util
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
    _validate_tcp_connections,
    create_snapshot,
    restore_snapshot,
)
from vllm.snapshot.manifest import (
    SnapshotCompatibilityError,
    SnapshotManifest,
    SnapshotSecurityError,
    SocketIdentity,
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
from vllm.snapshot.types import Oracle


def _oracle(
    *,
    token_ids: tuple[int, ...] = (12095,),
    text: str = " Paris",
    sampled_token_logprob: float = -0.125,
) -> Oracle:
    return Oracle(token_ids, text, sampled_token_logprob)


@pytest.mark.asyncio
async def test_snapshot_child_waits_before_http_bind():
    events: list[str] = []
    engine = object()

    @asynccontextmanager
    async def engine_context():
        events.append("engine-ready")
        yield engine

    async def run_canary(actual_engine: object) -> Oracle:
        assert actual_engine is engine
        return _oracle()

    def write_ready(oracle: Oracle) -> None:
        assert oracle.token_ids == (12095,)
        events.append("ready-written")

    async def wait_for_release() -> None:
        events.append("barrier-wait")
        events.append("barrier-release")

    async def bind_and_serve(actual_engine: object) -> None:
        assert actual_engine is engine
        events.append("http-bound")

    await run_snapshot_child(
        engine_context=engine_context(),
        run_canary=run_canary,
        prepare_snapshot=lambda: events.append("streams-detached"),
        write_ready=write_ready,
        wait_for_release=wait_for_release,
        bind_and_serve=bind_and_serve,
    )

    assert events == [
        "engine-ready",
        "streams-detached",
        "ready-written",
        "barrier-wait",
        "barrier-release",
        "http-bound",
    ]


@pytest.mark.asyncio
async def test_compact_snapshot_rehearses_and_rebuilds_state_before_http_bind():
    events: list[str] = []
    engine = object()
    canary_count = 0

    @asynccontextmanager
    async def engine_context():
        events.append("engine-ready")
        yield engine

    async def run_canary(actual_engine: object) -> Oracle:
        nonlocal canary_count
        assert actual_engine is engine
        canary_count += 1
        events.append(f"canary-{canary_count}")
        return _oracle(
            sampled_token_logprob=-0.1250001 if canary_count == 2 else -0.125
        )

    async def release_state(actual_engine: object) -> None:
        assert actual_engine is engine
        events.append("sleep-level-2")

    async def restore_state(actual_engine: object) -> None:
        assert actual_engine is engine
        events.extend(["wake-weights", "reload-weights", "wake-kv"])

    async def wait_for_release() -> None:
        events.extend(["barrier-wait", "barrier-release"])

    async def bind_and_serve(actual_engine: object) -> None:
        assert actual_engine is engine
        events.append("http-bound")

    await run_snapshot_child(
        engine_context=engine_context(),
        run_canary=run_canary,
        prepare_snapshot=lambda: events.append("streams-detached"),
        write_ready=lambda _oracle: events.append("ready-written"),
        wait_for_release=wait_for_release,
        bind_and_serve=bind_and_serve,
        release_reloadable_state=release_state,
        restore_reloadable_state=restore_state,
    )

    assert events == [
        "engine-ready",
        "canary-1",
        "sleep-level-2",
        "wake-weights",
        "reload-weights",
        "wake-kv",
        "canary-2",
        "sleep-level-2",
        "streams-detached",
        "ready-written",
        "barrier-wait",
        "barrier-release",
        "wake-weights",
        "reload-weights",
        "wake-kv",
        "http-bound",
    ]


@pytest.mark.parametrize("failure", ["mismatch", "reload", "release-1", "release-2"])
@pytest.mark.asyncio
async def test_compact_rehearsal_failure_prevents_ready(failure: str):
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

    async def restore_state(_engine: object) -> None:
        if failure == "reload":
            raise RuntimeError("reload failed")

    async def release_state(_engine: object) -> None:
        nonlocal release_count
        release_count += 1
        if failure == f"release-{release_count}":
            raise RuntimeError(f"{failure} failed")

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
            restore_reloadable_state=restore_state,
        )

    assert "streams-detached" not in events
    assert "ready-written" not in events


@pytest.mark.asyncio
async def test_barrier_failure_prevents_http_bind():
    bound = False

    @asynccontextmanager
    async def engine_context():
        yield object()

    async def wait_for_release() -> None:
        raise RuntimeError("malformed release marker")

    async def bind_and_serve(_engine: object) -> None:
        nonlocal bound
        bound = True

    with pytest.raises(RuntimeError, match="malformed release marker"):
        await run_snapshot_child(
            engine_context=engine_context(),
            run_canary=lambda _engine: _return_oracle(),
            prepare_snapshot=lambda: None,
            write_ready=lambda _oracle: None,
            wait_for_release=wait_for_release,
            bind_and_serve=bind_and_serve,
        )

    assert not bound


async def _return_none() -> None:
    return None


async def _return_oracle() -> Oracle:
    return _oracle()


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


def test_release_marker_supplies_listener(tmp_path: Path):
    release_path = tmp_path / "release.json"
    release_path.write_text(
        json.dumps({"release": True, "host": "127.0.0.1", "port": 9000})
    )

    assert read_release_marker(release_path) == ListenerConfig(
        host="127.0.0.1", port=9000
    )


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
        {"release": False, "host": "127.0.0.1", "port": 9000},
        {"release": True, "host": "127.0.0.1", "port": 0},
        {"release": True, "host": 4, "port": 9000},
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

    for token_ids, logprobs in (
        ([], []),
        (
            [12095, 12096],
            [
                {12095: SimpleNamespace(logprob=-0.125)},
                {12096: SimpleNamespace(logprob=-0.25)},
            ],
        ),
        (
            [12095],
            [{12095: SimpleNamespace(logprob=float("nan"))}],
        ),
    ):
        with pytest.raises(SnapshotCanaryError):
            oracle_from_request_output(request_output(token_ids, logprobs))


def test_child_control_flags_are_removed_from_vllm_args():
    control, remaining = parse_control_args(
        [
            "--ready-file",
            "ready.json",
            "--release-file",
            "release.json",
            "--release-timeout-s",
            "123",
            "--include-model-state",
            "--",
            "Qwen/Qwen3-0.6B",
            "--dtype",
            "float16",
        ]
    )

    assert control.ready_file == Path("ready.json")
    assert control.release_file == Path("release.json")
    assert control.release_timeout_s == 123
    assert control.include_model_state
    assert remaining == ["Qwen/Qwen3-0.6B", "--dtype", "float16"]


@pytest.mark.parametrize(
    ("include_model_state", "engine_options", "expected_options"),
    [
        (False, (), ("--enable-sleep-mode",)),
        (
            False,
            ("--enable-sleep-mode",),
            ("--enable-sleep-mode",),
        ),
        (True, ("--include-model-state",), ()),
    ],
)
def test_snapshot_create_strips_control_and_injects_sleep_only_for_compact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    include_model_state: bool,
    engine_options: tuple[str, ...],
    expected_options: tuple[str, ...],
):
    target = tmp_path / "snapshot"
    tools = FakeSnapshotTools()
    monkeypatch.setattr(
        "sys.argv",
        [
            "vllm",
            "snapshot",
            "create",
            "Qwen/Qwen3-0.6B",
            "--snapshot-dir",
            str(target),
            "--dtype",
            "float16",
            *engine_options,
        ],
    )

    create_snapshot(
        argparse.Namespace(
            snapshot_dir=str(target),
            model_tag="Qwen/Qwen3-0.6B",
            include_model_state=include_model_state,
        ),
        tools=tools,
    )

    manifest = read_manifest(target)
    assert tools.include_model_state is include_model_state
    assert manifest.boundary == (
        "post-engine-init-pre-http-bind"
        if include_model_state
        else "post-engine-init-reloadable-state-released"
    )
    assert tools.engine_argv == (
        "Qwen/Qwen3-0.6B",
        "--dtype",
        "float16",
        *expected_options,
    )


class FakeSnapshotTools:
    def __init__(self):
        self.events: list[str] = []
        self.fail_at: str | None = None
        self.identity_change: dict[str, object] = {}
        self.launch_workdir: Path | None = None
        self.include_model_state = False
        self.engine_argv: tuple[str, ...] = ()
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
        self.launch_workdir = workdir
        self.include_model_state = include_model_state
        self.engine_argv = engine_argv
        assert not (workdir / "manifest.json").exists()
        (workdir / "child.log").touch()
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
        images = workdir / "images"
        images.mkdir()
        (images / "pages.img").write_bytes(b"snapshot")

    def verify_dead(self, _inventory: ProcessInventory) -> None:
        self.events.append("verify-dead")

    def make_manifest(
        self,
        args: argparse.Namespace,
        _engine_argv: tuple[str, ...],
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
        )

    def publish(self, workdir: Path, target: Path, manifest: SnapshotManifest) -> None:
        self.events.append("publish")
        assert workdir == target
        write_manifest_atomic(workdir, manifest)

    def current_identity(self, manifest: SnapshotManifest) -> SnapshotManifest:
        return dataclasses.replace(manifest, **self.identity_change)

    def restore(self, _artifact: Path) -> int:
        self.events.append("criu-restore")
        return 100

    def release(self, _artifact: Path, _host: str | None, _port: int) -> None:
        self.events.append("release-barrier")
        if self.fail_at == "release-barrier":
            raise RuntimeError("release failed")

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
        cuda_checkpoint_version="575.57.08",
        kernel_release="6.8.0",
        host_id="host-a",
        gpu_name="NVIDIA A10",
        gpu_uuid="GPU-abc",
        model="Qwen/Qwen3-0.6B",
        served_model_name="Qwen/Qwen3-0.6B",
        model_revision="model-sha",
        tokenizer_revision="tokenizer-sha",
        engine_args=(("tensor_parallel_size", 1),),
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


def test_symlink_artifact_is_rejected(tmp_path: Path):
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)

    with pytest.raises(SnapshotSecurityError, match="symlink"):
        validate_artifact_root(linked, creating=False)


def test_world_writable_parent_is_rejected(tmp_path: Path):
    unsafe = tmp_path / "unsafe"
    unsafe.mkdir()
    unsafe.chmod(0o777)

    with pytest.raises(SnapshotSecurityError, match="world-writable"):
        validate_artifact_root(unsafe / "snapshot", creating=True)


def test_manifest_writer_refuses_existing_symlink(tmp_path: Path):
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
    write_manifest_atomic(
        artifact,
        _controller_manifest(
            socket_inventory=(
                SocketIdentity(
                    family="AF_UNIX",
                    socket_type="SOCK_STREAM",
                    local_address="/tmp/vllm.sock",
                    remote_address=None,
                    state="LISTEN",
                ),
            )
        ),
    )

    inspected = inspect_snapshot(artifact)

    assert inspected["complete"] is True
    assert inspected["support_boundary"] == "same-host Linux x86_64 TP1"
    assert inspected["oracle_token_ids"] == [12095]
    socket_inventory = inspected["socket_inventory"]
    assert isinstance(socket_inventory, list)
    assert socket_inventory[0]["state"] == "LISTEN"


def test_create_publishes_only_after_complete_dump(tmp_path: Path):
    target = tmp_path / "snapshot"
    tools = FakeSnapshotTools()

    create_snapshot(
        argparse.Namespace(snapshot_dir=str(target), model_tag="Qwen/Qwen3-0.6B"),
        engine_argv=("Qwen/Qwen3-0.6B",),
        tools=tools,
    )

    assert read_manifest(target).complete
    assert tools.launch_workdir == target
    assert tools.events == [
        "preflight",
        "launch-child",
        "wait-ready",
        "inventory",
        "criu-dump",
        "verify-dead",
        "publish",
    ]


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


def test_partial_restore_is_killed_and_cuda_is_clear(tmp_path: Path):
    target = tmp_path / "snapshot"
    target.mkdir(mode=0o700)
    write_manifest_atomic(target, _controller_manifest())
    tools = FakeSnapshotTools()
    tools.fail_at = "release-barrier"

    with pytest.raises(SnapshotRestoreError, match="release failed"):
        restore_snapshot(
            argparse.Namespace(snapshot_dir=str(target), host="127.0.0.1", port=9000),
            tools=tools,
        )

    assert tools.events[-3:] == [
        "kill-process-group",
        "kill-cuda",
        "verify-clear",
    ]


def test_failed_child_is_reaped_and_reported(tmp_path: Path):
    class FailedProcess:
        returncode = 17

        def poll(self) -> int:
            return self.returncode

    (tmp_path / "child.log").write_text("engine init failed")
    tools = LocalSnapshotTools()
    tools._children[100] = FailedProcess()  # type: ignore[assignment]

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
    if parent_method is None:
        monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD", raising=False)
    else:
        monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", parent_method)
    before = {
        name: value for name, value in os.environ.items() if name.startswith("VLLM_")
    }
    monkeypatch.setattr(snapshot_controller.subprocess, "Popen", fake_popen)

    tools = LocalSnapshotTools()
    root_pid = tools.launch_child(
        tmp_path,
        ("Qwen/Qwen3-0.6B",),
        include_model_state=False,
    )

    after = {
        name: value for name, value in os.environ.items() if name.startswith("VLLM_")
    }
    child_environment = captured["env"]
    assert isinstance(child_environment, dict)
    assert root_pid == 123
    assert after == before
    child_vllm_environment = {
        name: value
        for name, value in child_environment.items()
        if name.startswith("VLLM_")
    }
    assert child_vllm_environment == {
        **before,
        "VLLM_WORKER_MULTIPROC_METHOD": child_method,
    }


def test_environment_identity_reads_the_current_parent_environment(
    monkeypatch: pytest.MonkeyPatch,
):
    tools = LocalSnapshotTools()
    monkeypatch.setattr(tools, "_plugin_identity", lambda: ())
    monkeypatch.setenv("VLLM_CURRENT_SETTING", "first")

    assert dict(tools._environment_identity())["VLLM_CURRENT_SETTING"] == "first"

    monkeypatch.setenv("VLLM_CURRENT_SETTING", "second")
    assert dict(tools._environment_identity())["VLLM_CURRENT_SETTING"] == "second"


def test_tcp_inventory_accepts_connections_owned_by_the_snapshot_tree():
    records = (
        _TcpSocketRecord(
            family="AF_INET6",
            local_raw="0000000000000000FFFF00003C00000A:C262",
            remote_raw="0000000000000000FFFF00003C00000A:D6F6",
            inode=41,
        ),
        _TcpSocketRecord(
            family="AF_INET6",
            local_raw="0000000000000000FFFF00003C00000A:D6F6",
            remote_raw="0000000000000000FFFF00003C00000A:C262",
            inode=42,
        ),
    )

    assert _validate_tcp_connections(records, {41, 42}) == (
        SocketIdentity(
            family="AF_INET6",
            socket_type="SOCK_STREAM",
            local_address="[::ffff:10.0.0.60]:49762",
            remote_address="[::ffff:10.0.0.60]:55030",
            state="ESTABLISHED",
        ),
        SocketIdentity(
            family="AF_INET6",
            socket_type="SOCK_STREAM",
            local_address="[::ffff:10.0.0.60]:55030",
            remote_address="[::ffff:10.0.0.60]:49762",
            state="ESTABLISHED",
        ),
    )


def test_tcp_inventory_rejects_an_external_established_connection():
    records = (
        _TcpSocketRecord(
            family="AF_INET",
            local_raw="3C00000A:D6F6",
            remote_raw="01010101:01BB",
            inode=41,
        ),
    )

    with pytest.raises(SnapshotCreateError, match="external established TCP"):
        _validate_tcp_connections(records, {41})


def test_inventory_rejects_io_uring_state_before_criu(
    monkeypatch: pytest.MonkeyPatch,
):
    tools = LocalSnapshotTools()
    monkeypatch.setattr(tools, "_tree_pids", lambda _root_pid: (100, 101))
    monkeypatch.setattr(tools, "_cuda_pids", lambda: (101,))
    monkeypatch.setattr(tools, "_io_uring_pids", lambda _process_tree: (101,))

    with pytest.raises(SnapshotCreateError, match="kernel.io_uring_disabled=1"):
        tools.inventory(100)


def test_manifest_records_installed_binary_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tools = LocalSnapshotTools()
    original_read_text = Path.read_text
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "binary-build")
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *args, **kwargs: (
            "host-a"
            if path == Path("/etc/machine-id")
            else original_read_text(path, *args, **kwargs)
        ),
    )
    monkeypatch.setattr(tools, "_source_revision", lambda: "source-sha")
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
            served_model_name=["snapshot-alias", "secondary-alias"],
            revision="model-sha",
            tokenizer_revision="tokenizer-sha",
        ),
        ("Qwen/Qwen3-0.6B",),
        inventory,
        _oracle(),
        tmp_path,
    )

    assert manifest.schema_version == 1
    assert manifest.source_revision == "source-sha"
    assert manifest.binary_revision == "binary-build"
    assert manifest.model == "Qwen/Qwen3-0.6B"
    assert manifest.served_model_name == "snapshot-alias"
    assert manifest.oracle_sampled_token_logprob == -0.125


def test_torch_identity_does_not_import_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    torch_package = tmp_path / "torch"
    torch_package.mkdir()
    (torch_package / "version.py").write_text('cuda = "13.0"\n')
    tools = LocalSnapshotTools()
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "2.9.0")
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda _name: SimpleNamespace(submodule_search_locations=[str(torch_package)]),
    )
    real_import = builtins.__import__

    def reject_torch_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise AssertionError(f"snapshot identity imported {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_torch_import)

    assert tools._torch_identity() == ("2.9.0", "13.0")


def test_source_revision_does_not_import_vllm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package = tmp_path / "vllm"
    package.mkdir()
    package_init = package / "__init__.py"
    package_init.write_text("")
    tools = LocalSnapshotTools()
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda _name: SimpleNamespace(origin=str(package_init)),
    )
    monkeypatch.setattr(
        tools,
        "_run",
        lambda command, **_kwargs: SimpleNamespace(
            stdout="source-sha\n" if "rev-parse" in command else ""
        ),
    )
    real_import = builtins.__import__

    def reject_vllm_import(name, *args, **kwargs):
        if name == "vllm" or name.startswith("vllm."):
            raise AssertionError(f"snapshot identity imported {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_vllm_import)

    assert tools._source_revision() == "source-sha"


def test_source_revision_rejects_a_dirty_editable_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    package = tmp_path / "vllm"
    package.mkdir()
    package_init = package / "__init__.py"
    package_init.write_text("")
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

    assert tools.restore(artifact) == 100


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
    original_is_symlink = Path.is_symlink

    def replace_target_after_check(path: Path) -> bool:
        is_symlink = original_is_symlink(path)
        if path == target:
            assert not is_symlink
            target.unlink()
            target.symlink_to(replacement)
        return is_symlink

    monkeypatch.setattr(Path, "is_symlink", replace_target_after_check)

    def fake_restore(action: str, artifact: Path, _arguments: list[str]) -> None:
        assert action == "restore"
        assert stat.S_ISREG(target.lstat().st_mode)
        (artifact / "restored.pid").write_text("100")

    monkeypatch.setattr(tools, "_criu", fake_restore)
    monkeypatch.setattr(
        tools,
        "_run",
        lambda *_args, **_kwargs: SimpleNamespace(stdout="100"),
    )

    assert tools.restore(artifact) == 100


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


def test_http_canary_uses_ipv6_loopback_and_served_alias(
    monkeypatch: pytest.MonkeyPatch,
):
    tools = LocalSnapshotTools()
    requests: list[urllib.request.Request] = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self) -> bytes:
            return (
                b'{"choices":[{"token_ids":[12095],"text":" Paris",'
                b'"logprobs":{"token_logprobs":[-0.125]}}]}'
            )

    def fake_urlopen(request: urllib.request.Request, timeout: int) -> FakeResponse:
        assert timeout == 120
        requests.append(request)
        return FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    manifest = _controller_manifest(
        model="source-model",
        served_model_name="snapshot-alias",
    )
    assert tools.request_oracle("::", 8000, manifest) == _oracle()

    expected_payload = {
        "model": "snapshot-alias",
        "prompt": "The capital of France is",
        "min_tokens": 1,
        "max_tokens": 1,
        "temperature": 0,
        "seed": 0,
        "logprobs": 0,
        "return_token_ids": True,
    }
    assert [json.loads(request.data or b"") for request in requests] == [
        expected_payload
    ]
    assert [request.full_url for request in requests] == [
        "http://[::1]:8000/v1/completions"
    ]
