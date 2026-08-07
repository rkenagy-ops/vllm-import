# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Tests for POST /weight_checker — SHA-256 per-tensor weight snapshot/compare.

Endpoint actions:
  snapshot  → take fresh digests, store them in app.state.weight_checker
  compare   → diff current weights against stored snapshot
  checksum  → return per-tensor SHA-256 without storing (idempotent)
  overwrite GPU weights with random values (debug aid)

RFC: https://github.com/vllm-project/vllm/issues/45585
"""
import os

import pytest
import requests

from .conftest import gen, get_world_size, health, ok, server, sleep, wake

# Which TP sizes to run. Default: single-GPU + TP=2.
_SUPPORTED_TP = [int(x) for x in os.environ.get("VLLM_TEST_TP", "1,2").split(",") if x]

# One port per TP. Since only one server is alive per TP at any time and TP
# runs are serial, a single port slot per TP is sufficient.
_PORT_BY_TP = {1: 8830, 2: 9830}


def _wc(url: str, action: str, **kwargs) -> requests.Response:
    return requests.post(
        f"{url}/weight_checker", json={"action": action, **kwargs}, timeout=30
    )


def _tp_args(tp: int) -> list[str]:
    # TP=1 needs no extra flags; TP>1 launches a tensor-parallel server.
    return [] if tp == 1 else ["--tensor-parallel-size", str(tp)]


@pytest.fixture(scope="module", params=_SUPPORTED_TP)
def wc_server(request):
    """One booted vLLM server per TP, shared by all classes in this module.

    ``params`` makes pytest run every tp=1 test (fixture torn down, server
    closed) before it moves on to tp=2, so different TPs never run at the
    same time. Yields ``(tp, url)``.
    """
    tp = request.param
    port = _PORT_BY_TP[tp]
    cm = server(port=port, dummy_weights=True, extra_args=_tp_args(tp))
    url = cm.__enter__()
    try:
        yield (tp, url)
    finally:
        cm.__exit__(None, None, None)


class TestWeightChecker:
    """snapshot / compare / checksum lifecycle on ONE shared server per TP."""

    def test_compare_without_snapshot_returns_400(self, wc_server):
        # Runs first per TP: a freshly-booted server has no snapshot yet.
        tp, url = wc_server
        r = _wc(url, "compare")
        assert r.status_code == 400, (
            f"expected 400 for compare without snapshot, got {r.status_code}: {r.text}"
        )
        assert health(url) == 200

    def test_world_size_matches_tp(self, wc_server):
        tp, url = wc_server
        ws = get_world_size(url, include_dp=False).json()["world_size"]
        assert ws == tp, f"expected world_size {tp}, got {ws}"

    def test_snapshot_returns_n_tensors(self, wc_server):
        tp, url = wc_server
        r = _wc(url, "snapshot")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["status"] == "snapshotted"
        assert isinstance(body["n_tensors"], int)
        assert body["n_tensors"] > 0, f"expected > 0 tensors, got {body}"

    def test_snapshot_then_compare_matches(self, wc_server):
        tp, url = wc_server
        assert _wc(url, "snapshot").status_code == 200
        r = _wc(url, "compare")
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["match"] is True, f"expected match=True, got {body}"
        assert body["mismatches"] == [], f"unexpected mismatches: {body}"

    def test_compare_is_one_shot(self, wc_server):
        tp, url = wc_server
        # a second compare (without a fresh snapshot) must return 400
        assert _wc(url, "snapshot").status_code == 200
        r1 = _wc(url, "compare")
        assert r1.status_code == 200, r1.text
        r2 = _wc(url, "compare")
        assert r2.status_code == 400, (
            f"expected 400 for second compare (one-shot), got {r2.status_code}: {r2.text}"
        )

    def test_snapshot_twice_overwrites(self, wc_server):
        tp, url = wc_server
        r1 = _wc(url, "snapshot")
        r2 = _wc(url, "snapshot")
        assert r1.status_code == 200 and r2.status_code == 200
        assert r1.json()["n_tensors"] == r2.json()["n_tensors"]

    def test_checksum_returns_dict_of_hex(self, wc_server):
        tp, url = wc_server
        r = _wc(url, "checksum")
        assert r.status_code == 200, r.text
        body = r.json()
        assert "checksums" in body and isinstance(body["checksums"], dict)
        assert len(body["checksums"]) > 0
        for name, digest in body["checksums"].items():
            assert isinstance(digest, str), f"{name}: digest is not str"
            assert len(digest) == 64, f"{name}: digest len {len(digest)} != 64"

    def test_checksum_stable_across_calls(self, wc_server):
        tp, url = wc_server
        r1 = _wc(url, "checksum").json()["checksums"]
        r2 = _wc(url, "checksum").json()["checksums"]
        assert r1 == r2, "checksum not stable: same weights, different digests"

    def test_checksum_does_not_affect_snapshot(self, wc_server):
        tp, url = wc_server
        assert _wc(url, "snapshot").status_code == 200
        _wc(url, "checksum")
        r = _wc(url, "compare")
        assert r.status_code == 200, r.text
        assert r.json()["match"] is True, f"checksum clobbered snapshot: {r.json()}"

    def test_sleep_wake_does_not_change_weights(self, wc_server):
        tp, url = wc_server
        assert _wc(url, "snapshot").status_code == 200
        assert sleep(url) == 200
        assert wake(url) == 200
        r = _wc(url, "compare")
        assert r.status_code == 200, r.text
        assert r.json()["match"] is True, f"sleep/wake changed weights: {r.json()}"

    def test_generate_does_not_change_weights(self, wc_server):
        tp, url = wc_server
        assert _wc(url, "snapshot").status_code == 200
        assert ok(gen(url))
        r = _wc(url, "compare")
        assert r.status_code == 200, r.text
        assert r.json()["match"] is True, f"generate changed weights: {r.json()}"


class TestWeightCheckerErrors:
    """Invalid requests rejected cleanly (shares the same per-TP server)."""

    def test_missing_action_returns_400(self, wc_server):
        tp, url = wc_server
        r = requests.post(f"{url}/weight_checker", json={}, timeout=10)
        assert r.status_code in (400, 422), r.text
        assert health(url) == 200

    def test_unknown_action_returns_400(self, wc_server):
        tp, url = wc_server
        r = _wc(url, "frobnicate")
        assert r.status_code in (400, 422), r.text
        assert health(url) == 200


class TestWeightCheckerReset:
    """reset randomizes GPU weights.

    Runs LAST for each TP (intentionally defined after the other two classes)
    so the random overwrite on the shared server cannot hurt earlier
    checksum/snapshot/compare tests.
    """

    def test_reset_changes_weights(self, wc_server):
        tp, url = wc_server
        assert _wc(url, "snapshot").status_code == 200
        r = _wc(url, "reset")
        assert r.status_code == 200, r.text
        assert r.json()["status"] == "reset"

        # weights changed => compare must report match=False
        r2 = _wc(url, "compare")
        assert r2.status_code == 200, r2.text
        body = r2.json()
        assert body["match"] is False, f"expected mismatch after reset: {body}"
        assert body["mismatches"], "expected at least one mismatch"

    def test_reset_is_idempotent(self, wc_server):
        tp, url = wc_server
        # reset does not need a prior snapshot and repeats cleanly
        r = _wc(url, "reset")
        assert r.status_code == 200
        r2 = _wc(url, "reset")
        assert r2.status_code == 200
