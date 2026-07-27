# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "dronestrata" / "web"


def test_live_build_has_distinct_engine_and_transport_activity_state() -> None:
    index = (WEB / "index.html").read_text(encoding="utf-8")
    script = (WEB / "app.js").read_text(encoding="utf-8")
    styles = (WEB / "styles.css").read_text(encoding="utf-8")

    assert 'id="engineActivity"' in index
    assert 'role="status" aria-live="polite" aria-atomic="true"' in index
    assert 'id="engineActivityTitle"' in index
    assert 'id="engineActivityDetail"' in index
    assert "function engineEvidenceSignature(status)" in script
    assert "function observeEngineEvidence(status)" in script
    assert "function recordMapTransport(healthy)" in script
    assert "function renderEngineActivity(status)" in script
    assert "MAP_QUIET_NOTICE_MS" in script
    assert "MAP_STALL_REVIEW_MS" in script
    assert '"Engine activity confirmed"' in script
    assert '"Long compute still connected"' in script
    assert '"Status connection interrupted"' in script
    assert "The build has not been marked failed" in script
    assert ".engineActivity.connectionLost" in styles
    assert ".engineActivity.quiet" in styles


def test_status_poll_has_a_bounded_timeout_and_keeps_retrying() -> None:
    script = (WEB / "app.js").read_text(encoding="utf-8")

    assert 'api("/api/map/status", undefined, { timeoutMs: 8000 })' in script
    assert "timeoutController.abort()" in script
    assert "recordMapTransport(false)" in script
    assert 'setConnection("offline", "Connection lost")' in script
    assert "scheduleMapPoll(isBuildRunning() ? 1400 : 12000)" in script


def test_activity_signature_excludes_elapsed_time_to_avoid_false_liveness() -> None:
    script = (WEB / "app.js").read_text(encoding="utf-8")
    function_body = script.split("function engineEvidenceSignature(status)", 1)[1].split(
        "function observeEngineEvidence(status)", 1
    )[0]

    assert "elapsed_seconds" not in function_body
    assert "estimate_label" not in function_body
    assert "latest_event" in function_body
    assert "counters" in function_body
