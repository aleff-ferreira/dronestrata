# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "dronestrata" / "web" / "app.js").read_text(encoding="utf-8")
MARKUP = (ROOT / "dronestrata" / "web" / "index.html").read_text(encoding="utf-8")
STYLES = (ROOT / "dronestrata" / "web" / "styles.css").read_text(encoding="utf-8")


def _section(start: str, end: str) -> str:
    return SCRIPT[SCRIPT.index(start) : SCRIPT.index(end)]


def test_evidence_map_renders_from_contract_metrics_and_artifact_capability() -> None:
    render = _section("function renderEvidenceMap", "function renderArtifacts")

    assert "metrics.evidence_map" in render
    assert 'evidence.status === "rendered"' in render
    assert '"evidence_map_v0.png"' in render
    assert "section.hidden = !rendered" in render
    assert "formatEvidencePercent" in render


def test_evidence_map_legend_covers_all_four_classes_with_honest_labels() -> None:
    labels = _section("const EVIDENCE_MAP_CLASS_LABELS", "function evidenceMapArtifactUrl")

    for key in ("supported", "qualified", "software_path", "needs_new_photos"):
        assert key in labels
    assert "New photos required" in labels
    assert "qualified" in labels


def test_evidence_map_url_comes_from_registered_artifact_capabilities() -> None:
    lookup = _section("function evidenceMapArtifactUrl", "function renderEvidenceMap")

    assert "status.artifact_capabilities" in lookup
    assert "run.artifacts" in lookup
    assert "/api/map/artifact?id=" in lookup


def test_render_product_invokes_evidence_map_and_markup_defaults_hidden() -> None:
    product = _section("function renderProduct", "function qaFailureRecoveryDescription")

    assert "renderEvidenceMap(product, run, status)" in product
    assert 'id="evidenceMapSection"' in MARKUP
    assert "hidden" in MARKUP.split('id="evidenceMapSection"')[1].split(">")[0]
    assert ".evidenceMapSwatch" in STYLES
