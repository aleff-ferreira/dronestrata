# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from dronestrata.operator_journey import ProjectLifecycle, readiness_cards, transition


def test_workflow_blocks_out_of_order_processing_completion() -> None:
    state = ProjectLifecycle()

    out = transition(state, "map_built")

    assert out.map_ready is False
    assert out.active_step == "design_flight"
    assert out.messages


def test_workflow_advances_through_operator_steps() -> None:
    state = ProjectLifecycle()
    for event in ["flight_designed", "dji_fly_loaded", "photos_imported", "map_built", "results_inspected", "package_exported"]:
        state = transition(state, event)

    assert state.package_exported is True
    assert "export_package" in state.completed
    cards = readiness_cards(state)
    assert all(card["done"] for card in cards)
    assert [card["step"] for card in cards] == [
        "Design Flight",
        "Load into DJI Fly",
        "Import Photos",
        "Build Map",
        "Inspect Results",
        "Export Package",
    ]
