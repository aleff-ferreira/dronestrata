# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


LIFECYCLE_STEPS = [
    "design_flight",
    "load_into_dji_fly",
    "import_photos",
    "build_map",
    "inspect_results",
    "export_package",
]

STEP_LABELS = {
    "design_flight": "Design Flight",
    "load_into_dji_fly": "Load into DJI Fly",
    "import_photos": "Import Photos",
    "build_map": "Build Map",
    "inspect_results": "Inspect Results",
    "export_package": "Export Package",
}

STEP_OUTCOMES = {
    "design_flight": "Validated flight package",
    "load_into_dji_fly": "Verified DJI Fly mission folder",
    "import_photos": "Photo set ready for mapping",
    "build_map": "DSM and orthomosaic outputs",
    "inspect_results": "Reviewed QC and previews",
    "export_package": "Operator report package",
}


@dataclass
class ProjectLifecycle:
    active_step: str = "design_flight"
    completed: set[str] = field(default_factory=set)
    flight_ready: bool = False
    dji_fly_ready: bool = False
    photos_ready: bool = False
    map_ready: bool = False
    results_ready: bool = False
    package_exported: bool = False
    messages: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["completed"] = sorted(self.completed)
        data["labels"] = STEP_LABELS
        data["outcomes"] = STEP_OUTCOMES
        return data


def transition(state: ProjectLifecycle, event: str) -> ProjectLifecycle:
    next_state = ProjectLifecycle(
        active_step=state.active_step,
        completed=set(state.completed),
        flight_ready=state.flight_ready,
        dji_fly_ready=state.dji_fly_ready,
        photos_ready=state.photos_ready,
        map_ready=state.map_ready,
        results_ready=state.results_ready,
        package_exported=state.package_exported,
        messages=list(state.messages),
    )
    if event == "flight_designed":
        next_state.flight_ready = True
        next_state.completed.add("design_flight")
        next_state.active_step = "load_into_dji_fly"
    elif event == "dji_fly_loaded":
        if not next_state.flight_ready:
            next_state.messages.append("Design and validate the flight before loading it into DJI Fly.")
            return next_state
        next_state.dji_fly_ready = True
        next_state.completed.add("load_into_dji_fly")
        next_state.active_step = "import_photos"
    elif event == "photos_imported":
        next_state.photos_ready = True
        next_state.completed.add("import_photos")
        next_state.active_step = "build_map"
    elif event == "map_built":
        if not next_state.photos_ready:
            next_state.messages.append("Import the photo set before marking the map as built.")
            return next_state
        next_state.map_ready = True
        next_state.completed.add("build_map")
        next_state.active_step = "inspect_results"
    elif event == "results_inspected":
        if not next_state.map_ready:
            next_state.messages.append("Build a map before inspecting results.")
            return next_state
        next_state.results_ready = True
        next_state.completed.add("inspect_results")
        next_state.active_step = "export_package"
    elif event == "package_exported":
        if not next_state.results_ready:
            next_state.messages.append("Inspect results before exporting the package.")
            return next_state
        next_state.package_exported = True
        next_state.completed.add("export_package")
    elif event in LIFECYCLE_STEPS:
        next_state.active_step = event
    else:
        next_state.messages.append(f"Unknown project event: {event}")
    return next_state


def readiness_cards(state: ProjectLifecycle) -> list[dict[str, Any]]:
    return [
        {
            "key": key,
            "step": STEP_LABELS[key],
            "outcome": STEP_OUTCOMES[key],
            "done": key in state.completed,
            "active": state.active_step == key,
        }
        for key in LIFECYCLE_STEPS
    ]
