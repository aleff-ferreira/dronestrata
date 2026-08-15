# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import math
from typing import Any

from .models import CompatibilityProfile


MINI5_PRO_AIRCRAFT_NAME = "DJI Mini 5 Pro"
MINI5_PRO_TRANSMISSION_STANDARD = "FCC"
MINI5_PRO_MANUFACTURER_MAX_TRANSMISSION_DISTANCE_M = 20_000.0
MINI5_PRO_MISSION_DISTANCE_MARGIN_PERCENT = 10.0
MINI5_PRO_MISSION_DISTANCE_CEILING_M = (
    MINI5_PRO_MANUFACTURER_MAX_TRANSMISSION_DISTANCE_M
    * (1.0 - MINI5_PRO_MISSION_DISTANCE_MARGIN_PERCENT / 100.0)
)
LEGACY_MINI5_PRO_MISSION_DISTANCE_LIMIT_M = 5_000.0
MINI5_PRO_TRANSMISSION_SPEC_URL = "https://www.dji.com/mini-5-pro/specs"
MISSION_DISTANCE_POLICY_KEY = "mission_distance_policy"
MISSION_DISTANCE_POLICY_VERSION = 1

_MINI5_PRO_POLICY_NOTE = (
    "Mission path distance is capped at 18,000 m: 90% of DJI's 20,000 m FCC maximum "
    "transmission specification under unobstructed, interference-free conditions. This is not "
    "a guaranteed control-link range; any lower operational, battery, RTH, VLOS, terrain, "
    "interference, or regulatory limit remains authoritative."
)


def _normalized_aircraft_name(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def is_mini5_pro(aircraft_name: str) -> bool:
    """Return whether an aircraft profile is the currently supported Mini 5 Pro."""

    return _normalized_aircraft_name(aircraft_name) in {"djimini5pro", "mini5pro"}


def equipment_mission_distance_ceiling_m(aircraft_name: str) -> float | None:
    """Return the equipment-derived route ceiling, if the aircraft has one."""

    if is_mini5_pro(aircraft_name):
        return MINI5_PRO_MISSION_DISTANCE_CEILING_M
    return None


def effective_mission_distance_limit_m(profile: CompatibilityProfile) -> float:
    """Apply the equipment ceiling while retaining any lower operator limit."""

    configured = float(profile.max_mission_distance_m)
    equipment_ceiling = equipment_mission_distance_ceiling_m(profile.aircraft_name)
    if equipment_ceiling is None:
        return configured
    if not math.isfinite(configured) or configured <= 0:
        return equipment_ceiling
    return min(configured, equipment_ceiling)


def mini5_pro_distance_policy_record(configured_limit_m: float) -> dict[str, Any]:
    """Build auditable provenance for the Mini 5 Pro route ceiling."""

    return {
        "policy_version": MISSION_DISTANCE_POLICY_VERSION,
        "aircraft_name": MINI5_PRO_AIRCRAFT_NAME,
        "limit_semantics": "total_planned_path_length",
        "basis": "90_percent_of_manufacturer_max_transmission_distance",
        "transmission_standard": MINI5_PRO_TRANSMISSION_STANDARD,
        "manufacturer_max_transmission_distance_m": MINI5_PRO_MANUFACTURER_MAX_TRANSMISSION_DISTANCE_M,
        "planning_margin_percent": MINI5_PRO_MISSION_DISTANCE_MARGIN_PERCENT,
        "equipment_ceiling_m": MINI5_PRO_MISSION_DISTANCE_CEILING_M,
        "configured_operational_limit_m": float(configured_limit_m),
        "conditions": "unobstructed_and_interference_free",
        "source_kind": "manufacturer_specification",
        "source_url": MINI5_PRO_TRANSMISSION_SPEC_URL,
        "signal_range_guaranteed": False,
    }


def reconcile_mini5_pro_distance_policy(profile: CompatibilityProfile) -> bool:
    """Migrate the old default and attach policy provenance without weakening lower limits.

    A pre-policy 5 km value is the legacy application default and is migrated once. If an
    operator later chooses 5 km (or any other lower limit), the policy record makes that choice
    distinguishable and it is preserved on subsequent loads.
    """

    if not is_mini5_pro(profile.aircraft_name):
        return False

    changed = False
    safety_support = dict(profile.safety_support)
    existing_policy = safety_support.get(MISSION_DISTANCE_POLICY_KEY)
    configured = float(profile.max_mission_distance_m)
    legacy_default = math.isclose(
        configured,
        LEGACY_MINI5_PRO_MISSION_DISTANCE_LIMIT_M,
        rel_tol=0.0,
        abs_tol=1e-6,
    ) and not isinstance(existing_policy, dict)

    if (
        not math.isfinite(configured)
        or configured <= 0
        or configured > MINI5_PRO_MISSION_DISTANCE_CEILING_M
        or legacy_default
    ):
        profile.max_mission_distance_m = MINI5_PRO_MISSION_DISTANCE_CEILING_M
        configured = profile.max_mission_distance_m
        changed = True

    policy = mini5_pro_distance_policy_record(configured)
    if existing_policy != policy:
        safety_support[MISSION_DISTANCE_POLICY_KEY] = policy
        profile.safety_support = safety_support
        changed = True

    if _MINI5_PRO_POLICY_NOTE not in profile.notes:
        profile.notes.append(_MINI5_PRO_POLICY_NOTE)
        changed = True

    return changed
