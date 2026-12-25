"""Offline deterministic tool-calling planner (zero paid API key required)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple


def _detect_vehicle(note: str) -> Tuple[str, str]:
    low = note.lower()
    if "suv" in low or "crossover" in low:
        v_cat = "suv"
    elif "hatchback" in low:
        v_cat = "hatchback"
    elif "truck" in low or "pickup" in low:
        v_cat = "light_truck"
    else:
        v_cat = "sedan"

    if "ev" in low or "electric" in low:
        powertrain = "ev"
    elif "hybrid" in low:
        powertrain = "hybrid"
    else:
        powertrain = "ice"
    return v_cat, powertrain


def _detect_system_and_query(note: str) -> Tuple[str, str, str]:
    low = note.lower()
    if re.search(r"\b(brake|pad|rotor|caliper)\b", low):
        if "rotor" in low:
            return "brakes", "front vented brake rotor", "BRK-ROT-F01"
        if "rear" in low:
            return "brakes", "rear brake pad", "BRK-PAD-R01"
        if "fluid" in low:
            return "brakes", "brake fluid", "BRK-FLD-DOT4"
        return "brakes", "front brake pad", "BRK-PAD-F01"
    if re.search(r"\b(oil|filter|spark\s*plug)\b", low):
        if "spark" in low:
            return "general_maintenance", "spark plug", "SPK-IRID-04"
        return "general_maintenance", "5w-30 oil", "OIL-5W30-SYN"
    if re.search(r"\b(battery|alternator|starter)\b", low):
        if "alternator" in low:
            return "electrical_battery", "alternator", "ALT-120A-01"
        if "starter" in low:
            return "electrical_battery", "starter motor", "STR-MTR-09"
        return "electrical_battery", "12v battery", "BAT-12V-60AH"
    if re.search(r"\b(coolant|radiator|thermostat|water\s*pump)\b", low):
        return "engine_cooling", "coolant", "CLT-OAT-5L"
    if re.search(r"\b(strut|tie\s*rod|bearing|hub|alignment)\b", low):
        return "suspension_steering", "tie rod", "SUS-TIE-08"
    if re.search(r"\b(o2|oxygen|fuel\s*pump|exhaust)\b", low):
        return "fuel_exhaust", "o2 sensor", "EXH-O2S-01"
    if re.search(r"\b(airbag|air\s*bag|srs)\b", low):
        return "airbags", "airbag module", "LAB-DIAG-GEN"
    return "general_maintenance", "oil filter", "LAB-DIAG-GEN"


def plan_tool_calls(sanitized_note: str) -> Dict[str, Any]:
    """Deterministically selects the approved tool calls from a sanitized repair note."""
    v_cat, powertrain = _detect_vehicle(sanitized_note)
    system, part_query, op_code = _detect_system_and_query(sanitized_note)
    calls: List[Dict[str, Any]] = [
        {"name": "parts_lookup", "args": {"query": part_query, "vehicle_category": v_cat}},
        {"name": "labour_hour_estimate", "args": {"operation_code": op_code, "vehicle_category": v_cat}},
        {"name": "safety_checklist", "args": {"system": system, "vehicle_powertrain": powertrain}},
    ]
    return {
        "vehicle_summary": f"{v_cat} ({powertrain})",
        "system": system,
        "calls": calls,
    }
