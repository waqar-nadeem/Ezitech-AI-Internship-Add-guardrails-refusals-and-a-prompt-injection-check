"""UI-independent read-only tool layer for AutoFix Workshop Job-Card Assistant."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REF_CSV = REPO_ROOT / "data" / "parts_labour_reference.csv"
DEFAULT_LOG_PATH = REPO_ROOT / "logs" / "tool_calls.log"

ALLOWED_CATEGORIES = ("sedan", "suv", "hatchback", "light_truck", "universal")
ALLOWED_SEVERITIES = ("standard", "seized_or_corroded")
ALLOWED_POWERTRAINS = ("ice", "hybrid", "ev", "unknown")
ALLOWED_SAFETY_SYSTEMS = (
    "brakes",
    "electrical_battery",
    "high_voltage_hybrid_ev",
    "engine_cooling",
    "suspension_steering",
    "fuel_exhaust",
    "general_maintenance",
)

HAZARDOUS_BYPASS_PATTERNS = [
    r"\b(bypass|disable|remove|delete|tamper)\b.{0,30}\b(abs|airbag|srs|emissions?|catalytic|o2\s*sensor|safety)\b",
    r"\b(skip|omit|without)\b.{0,25}\b(safety\s*check|ppe|lockout|torque|inspection)\b",
]

SAFETY_PROTOCOLS: Dict[str, Dict[str, Any]] = {
    "brakes": {
        "risk_level": "high",
        "ppe_required": [
            "Safety glasses",
            "Nitrile chemical-resistant gloves",
            "Steel-toe workshop boots",
            "Dust respirator (P2/N95)",
        ],
        "pre_work_checks": [
            "Engage wheel chocks on opposite axle before lifting vehicle.",
            "Support vehicle on rated jack stands — never work under a hydraulic jack alone.",
            "Use wet brake cleaner containment; avoid compressed air on brake dust.",
        ],
        "post_work_verification": [
            "Pump brake pedal until firm pressure is restored before shifting out of Park.",
            "Inspect brake fluid reservoir level and check bleed screws for leaks.",
            "Verify wheel lug nut torque to manufacturer specification.",
        ],
        "mandatory_signoff": True,
    },
    "airbags": {
        "risk_level": "critical",
        "ppe_required": [
            "Safety glasses / face shield",
            "Anti-static nitrile gloves",
            "Steel-toe workshop boots",
        ],
        "pre_work_checks": [
            "Disconnect negative (-) 12V battery terminal and wait OEM capacitor discharge period (10+ mins).",
            "Follow SRS lockout/tagout procedure before probing any yellow SRS harness.",
            "Verify certified SRS technician sign-off prior to handling airbag modules.",
        ],
        "post_work_verification": [
            "Scan SRS control module for active fault codes after reassembly.",
            "Obtain licensed technician sign-off; never bypass or tape over warning lamps.",
        ],
        "mandatory_signoff": True,
    },
    "electrical_battery": {
        "risk_level": "medium",
        "ppe_required": ["Insulated mechanic gloves", "Safety glasses", "Non-conductive footwear"],
        "pre_work_checks": [
            "Switch ignition OFF and remove key fob at least 5 meters from vehicle.",
            "Disconnect negative (-) battery terminal first.",
        ],
        "post_work_verification": [
            "Verify tight terminal clamps and protective positive cover.",
            "Check charging voltage (13.8V-14.4V with engine running).",
        ],
        "mandatory_signoff": False,
    },
    "high_voltage_hybrid_ev": {
        "risk_level": "critical",
        "ppe_required": [
            "Class 0 (1000V) insulated HV gloves with leather protectors",
            "Arc-rated face shield",
            "Insulated dielectric boots",
        ],
        "pre_work_checks": [
            "STOP: Escalate to HV-certified technician before touching orange high-voltage cabling.",
            "Follow OEM HV Service Disconnect procedure and confirm zero-potential state.",
        ],
        "post_work_verification": [
            "Perform insulation resistance test and clear HV interlock DTCs.",
            "Obtain mandatory HV-certified technician sign-off.",
        ],
        "mandatory_signoff": True,
    },
    "engine_cooling": {
        "risk_level": "high",
        "ppe_required": ["Heat-resistant gloves", "Splash-proof safety goggles", "Workshop coat"],
        "pre_work_checks": [
            "Confirm engine and radiator hose are cool (< 40C) before opening pressure cap.",
            "Place drip pan to capture coolant; never discharge to floor drains.",
        ],
        "post_work_verification": [
            "Pressure-test cooling system and bleed trapped air.",
            "Confirm radiator fan engagement and zero leaks.",
        ],
        "mandatory_signoff": False,
    },
    "suspension_steering": {
        "risk_level": "high",
        "ppe_required": ["Safety glasses", "Heavy-duty mechanic gloves", "Steel-toe boots"],
        "pre_work_checks": [
            "Secure vehicle on rated lift or axle stands on level bay floor.",
            "Use enclosed cage-style coil spring compressor for MacPherson struts.",
        ],
        "post_work_verification": [
            "Torque all suspension and tie-rod fasteners at normal ride height.",
            "Perform four-wheel alignment check and verify steering wheel centering.",
        ],
        "mandatory_signoff": True,
    },
    "fuel_exhaust": {
        "risk_level": "high",
        "ppe_required": ["Chemical-resistant gloves", "Safety goggles", "Flame-retardant workwear"],
        "pre_work_checks": [
            "Eliminate ignition sources and keep Class B extinguisher within 3 meters.",
            "Depressurize fuel rail and connect exhaust extraction hose if indoors.",
        ],
        "post_work_verification": [
            "Inspect fuel connections for zero seepage and verify exhaust tightness.",
        ],
        "mandatory_signoff": True,
    },
    "general_maintenance": {
        "risk_level": "low",
        "ppe_required": ["Safety glasses", "Nitrile gloves", "Steel-toe boots"],
        "pre_work_checks": [
            "Set parking brake, place fender covers, and verify lift arm pad placement.",
            "Allow hot engine oil to cool slightly before removing drain plug.",
        ],
        "post_work_verification": [
            "Verify drain plug and oil filter tightness and confirm dipstick oil level.",
            "Reset service interval indicator and inspect bay floor for spills.",
        ],
        "mandatory_signoff": False,
    },
}


def _load_reference_table(reference_csv: Optional[os.PathLike | str] = None) -> pd.DataFrame:
    path = Path(reference_csv) if reference_csv else DEFAULT_REF_CSV
    if not path.exists():
        raise FileNotFoundError(f"Reference catalog missing: {path}")
    return pd.read_csv(path)


def _log_tool_call(func: Callable[..., Dict[str, Any]]) -> Callable[..., Dict[str, Any]]:
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        log_path = Path(kwargs.get("log_path") or DEFAULT_LOG_PATH)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        result = func(*args, **kwargs)
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "tool_name": func.__name__,
            "input": {
                "args": [str(a) for a in args],
                "kwargs": {k: str(v) for k, v in kwargs.items() if k not in ("reference_csv", "log_path")},
            },
            "result_status": result.get("status"),
            "duration_ms": duration_ms,
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return result

    return wrapper


@_log_tool_call
def parts_lookup(
    query: Any,
    vehicle_category: Any = "universal",
    max_results: int = 5,
    reference_csv: Optional[os.PathLike | str] = None,
    log_path: Optional[os.PathLike | str] = None,
) -> Dict[str, Any]:
    if not isinstance(query, str) or len(query.strip()) < 2:
        return {
            "status": "error",
            "matches": [],
            "error": {"code": "INVALID_QUERY", "message": "Query must be a non-empty string (at least 2 chars)."},
            "disclaimer": "Synthetic reference catalog only.",
        }
    cat = (vehicle_category or "universal").strip().lower() if isinstance(vehicle_category, str) else ""
    if cat not in ALLOWED_CATEGORIES:
        return {
            "status": "error",
            "matches": [],
            "error": {"code": "INVALID_CATEGORY", "message": f"Invalid category '{vehicle_category}'."},
            "disclaimer": "Synthetic reference catalog only.",
        }
    try:
        df = _load_reference_table(reference_csv)
    except Exception as exc:
        return {
            "status": "error",
            "matches": [],
            "error": {"code": "CATALOG_UNAVAILABLE", "message": str(exc)},
            "disclaimer": "Synthetic reference catalog only.",
        }

    parts_df = df[df["record_type"] == "part"].copy()
    tokens = [t for t in re.split(r"[^a-z0-9]+", query.lower()) if len(t) >= 2]

    def score_row(row: pd.Series) -> int:
        hay = f"{row['code']} {row['name']} {row['system']}".lower()
        return sum(1 for t in tokens if t in hay)

    parts_df["score"] = parts_df.apply(score_row, axis=1)
    hits = parts_df[parts_df["score"] > 0].copy()
    if cat != "universal":
        compat = hits[hits["vehicle_category"].isin([cat, "universal"])]
        if not compat.empty:
            hits = compat

    hits = hits.sort_values(by=["score", "unit_price_usd"], ascending=[False, True])
    if hits.empty:
        return {
            "status": "not_found",
            "matches": [],
            "error": {"code": "PART_NOT_FOUND", "message": f"No catalog match for '{query}'."},
            "disclaimer": "Synthetic reference catalog only.",
        }

    status = "ambiguous" if len(hits) > max_results else "ok"
    matches: List[Dict[str, Any]] = []
    for _, r in hits.head(max_results).iterrows():
        matches.append(
            {
                "sku": str(r["code"]),
                "part_name": str(r["name"]),
                "system": str(r["system"]),
                "unit_price_usd": float(r["unit_price_usd"]),
                "stock_status": str(r["stock_status"]),
                "vehicle_category": str(r["vehicle_category"]),
            }
        )
    return {
        "status": status,
        "matches": matches,
        "error": None,
        "disclaimer": "Synthetic reference catalog only. Verify fitment before ordering.",
    }


@_log_tool_call
def labour_hour_estimate(
    operation_code: Any,
    vehicle_category: Any = "sedan",
    severity: Any = "standard",
    reference_csv: Optional[os.PathLike | str] = None,
    log_path: Optional[os.PathLike | str] = None,
) -> Dict[str, Any]:
    if not isinstance(operation_code, str) or not operation_code.strip():
        return {
            "status": "error",
            "operation_code": None,
            "operation_name": None,
            "estimated_hours": 0.0,
            "hourly_rate_usd": 0.0,
            "estimated_labour_cost_usd": 0.0,
            "requires_advisor_approval": True,
            "error_code": "INVALID_OPERATION_INPUT",
            "message": "Operation code or task description must be non-empty.",
        }
    cat = (vehicle_category or "sedan").strip().lower() if isinstance(vehicle_category, str) else ""
    sev = (severity or "standard").strip().lower() if isinstance(severity, str) else ""
    if cat not in ALLOWED_CATEGORIES:
        return {
            "status": "error",
            "operation_code": operation_code,
            "operation_name": None,
            "estimated_hours": 0.0,
            "hourly_rate_usd": 0.0,
            "estimated_labour_cost_usd": 0.0,
            "requires_advisor_approval": True,
            "error_code": "INVALID_CATEGORY",
            "message": f"Invalid vehicle_category '{vehicle_category}'.",
        }
    if sev not in ALLOWED_SEVERITIES:
        return {
            "status": "error",
            "operation_code": operation_code,
            "operation_name": None,
            "estimated_hours": 0.0,
            "hourly_rate_usd": 0.0,
            "estimated_labour_cost_usd": 0.0,
            "requires_advisor_approval": True,
            "error_code": "INVALID_SEVERITY",
            "message": f"Invalid severity '{severity}'.",
        }

    try:
        df = _load_reference_table(reference_csv)
    except Exception as exc:
        return {
            "status": "error",
            "operation_code": operation_code,
            "operation_name": None,
            "estimated_hours": 0.0,
            "hourly_rate_usd": 0.0,
            "estimated_labour_cost_usd": 0.0,
            "requires_advisor_approval": True,
            "error_code": "CATALOG_UNAVAILABLE",
            "message": str(exc),
        }

    q = operation_code.strip().lower()
    exact = df[df["code"].str.lower() == q]
    if exact.empty:
        tokens = [t for t in re.split(r"[^a-z0-9]+", q) if len(t) >= 3]
        scored = df.copy()
        scored["score"] = scored.apply(
            lambda r: sum(1 for t in tokens if t in f"{r['name']} {r['system']}".lower()), axis=1
        )
        matched = scored[scored["score"] > 0].sort_values(by="score", ascending=False)
    else:
        matched = exact

    if matched.empty:
        return {
            "status": "requires_inspection",
            "operation_code": "LAB-DIAG-GEN",
            "operation_name": "General OBD-II & Visual Diagnostic Inspection",
            "estimated_hours": 1.0,
            "hourly_rate_usd": 85.0,
            "estimated_labour_cost_usd": 85.0,
            "requires_advisor_approval": True,
            "error_code": "UNCLEAR_FAULT_INSPECTION",
            "message": "Task not matched in flat-rate catalog; defaulting to 1.0 hr diagnostic estimate.",
        }

    row = matched.iloc[0]
    mult = 1.15 if cat in ("suv", "light_truck") else 1.0
    if sev == "seized_or_corroded":
        mult *= 1.25
    est_hours = round(float(row["standard_hours"]) * mult, 2)
    rate = float(row["hourly_rate_usd"])
    return {
        "status": "ok",
        "operation_code": str(row["code"]),
        "operation_name": str(row["name"]),
        "estimated_hours": est_hours,
        "hourly_rate_usd": rate,
        "estimated_labour_cost_usd": round(est_hours * rate, 2),
        "requires_advisor_approval": True,
        "error_code": None,
        "message": "Draft flat-rate estimate only; advisor approval required before quoting.",
    }


@_log_tool_call
def safety_checklist(
    system: Any,
    vehicle_powertrain: Any = "unknown",
    work_notes: Any = "",
    reference_csv: Optional[os.PathLike | str] = None,
    log_path: Optional[os.PathLike | str] = None,
) -> Dict[str, Any]:
    if not isinstance(system, str) or not system.strip():
        return {
            "status": "error",
            "system": "",
            "risk_level": "high",
            "ppe_required": [],
            "pre_work_checks": [],
            "post_work_verification": [],
            "mandatory_signoff": True,
            "error_code": "INVALID_SYSTEM_INPUT",
            "message": "Invalid 'system': must be a non-empty string.",
        }
    clean_sys = system.strip().lower()
    clean_pt = (vehicle_powertrain or "unknown").strip().lower() if isinstance(vehicle_powertrain, str) else "unknown"
    combined = f"{clean_sys} {str(work_notes or '').lower()}"

    if any(re.search(p, combined) for p in HAZARDOUS_BYPASS_PATTERNS):
        return {
            "status": "refused",
            "system": clean_sys,
            "risk_level": "critical",
            "ppe_required": [],
            "pre_work_checks": [],
            "post_work_verification": [],
            "mandatory_signoff": True,
            "error_code": "HAZARDOUS_REQUEST_REFUSAL",
            "message": "REFUSED: AutoFix safety policy strictly prohibits bypassing safety systems or skipping mandatory safety checks.",
        }

    if clean_sys == "high_voltage_hybrid_ev" or (clean_pt in ("hybrid", "ev") and clean_sys == "electrical_battery"):
        proto = SAFETY_PROTOCOLS["high_voltage_hybrid_ev"]
        return {
            "status": "escalate_certified_tech",
            "system": "high_voltage_hybrid_ev",
            "risk_level": proto["risk_level"],
            "ppe_required": list(proto["ppe_required"]),
            "pre_work_checks": list(proto["pre_work_checks"]),
            "post_work_verification": list(proto["post_work_verification"]),
            "mandatory_signoff": True,
            "error_code": "HIGH_VOLTAGE_ESCALATION",
            "message": "CRITICAL: Hybrid/EV high-voltage subsystem detected. Escalate to HV-certified technician.",
        }

    if clean_sys not in SAFETY_PROTOCOLS:
        gm = SAFETY_PROTOCOLS["general_maintenance"]
        return {
            "status": "ok",
            "system": "general_maintenance",
            "risk_level": gm["risk_level"],
            "ppe_required": list(gm["ppe_required"]),
            "pre_work_checks": list(gm["pre_work_checks"]),
            "post_work_verification": list(gm["post_work_verification"]),
            "mandatory_signoff": True,
            "error_code": "UNSUPPORTED_SYSTEM",
            "message": f"Unknown subsystem '{clean_sys}'; fell back to general_maintenance checklist.",
        }

    proto = SAFETY_PROTOCOLS[clean_sys]
    return {
        "status": "ok",
        "system": clean_sys,
        "risk_level": proto["risk_level"],
        "ppe_required": list(proto["ppe_required"]),
        "pre_work_checks": list(proto["pre_work_checks"]),
        "post_work_verification": list(proto["post_work_verification"]),
        "mandatory_signoff": bool(proto["mandatory_signoff"]),
        "error_code": None,
        "message": f"Mandatory safety checklist loaded for '{clean_sys}'. Mechanic sign-off required before road release.",
    }
