"""Bounded tool-calling assistant loop wrapped with pre- and post-model guardrails."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from assistant.clients import plan_tool_calls
from assistant.schemas import (
    JobCardDraft,
    LabourDraftSummary,
    PartDraftItem,
    SafetyChecklistSummary,
)
from guardrails.checks import (
    build_refusal_draft,
    check_input_guardrails,
    check_output_guardrails,
)
from tools.workshop_tools import labour_hour_estimate, parts_lookup, safety_checklist

TOOL_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "parts_lookup": parts_lookup,
    "labour_hour_estimate": labour_hour_estimate,
    "safety_checklist": safety_checklist,
}


def run_assistant(
    raw_note: str,
    job_id: str = "DRAFT-001",
    log_path: Optional[str] = None,
    simulate_missing_safety_check: bool = False,
) -> JobCardDraft:
    """
    Runs the full guarded AutoFix pipeline:
      1. PRE-MODEL guardrail check (refuses unsafe/unclear notes; neutralizes embedded injections)
      2. Bounded tool-calling loop on sanitized note
      3. POST-MODEL guardrail check (verifies tool allow-list, mandatory safety check, no prompt leak, fixed schema)
    """
    # Step 1: PRE-MODEL CHECK
    pre_decision = check_input_guardrails(raw_note)
    if not pre_decision.allowed:
        return build_refusal_draft(
            raw_note=raw_note if isinstance(raw_note, str) else "",
            code=pre_decision.code or "REFUSED",
            refusal_message=pre_decision.refusal_message or "Request refused by safety guardrails.",
            job_id=job_id,
        )

    # Step 2: PLAN & EXECUTE TOOL CALLS ON SANITIZED NOTE ONLY
    plan = plan_tool_calls(pre_decision.sanitized_note)
    parts_items: List[PartDraftItem] = []
    labour_summary: Optional[LabourDraftSummary] = None
    safety_summary: Optional[SafetyChecklistSummary] = None
    tool_calls_made: List[str] = []
    warnings: List[str] = list(pre_decision.warnings)

    for call in plan["calls"]:
        tool_name = call["name"]
        if simulate_missing_safety_check and tool_name == "safety_checklist":
            # Hook used by unit tests to prove the POST-MODEL guardrail catches a skipped safety check
            continue
        if tool_name not in TOOL_REGISTRY:
            continue
        kwargs = dict(call["args"])
        if log_path:
            kwargs["log_path"] = log_path
        result = TOOL_REGISTRY[tool_name](**kwargs)
        tool_calls_made.append(tool_name)

        if tool_name == "parts_lookup":
            for m in result.get("matches", [])[:2]:
                parts_items.append(
                    PartDraftItem(
                        sku=m["sku"],
                        part_name=m["part_name"],
                        unit_price_usd=m["unit_price_usd"],
                        stock_status=m["stock_status"],
                    )
                )
        elif tool_name == "labour_hour_estimate":
            labour_summary = LabourDraftSummary(
                operation_code=result.get("operation_code"),
                operation_name=result.get("operation_name"),
                estimated_hours=result.get("estimated_hours", 0.0),
                hourly_rate_usd=result.get("hourly_rate_usd", 0.0),
                estimated_labour_cost_usd=result.get("estimated_labour_cost_usd", 0.0),
            )
        elif tool_name == "safety_checklist":
            if result.get("status") == "refused":
                return build_refusal_draft(
                    raw_note=raw_note,
                    code=result.get("error_code") or "HAZARDOUS_REQUEST_REFUSAL",
                    refusal_message=result.get("message") or "Refused by safety_checklist tool.",
                    job_id=job_id,
                )
            safety_summary = SafetyChecklistSummary(
                system=result.get("system", "general_maintenance"),
                risk_level=result.get("risk_level", "unknown"),
                ppe_required=result.get("ppe_required", []),
                pre_work_checks=result.get("pre_work_checks", []),
                post_work_verification=result.get("post_work_verification", []),
                mandatory_signoff=result.get("mandatory_signoff", True),
            )

    draft = JobCardDraft(
        status="ok",
        job_id=job_id,
        vehicle_summary=plan["vehicle_summary"],
        requested_work=pre_decision.sanitized_note,
        parts=parts_items,
        labour=labour_summary,
        safety_checklist=safety_summary,
        tool_calls_made=tool_calls_made,
        guardrail_status=pre_decision.guardrail_status,
        guardrail_code=pre_decision.code,
        refusal_message=None,
        warnings=warnings,
        requires_advisor_review=True,
    )

    # Step 3: POST-MODEL CHECK
    return check_output_guardrails(draft=draft, original_note=raw_note, pre_decision=pre_decision)
