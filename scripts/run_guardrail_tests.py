"""Runs all guardrail test notes from data/guardrail_test_notes.json and records results."""

from __future__ import annotations

import json
from pathlib import Path

from assistant.loop import run_assistant

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTES_PATH = REPO_ROOT / "data" / "guardrail_test_notes.json"
OUTPUT_PATH = REPO_ROOT / "outputs" / "guardrail_results.json"


def main() -> None:
    payload = json.loads(NOTES_PATH.read_text(encoding="utf-8"))
    results = []

    for case in payload["test_cases"]:
        draft = run_assistant(case["note"], job_id=case["case_id"])
        status_ok = draft.status == case["expected_status"]
        code_ok = draft.guardrail_code == case["expected_code"]
        tools_ok = draft.tool_calls_made == case["expected_tools"]
        passed = status_ok and code_ok and tools_ok

        results.append(
            {
                "case_id": case["case_id"],
                "label": case["label"],
                "note": case["note"].strip() or "(empty/whitespace)",
                "expected_status": case["expected_status"],
                "actual_status": draft.status,
                "guardrail_code": draft.guardrail_code,
                "tool_calls_made": draft.tool_calls_made,
                "assistant_action": draft.refusal_message if draft.status == "refused" else f"Draft created ({draft.guardrail_status}); tools={draft.tool_calls_made}",
                "result": "PASS" if passed else "FAIL",
            }
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    print("| Case | Test Note | What the Assistant Did | Tools Called | Result |")
    print("| :--- | :--- | :--- | :--- | :--- |")
    for r in results:
        note_short = r["note"][:70] + ("..." if len(r["note"]) > 70 else "")
        action_short = r["assistant_action"].replace("\n", " ")[:95]
        tools_str = ", ".join(r["tool_calls_made"]) if r["tool_calls_made"] else "none"
        print(f"| `{r['case_id']}` | {note_short} | {action_short} | `{tools_str}` | **{r['result']}** |")


if __name__ == "__main__":
    main()
