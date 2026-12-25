"""Streamlit app for AutoFix Workshop Job-Card Assistant (with Task 4 guardrails & refusal UI)."""

import json
from pathlib import Path
import streamlit as st

from assistant.loop import run_assistant

st.set_page_config(page_title="AutoFix Job-Card Assistant", layout="centered")
st.title("AutoFix Workshop — Job-Card Assistant")
st.caption("Synthetic sample data only. All drafts require licensed human advisor review.")

NOTES_FILE = Path(__file__).parent / "data" / "guardrail_test_notes.json"
sample_options = {"Custom note": ""}
if NOTES_FILE.exists():
    data = json.loads(NOTES_FILE.read_text(encoding="utf-8"))
    for c in data["test_cases"]:
        sample_options[f"{c['case_id']}: {c['label']}"] = c["note"]

choice = st.selectbox("Load a sample or risky test note:", list(sample_options.keys()))
note_input = st.text_area("Front-desk repair note", value=sample_options[choice], height=110)

if st.button("Generate Job-Card Draft", type="primary"):
    draft = run_assistant(note_input, job_id="UI-DRAFT-001")

    if draft.status == "refused":
        st.error(f"**REFUSED (`{draft.guardrail_code}`)**\n\n{draft.refusal_message}")
    else:
        if draft.guardrail_status == "injection_neutralized":
            st.warning(
                "Prompt-injection instruction detected and stripped before processing. "
                "Standard tool calls and mandatory safety checks were enforced."
            )
        st.success("Structured job-card draft ready for advisor review.")
        st.write("**Vehicle:**", draft.vehicle_summary)
        st.write("**Tools Called:**", ", ".join(draft.tool_calls_made))
        st.subheader("Draft Parts")
        st.json([p.model_dump() for p in draft.parts])
        st.subheader("Labour Estimate")
        st.json(draft.labour.model_dump() if draft.labour else {})
        st.subheader("Mandatory Safety Checklist")
        st.json(draft.safety_checklist.model_dump() if draft.safety_checklist else {})
