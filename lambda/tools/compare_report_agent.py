"""
Tool 4: Compare + Report.

Deterministic comparison logic (no LLM needed for the math) detects:
  - overbilling: billed_amount > matched MRF rate for that code
  - duplicate line items: same code + units + date billed more than once
  - missing/unresolved codes: no MRF rate could be matched
Then the LLM is used only to write a human-readable summary report from the
already-computed discrepancy list (LLM never invents the numbers itself).
"""

import json
import logging
from collections import Counter
from typing import Any, Dict, List

from utils.llm import get_mantle_model
from utils.s3 import write_text_to_s3

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# How far billed can exceed the matched rate before flagging (accounts for
# minor rounding/currency differences in scraped MRF snippets).
OVERBILL_TOLERANCE_PCT = 0.02


def _detect_discrepancies(line_items: List[Dict[str, Any]], mrf_matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    discrepancies = []
    rate_by_code = {m["code"]: m for m in mrf_matches if m.get("code")}

    # 1) Overbilling vs matched MRF rate
    for li in line_items:
        code = li.get("code")
        billed = li.get("billed_amount")
        match = rate_by_code.get(code)

        if match is None or match.get("matched_rate") is None:
            discrepancies.append({
                "type": "unresolved_code",
                "code": code,
                "severity": "info",
                "description": f"No MRF rate could be resolved for code {code}; unable to verify pricing.",
                "billed_amount": billed,
                "mrf_rate": None,
            })
            continue

        mrf_rate = match["matched_rate"]
        if billed is not None and mrf_rate is not None:
            threshold = mrf_rate * (1 + OVERBILL_TOLERANCE_PCT)
            if billed > threshold:
                overage = round(billed - mrf_rate, 2)
                overage_pct = round((billed - mrf_rate) / mrf_rate * 100, 1) if mrf_rate else None
                discrepancies.append({
                    "type": "overbilling",
                    "code": code,
                    "severity": "high" if overage_pct and overage_pct > 50 else "medium",
                    "description": (
                        f"Billed ${billed} exceeds {match.get('rate_type', 'matched')} MRF rate "
                        f"of ${mrf_rate} for code {code} (+{overage_pct}%)."
                    ),
                    "billed_amount": billed,
                    "mrf_rate": mrf_rate,
                    "overage_amount": overage,
                    "overage_pct": overage_pct,
                    "mrf_confidence": match.get("confidence"),
                    "mrf_source_url": match.get("source_url"),
                    "mrf_source_date": match.get("source_date"),
                    "days_from_date_of_service": match.get("days_from_date_of_service"),
                })

    # 2) Duplicate line items: identical code + units + billed amount appearing more than once
    seen = Counter(
        (li.get("code"), li.get("units"), li.get("billed_amount"))
        for li in line_items if li.get("code")
    )
    for (code, units, billed), count in seen.items():
        if count > 1:
            discrepancies.append({
                "type": "duplicate_line_item",
                "code": code,
                "severity": "medium",
                "description": (
                    f"Code {code} (units={units}, billed=${billed}) appears {count} times "
                    f"on this document — possible duplicate billing."
                ),
                "occurrences": count,
            })

    return discrepancies


def _write_report_with_llm(
    extracted_params: Dict[str, Any],
    discrepancies: List[Dict[str, Any]],
) -> str:
    try:
        model = get_mantle_model(temperature=0.2, max_tokens=2000)
    except Exception as e:
        logger.warning(f"LLM unavailable for report writing, falling back to plain summary: {str(e)}")
        return _fallback_report(extracted_params, discrepancies)

    system_prompt = (
        "You are writing a concise audit report for a non-technical reviewer (a patient "
        "or billing advocate). You are given an already-computed list of discrepancies — "
        "do not recalculate or invent any numbers, just explain what was found and why it "
        "matters, in plain language, grouped by severity."
    )
    user_prompt = f"""Document context: {json.dumps({
        'provider': extracted_params.get('provider'),
        'payer': extracted_params.get('payer'),
        'date_of_service': extracted_params.get('date_of_service'),
    })}

Discrepancies found (JSON, already computed — do not change numbers):
{json.dumps(discrepancies, indent=2)}

Write a Markdown report with sections: "## Summary", "## Findings" (grouped by severity:
high, medium, info), and "## Recommended Next Steps". If discrepancies is empty, say so
clearly and note the bill appears consistent with available MRF data."""

    try:
        response = model.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ])
        return response.content if hasattr(response, "content") else str(response)
    except Exception as e:
        logger.warning(f"LLM report generation failed, falling back to plain summary: {str(e)}")
        return _fallback_report(extracted_params, discrepancies)


def _fallback_report(extracted_params: Dict[str, Any], discrepancies: List[Dict[str, Any]]) -> str:
    lines = ["## Summary", ""]
    if not discrepancies:
        lines.append("No discrepancies were detected against the resolved MRF data.")
    else:
        lines.append(f"{len(discrepancies)} potential issue(s) found.")
        lines.append("")
        lines.append("## Findings")
        for d in discrepancies:
            lines.append(f"- **[{d.get('severity', 'info').upper()}]** {d.get('description')}")
    return "\n".join(lines)


def compare_report_agent(
    extracted_params: Dict[str, Any],
    mrf_matches: List[Dict[str, Any]],
    audit_id: str = None,
    bucket_name: str = None,
) -> Dict[str, Any]:
    """
    Compare billed line items against resolved MRF rates, detect discrepancies,
    and produce a final Markdown audit report.

    Returns:
        {
            "status": "success" | "error",
            "execution_summary": str,
            "discrepancies": [ {...} ],
            "final_report": str,           # markdown
            "final_report_s3_key": str,
            "error": str  # only present if status == "error"
        }
    """
    try:
        logger.info("=" * 80)
        logger.info("COMPARE + REPORT AGENT INVOKED")
        logger.info("=" * 80)

        line_items = extracted_params.get("line_items", [])
        if not line_items:
            return {
                "status": "error",
                "error": "No billed line items available to compare",
                "execution_summary": "Failed: no line items to compare",
            }

        discrepancies = _detect_discrepancies(line_items, mrf_matches)
        logger.info(f"Detected {len(discrepancies)} discrepancy record(s)")

        final_report = _write_report_with_llm(extracted_params, discrepancies)

        final_report_s3_key = None
        if bucket_name and audit_id:
            final_report_s3_key = f"audits/{audit_id}/final_report.md"
            try:
                write_text_to_s3(
                    bucket_name=bucket_name,
                    key=final_report_s3_key,
                    text_content=final_report,
                    content_type="text/markdown",
                )
            except Exception as e:
                logger.warning(f"Failed to persist final_report.md: {str(e)}")

        high_severity = sum(1 for d in discrepancies if d.get("severity") == "high")
        return {
            "status": "success",
            "execution_summary": (
                f"Comparison complete: {len(discrepancies)} discrepancy record(s), "
                f"{high_severity} high-severity"
            ),
            "discrepancies": discrepancies,
            "final_report": final_report,
            "final_report_s3_key": final_report_s3_key,
        }

    except Exception as e:
        logger.error(f"Unexpected error in compare_report_agent: {str(e)}", exc_info=True)
        return {
            "status": "error",
            "error": f"compare_report_agent failed: {str(e)}",
            "execution_summary": f"Unexpected error during comparison/reporting: {str(e)}",
        }
