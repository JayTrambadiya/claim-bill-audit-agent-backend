"""
Tool 2: Classify the document (itemized bill vs EOB) and extract the
"strong params" needed to look up and compare against MRF files:
  - billing codes (CPT/HCPCS + modifiers), units, charges
  - NPI (billing + rendering), place of service
  - date of service, payer/plan, in/out-of-network status
  - for EOBs: allowed amount, plan paid, patient responsibility, CARC/RARC codes
"""

import json
import logging
from typing import Any, Dict

from utils.llm import get_mantle_model
from utils.s3 import write_text_to_s3

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

EXTRACTION_SCHEMA_HINT = """
Return ONLY a single JSON object (no markdown fences, no prose) matching this shape:

{
  "doc_type": "itemized_bill" | "eob" | "unknown",
  "provider": {
    "name": string | null,
    "billing_npi": string | null,      // Exactly 10 digits. Facility/Group Type 2 NPI.
    "rendering_npi": string | null,     // Exactly 10 digits. Individual Practitioner Type 1 NPI.
    "tax_id": string | null,           // EIN, format NN-NNNNNNN if shown — this is the
                                        // key CMS hospital MRF filenames are keyed on
                                         // Federal Tax ID / EIN (format: NN-NNNNNNN). Main Billing Entity EIN.
                                         
    "state": string | null             // 2-letter US state code (e.g. "PA"), from the
                                        // provider/facility address — required by Serif
                                        // Health's rates API as the "region" parameter
  },
  "payer": {
    "name": string | null,              // Clean entity name (e.g., "Aetna", "Cigna", "UnitedHealthcare")
    "plan_id": string | null,           // Group Number, Policy ID, or explicit Plan ID listed on document
    "plan_name": string | null,        // e.g. "PPO Choice Plus" — payer TiC filenames are
                                        // keyed on payer + plan NAME, not just plan_id
    "network_status": "in_network" | "out_of_network" | "unknown"
  },
  "patient": {
    "claim_id": string | null,
    "account_number": string | null
  },
  "date_of_service": string | null,    // STRICT format: "YYYY-MM-DD". If only a month/year
                                        // is shown, use the first of that month. This date
                                        // is used to pick the correct MRF file VERSION
                                        // (hospital files: annual; payer TiC files: monthly) —
                                        // get this right even if other fields are uncertain.
  "place_of_service_code": string | null,   // 2-digit CMS POS code string (e.g., "11", "22", "23").
  "line_items": [
    {
      "code": string,                 // CPT/HCPCS/revenue code, 5-char CPT/HCPCS OR 3-4 digit Revenue Code.
      "modifiers": [string],          // 2-character alpha-numeric billing modifiers (e.g., "25", "TC", "50")
      "description": string | null,
      "units": number,
      "billed_amount": number | null,
      "allowed_amount": number | null,
      "plan_paid_amount": number | null,
      "patient_responsibility": number | null,
      "carc_codes": [string],       // Adjustment Codes. Include standard prefix if visible (e.g., "CO-45", "PR-1")
      "rarc_codes": [string]        // Remittance Remark Codes (e.g., "N522", "M115")
    }   
  ],
  "notes": string | null
}

Rules:
- Strictly output raw valid JSON. Do not invent values; use null, [], or 0 if information is missing.
- For "provider.billing_npi" and "rendering_npi": Must be exactly 10 numeric digits. If only one primary NPI exists in the document header context, capture it as "billing_npi".
- For "provider.tax_id": Normalize strictly to "NN-NNNNNNN". Strip any appended text labels.
- For "provider.state": Extract the 2-letter address code belonging to the BILLING PROVIDER/Hospital system address block. Never use the patient's home state.

- For "payer.network_status": Convert unstructured textual document indicators using this explicit crosswalk mapping:
  - "In Network", "In-Network Tier 1", "Network Savings Applied", "PPO Participating" -> "in_network"
  - "Out of Network", "Non-Participating", "OON", "Out-of-Network MultiPlan" -> "out_of_network"
  - If text is ambiguous or completely missing -> "unknown"

- For "place_of_service_code": Convert explicit text descriptions or shortcodes into their 2-digit CMS numeric values:
  - "Office" / "OFC" -> "11"
  - "On-Campus Outpatient Hospital" / "Outpatient Hospital" / "OPD" -> "22"
  - "Off-Campus Outpatient Hospital" -> "19"
  - "Emergency Room" / "ER" / "ED" / "Emergency Dept" -> "23"
  - "Inpatient Hospital" / "IP" / "Inpatient" -> "21"
  - "Ambulatory Surgical Center" / "ASC" -> "24"
  - "Urgent Care" / "UC" -> "20"
  If a clean 2-digit number is explicitly written inside a POS indicator box, keep it as a 2-character string (pad with a leading zero if single digit, e.g., "02").

- For "line_items[].code": Do not strip leading zeros. If a revenue code is listed as "250" or "450", pad it to 4 characters: "0250" or "0450". Ensure "code_type" matches accurately.
- Extract every distinct billing row explicitly. Do not squash or collapse duplicate procedure codes if they are broken out as separate items.
"""


def classify_extract_agent(
        markdown_content: str,
        audit_id: str = None,
        bucket_name: str = None,
) -> Dict[str, Any]:
    """
    Classify a markdown-converted bill/EOB and extract structured comparison fields.

    Returns:
        {
            "status": "success" | "error",
            "execution_summary": str,
            "doc_type": "itemized_bill" | "eob" | "unknown",
            "extracted_params": dict,   # the parsed JSON object described above
            "extracted_params_s3_key": str,
            "error": str  # only present if status == "error"
        }
    """
    try:
        logger.info("=" * 80)
        logger.info("CLASSIFY + EXTRACT AGENT INVOKED")
        logger.info("=" * 80)

        if not markdown_content or not markdown_content.strip():
            return {
                "status": "error",
                "error": "No markdown content provided to classify/extract",
                "execution_summary": "Failed: empty input document",
            }

        try:
            model = get_mantle_model(temperature=0.0, max_tokens=4096)
        except Exception as e:
            logger.error(f"Failed to create Mantle model: {str(e)}")
            return {
                "status": "error",
                "error": f"Failed to initialize LLM: {str(e)}",
                "execution_summary": "Failed to initialize AI model for classification/extraction",
            }

        system_prompt = (
                "You are a meticulous medical billing data-extraction assistant. "
                "You read itemized hospital/provider bills and insurance Explanation of "
                "Benefits (EOB) documents and convert them into precise structured JSON "
                "for downstream comparison against CMS price-transparency MRF files. "
                "You never fabricate values. " + EXTRACTION_SCHEMA_HINT
        )

        # Markdown documents can be long; keep the comparison-relevant excerpt
        # within a safe context budget for the extraction call.
        doc_excerpt = markdown_content[:18000]

        user_prompt = f"""Classify and extract structured data from the following document:

<document>
{doc_excerpt}
</document>

Return only the JSON object."""

        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            response = model.invoke(messages)
            response_text = response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            logger.error(f"LLM invocation failed: {str(e)}")
            return {
                "status": "error",
                "error": f"Classification/extraction LLM call failed: {str(e)}",
                "execution_summary": f"Failed to extract structured data: {str(e)}",
            }

        cleaned = response_text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()

        try:
            extracted_params = json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.error(f"Model did not return valid JSON: {str(e)}\nRaw: {response_text[:500]}")
            return {
                "status": "error",
                "error": f"Model returned non-JSON output: {str(e)}",
                "execution_summary": "Failed to parse structured extraction output",
            }

        doc_type = extracted_params.get("doc_type", "unknown")
        line_item_count = len(extracted_params.get("line_items", []))
        logger.info(f"Classified as '{doc_type}' with {line_item_count} line item(s)")

        extracted_params_s3_key = None
        if bucket_name and audit_id:
            extracted_params_s3_key = f"audits/{audit_id}/extracted_params.json"
            try:
                write_text_to_s3(
                    bucket_name=bucket_name,
                    key=extracted_params_s3_key,
                    text_content=json.dumps(extracted_params, indent=2),
                    content_type="application/json",
                )
            except Exception as e:
                # Non-fatal: extraction succeeded even if the audit-trail copy failed to save
                logger.warning(f"Failed to persist extracted_params.json: {str(e)}")

        return {
            "status": "success",
            "execution_summary": f"Classified as {doc_type} with {line_item_count} line item(s) extracted",
            "doc_type": doc_type,
            "extracted_params": extracted_params,
            "extracted_params_s3_key": extracted_params_s3_key,
        }

    except Exception as e:
        logger.error(f"Unexpected error in classify_extract_agent: {str(e)}", exc_info=True)
        return {
            "status": "error",
            "error": f"classify_extract_agent failed: {str(e)}",
            "execution_summary": f"Unexpected error during classification/extraction: {str(e)}",
        }