"""
DynamoDB helpers for the claims-audit-results table.

Table layout (see template.yaml -> AuditTable):
  PK: auditId
  GSIs: ClaimIdIndex (claimId+createdAt), S3KeyIndex (s3Key), FilenameIndex (filename+createdAt)
"""

import os
import logging
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Dict, Optional

import boto3

logger = logging.getLogger(__name__)

_DDB = None


def _table():
    global _DDB
    if _DDB is None:
        region = os.getenv("AWS_REGION", "ap-south-1")
        table_name = os.environ.get("AUDIT_TABLE_NAME", "claims-audit-results")
        _DDB = boto3.resource("dynamodb", region_name=region).Table(table_name)
    return _DDB


def _to_dynamo_safe(value: Any) -> Any:
    """Recursively convert floats to Decimal (DynamoDB requirement)."""
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, dict):
        return {k: _to_dynamo_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_dynamo_safe(v) for v in value]
    return value


def put_audit_record(
    audit_id: str,
    claim_id: str,
    s3_key: str,
    filename: str,
    doc_type: str,
    status: str,
    extracted_params: Optional[Dict[str, Any]] = None,
    discrepancies: Optional[list] = None,
    final_report_s3_key: Optional[str] = None,
    error: Optional[str] = None,
    created_by: str = "system",
) -> Dict[str, Any]:
    """
    Create (or fully overwrite) an audit record. Used at the end of a successful
    or failed orchestration run.
    """
    now = datetime.now(timezone.utc).isoformat()

    item = {
        "auditId": audit_id,
        "claimId": claim_id or audit_id,
        "s3Key": s3_key,
        "filename": filename,
        "docType": doc_type,
        "status": status,  # "completed" | "failed" | "processing"
        "extractedParams": _to_dynamo_safe(extracted_params or {}),
        "discrepancies": _to_dynamo_safe(discrepancies or []),
        "discrepancyCount": len(discrepancies or []),
        "finalReportS3Key": final_report_s3_key,
        "error": error,
        "createdAt": now,
        "updatedAt": now,
        "createdBy": created_by,
        "updatedBy": created_by,
    }

    try:
        _table().put_item(Item=item)
        logger.info(f"Audit record written: {audit_id} (status={status})")
    except Exception as e:
        logger.error(f"Failed to write audit record {audit_id}: {e}")
        raise

    return item


def update_audit_status(audit_id: str, status: str, stage: str = None, updated_by: str = "system") -> None:
    """Lightweight status update, used mid-pipeline so the frontend can poll progress."""
    now = datetime.now(timezone.utc).isoformat()
    update_expr = "SET #status = :status, updatedAt = :updatedAt, updatedBy = :updatedBy"
    expr_values = {":status": status, ":updatedAt": now, ":updatedBy": updated_by}

    if stage:
        update_expr += ", stage = :stage"
        expr_values[":stage"] = stage

    try:
        _table().update_item(
            Key={"auditId": audit_id},
            UpdateExpression=update_expr,
            ExpressionAttributeNames={"#status": "status"},
            ExpressionAttributeValues=expr_values,
        )
    except Exception as e:
        logger.warning(f"Failed to update audit status for {audit_id}: {e}")


def get_audit_by_id(audit_id: str) -> Optional[Dict[str, Any]]:
    try:
        response = _table().get_item(Key={"auditId": audit_id})
        return response.get("Item")
    except Exception as e:
        logger.error(f"Failed to get audit {audit_id}: {e}")
        raise
