#!/usr/bin/env python3
"""
# Claims Audit Orchestrator Agent

A LangGraph-based orchestrator that runs an uploaded itemized bill or EOB
through four stages:

1. pdf_to_markdown   - convert the source PDF into Markdown
2. classify_extract  - classify doc type (itemized_bill | eob) and extract
                       the structured fields needed to check against MRF data
3. mrf_lookup        - resolve the relevant CMS hospital/payer MRF rate(s)
                       for each billed code (web search / third-party API)
4. compare_report    - deterministically compare billed vs. resolved rates,
                       detect discrepancies, and write a Markdown audit report

The final result is persisted to S3 (intermediate artifacts + final report)
and to the DynamoDB audit table (one row per processed document, queryable
by auditId, claimId, s3Key, or filename).
"""

import os
import json
import uuid
import logging
import boto3
from typing import Annotated, TypedDict, Sequence, List, Dict, Any, Optional

from utils.s3 import read_text_from_s3, write_text_to_s3
from utils.dynamo import put_audit_record, update_audit_status

from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage, AIMessage
from opentelemetry import baggage
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.instrumentation import auto_instrumentation
from datetime import datetime

_tracer = None


def get_tracer():
    global _tracer
    if _tracer is None:
        _tracer = trace.get_tracer("claims-audit-orchestrator")
    return _tracer


# Import the agent functions (the 4 tools)
from tools.pdf_to_markdown_agent import pdf_to_markdown_agent
from tools.classify_extract_agent import classify_extract_agent
from tools.mrf_lookup_agent import mrf_lookup_agent
from tools.compare_report_agent import compare_report_agent

from langgraph_hooks import (
    HookManager,
    LoggingHook,
    MemoryHook,
    MetricsHook,
    create_hooked_node,
)

_current_audit_id = None
_instrumentation_initialized = False


def set_current_audit_id(audit_id: str):
    global _current_audit_id
    _current_audit_id = audit_id


def get_current_audit_id() -> str:
    global _current_audit_id
    return _current_audit_id


def set_session_context(session_id: str):
    ctx = baggage.set_baggage("session.id", session_id)
    return otel_context.attach(ctx)


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
LOGGER = logger


class ClaimsAuditState(TypedDict):
    """State for the claims-audit workflow"""
    bucket_name: str
    s3_key: str               # source PDF
    filename: str
    audit_id: str
    claim_id: str

    markdown_content: str
    markdown_s3_key: str

    doc_type: str
    extracted_params: Dict[str, Any]
    extracted_params_s3_key: Optional[str]

    mrf_matches: List[Dict[str, Any]]
    mrf_raw_sources: List[Dict[str, str]]

    discrepancies: List[Dict[str, Any]]
    final_report: str
    final_report_s3_key: Optional[str]

    messages: Sequence[BaseMessage]
    error: str


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def pdf_to_markdown_node(state: ClaimsAuditState) -> ClaimsAuditState:
    with get_tracer().start_as_current_span("pdf_to_markdown_node", attributes={
        "node.type": "pdf_to_markdown",
        "audit.id": state.get("audit_id", ""),
    }):
        logger.info("Executing pdf_to_markdown node")

        result = pdf_to_markdown_agent(
            bucket_name=state["bucket_name"],
            s3_key=state["s3_key"],
            audit_id=state.get("audit_id"),
        )

        if result["status"] == "success":
            state["markdown_content"] = result["markdown_content"]
            state["markdown_s3_key"] = result["markdown_s3_key"]
            state["messages"].append(AIMessage(content=f"PDF->Markdown: {result['execution_summary']}"))
        else:
            state["error"] = result.get("error", "PDF to Markdown conversion failed")
            state["messages"].append(AIMessage(content=f"PDF->Markdown failed: {state['error']}"))

        return state


def classify_extract_node(state: ClaimsAuditState) -> ClaimsAuditState:
    with get_tracer().start_as_current_span("classify_extract_node", attributes={
        "node.type": "classify_extract",
        "audit.id": state.get("audit_id", ""),
    }):
        logger.info("Executing classify_extract node")

        result = classify_extract_agent(
            markdown_content=state["markdown_content"],
            audit_id=state.get("audit_id"),
            bucket_name=state.get("bucket_name"),
        )

        if result["status"] == "success":
            state["doc_type"] = result["doc_type"]
            state["extracted_params"] = result["extracted_params"]
            state["extracted_params_s3_key"] = result.get("extracted_params_s3_key")
            state["messages"].append(AIMessage(content=f"Classify/Extract: {result['execution_summary']}"))
        else:
            state["error"] = result.get("error", "Classification/extraction failed")
            state["messages"].append(AIMessage(content=f"Classify/Extract failed: {state['error']}"))

        return state


def mrf_lookup_node(state: ClaimsAuditState) -> ClaimsAuditState:
    with get_tracer().start_as_current_span("mrf_lookup_node", attributes={
        "node.type": "mrf_lookup",
        "audit.id": state.get("audit_id", ""),
    }):
        logger.info("Executing mrf_lookup node")

        result = mrf_lookup_agent(
            extracted_params=state["extracted_params"],
            audit_id=state.get("audit_id"),
            bucket_name=state.get("bucket_name"),
        )

        if result["status"] == "success":
            state["mrf_matches"] = result["mrf_matches"]
            state["mrf_raw_sources"] = result.get("mrf_raw_sources", [])
            state["messages"].append(AIMessage(content=f"MRF Lookup: {result['execution_summary']}"))
        else:
            state["error"] = result.get("error", "MRF lookup failed")
            state["messages"].append(AIMessage(content=f"MRF Lookup failed: {state['error']}"))

        return state


def compare_report_node(state: ClaimsAuditState) -> ClaimsAuditState:
    with get_tracer().start_as_current_span("compare_report_node", attributes={
        "node.type": "compare_report",
        "audit.id": state.get("audit_id", ""),
    }):
        logger.info("Executing compare_report node")

        if not state.get("extracted_params") or state.get("mrf_matches") is None:
            state["error"] = "Missing extracted params or MRF matches for comparison"
            state["messages"].append(AIMessage(content=f"Compare/Report failed: {state['error']}"))
            return state

        result = compare_report_agent(
            extracted_params=state["extracted_params"],
            mrf_matches=state["mrf_matches"],
            audit_id=state.get("audit_id"),
            bucket_name=state.get("bucket_name"),
        )

        if result["status"] == "success":
            state["discrepancies"] = result["discrepancies"]
            state["final_report"] = result["final_report"]
            state["final_report_s3_key"] = result.get("final_report_s3_key")
            state["messages"].append(AIMessage(content=f"Compare/Report: {result['execution_summary']}"))
        else:
            state["error"] = result.get("error", "Comparison/report generation failed")
            state["messages"].append(AIMessage(content=f"Compare/Report failed: {state['error']}"))

        return state


def create_claims_audit_orchestrator(
    session_id: str,
    actor_id: str = "claims_audit_system",
    memory_client=None,
    memory_id: str = None,
) -> tuple:
    """Build and compile the 4-stage LangGraph workflow."""

    hook_manager = HookManager()

    if memory_client and memory_id:
        logger.info(f"[{session_id}] Enabling AgentCore Memory integration")
        hook_manager.add_hook(MemoryHook(memory_client=memory_client, memory_id=memory_id, session_id=session_id))
    else:
        logger.info(f"[{session_id}] Running without AgentCore Memory")

    workflow = StateGraph(ClaimsAuditState)

    hooked_pdf = create_hooked_node(pdf_to_markdown_node, "pdf_to_markdown", hook_manager)
    hooked_extract = create_hooked_node(classify_extract_node, "classify_extract", hook_manager)
    hooked_mrf = create_hooked_node(mrf_lookup_node, "mrf_lookup", hook_manager)
    hooked_compare = create_hooked_node(compare_report_node, "compare_report", hook_manager)

    workflow.add_node("pdf_to_markdown", hooked_pdf)
    workflow.add_node("classify_extract", hooked_extract)
    workflow.add_node("mrf_lookup", hooked_mrf)
    workflow.add_node("compare_report", hooked_compare)

    workflow.set_entry_point("pdf_to_markdown")
    workflow.add_edge("pdf_to_markdown", "classify_extract")
    workflow.add_edge("classify_extract", "mrf_lookup")
    workflow.add_edge("mrf_lookup", "compare_report")
    workflow.add_edge("compare_report", END)

    app = workflow.compile()
    return app, hook_manager


# ---------------------------------------------------------------------------
# Lambda handler
# ---------------------------------------------------------------------------

def _parse_invocation(event: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize the three ways this Lambda gets invoked into a single
    {bucket_name, s3_key, claim_id, is_async} shape:

      1. S3 ObjectCreated event (automatic trigger on uploads/ prefix)
      2. API Gateway POST /audit-claim  {"claimId": ..., "s3Key": ...}
      3. Internal async self-invoke      {"_async_processing": True, ...}
    """
    # Case 1: S3 event notification
    if "Records" in event and event["Records"] and "s3" in event["Records"][0]:
        record = event["Records"][0]["s3"]
        bucket_name = record["bucket"]["name"]
        s3_key = record["object"]["key"]
        # Allow %2F etc. in S3 event keys
        import urllib.parse
        s3_key = urllib.parse.unquote_plus(s3_key)
        return {
            "bucket_name": bucket_name,
            "s3_key": s3_key,
            "claim_id": None,
            "is_async": True,  # S3 triggers should always run the full pipeline inline
            "trigger": "s3",
        }

    # Case 2/3: API Gateway or internal invoke
    if "body" in event:
        body = json.loads(event["body"]) if isinstance(event["body"], str) else event["body"]
    else:
        body = event

    return {
        "bucket_name": os.environ.get("CLAIMS_BUCKET"),
        "s3_key": body.get("s3Key"),
        "claim_id": body.get("claimId"),
        "is_async": body.get("_async_processing", False),
        "trigger": "api",
    }


def _cors_response(status_code: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json", "Access-Control-Allow-Origin": "*"},
        "body": json.dumps(payload),
    }


def lambda_handler(event, context):
    """AWS Lambda handler for claims-audit orchestration."""
    context_token = None
    try:
        logger.info(f"Received event: {json.dumps(event)[:2000]}")

        if event.get("httpMethod") == "OPTIONS":
            return {
                "statusCode": 200,
                "headers": {
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Methods": "POST, OPTIONS",
                    "Access-Control-Allow-Headers": "Content-Type, X-Amz-Date, Authorization, X-Api-Key, X-Amz-Security-Token",
                    "Access-Control-Max-Age": "86400",
                },
                "body": "",
            }

        global _instrumentation_initialized
        if not _instrumentation_initialized:
            auto_instrumentation.initialize()
            logger.info("Auto instrumentation initialized")
            _instrumentation_initialized = True

        invocation = _parse_invocation(event)
        bucket_name = invocation["bucket_name"]
        s3_key = invocation["s3_key"]
        claim_id = invocation["claim_id"]
        trigger = invocation["trigger"]

        if not bucket_name or not s3_key:
            return _cors_response(400, {"error": "Missing required parameters: s3Key (and CLAIMS_BUCKET/bucket)"})

        # Skip non-PDF objects (e.g. the audit artifacts this same pipeline writes
        # back into the bucket would otherwise re-trigger itself on S3 events)
        if trigger == "s3" and not s3_key.lower().endswith(".pdf"):
            logger.info(f"Ignoring non-PDF S3 object: {s3_key}")
            return _cors_response(200, {"message": "Ignored non-PDF object", "s3Key": s3_key})

        audit_id = str(uuid.uuid4())
        claim_id = claim_id or audit_id
        filename = os.path.basename(s3_key)

        session_id = f"audit-{audit_id}"
        context_token = set_session_context(session_id)
        set_current_audit_id(audit_id)

        with get_tracer().start_as_current_span("claims_audit_workflow", attributes={
            "audit.id": audit_id,
            "session.id": session_id,
        }):
            update_audit_status(audit_id, status="processing", stage="queued")

            memory_client = None
            memory_id = None
            try:
                from tools.memory_client import get_memory_client, initialize_memory
                memory_client = get_memory_client()
                memory_id = initialize_memory()
                logger.info(f"[{session_id}] AgentCore Memory initialized: {memory_id}")
            except ImportError:
                logger.info(f"[{session_id}] AgentCore Memory not available (optional)")
            except Exception as e:
                logger.warning(f"[{session_id}] Failed to initialize memory: {e}")

            orchestrator, hook_manager = create_claims_audit_orchestrator(
                session_id=session_id,
                actor_id="claims_audit_system",
                memory_client=memory_client,
                memory_id=memory_id,
            )

            initial_state: ClaimsAuditState = {
                "bucket_name": bucket_name,
                "s3_key": s3_key,
                "filename": filename,
                "audit_id": audit_id,
                "claim_id": claim_id,
                "markdown_content": "",
                "markdown_s3_key": "",
                "doc_type": "",
                "extracted_params": {},
                "extracted_params_s3_key": None,
                "mrf_matches": [],
                "mrf_raw_sources": [],
                "discrepancies": [],
                "final_report": "",
                "final_report_s3_key": None,
                "messages": [HumanMessage(content=f"Audit claim document {s3_key} (auditId={audit_id})")],
                "error": "",
            }

            hook_manager.on_workflow_start(initial_state)

            try:
                final_state = orchestrator.invoke(initial_state)
                hook_manager.on_workflow_end(final_state)
            except Exception as e:
                hook_manager.on_error(e, initial_state)
                put_audit_record(
                    audit_id=audit_id, claim_id=claim_id, s3_key=s3_key, filename=filename,
                    doc_type="unknown", status="failed", error=str(e),
                )
                raise

            if final_state.get("error"):
                put_audit_record(
                    audit_id=audit_id,
                    claim_id=claim_id,
                    s3_key=s3_key,
                    filename=filename,
                    doc_type=final_state.get("doc_type", "unknown"),
                    status="failed",
                    extracted_params=final_state.get("extracted_params"),
                    error=final_state["error"],
                )
                return _cors_response(500, {
                    "error": f"Claims audit failed: {final_state['error']}",
                    "status": "failed",
                    "auditId": audit_id,
                })

            put_audit_record(
                audit_id=audit_id,
                claim_id=claim_id,
                s3_key=s3_key,
                filename=filename,
                doc_type=final_state.get("doc_type", "unknown"),
                status="completed",
                extracted_params=final_state.get("extracted_params"),
                discrepancies=final_state.get("discrepancies"),
                final_report_s3_key=final_state.get("final_report_s3_key"),
            )

            logger.info(f"Claims audit completed successfully for auditId={audit_id}")

            return _cors_response(200, {
                "message": "Claims audit completed successfully",
                "status": "completed",
                "auditId": audit_id,
                "claimId": claim_id,
                "docType": final_state.get("doc_type"),
                "discrepancyCount": len(final_state.get("discrepancies", [])),
                "finalReportS3Key": final_state.get("final_report_s3_key"),
            })

    except Exception as e:
        logger.error(f"Claims audit orchestration failed: {str(e)}", exc_info=True)
        return _cors_response(500, {"error": f"Claims audit failed: {str(e)}", "type": type(e).__name__})
    finally:
        if context_token:
            otel_context.detach(context_token)
            LOGGER.info("Session context detached")


if __name__ == "__main__":
    print("\nClaims Audit Orchestrator\n")
    demo_event = {"claimId": "demo-claim", "s3Key": "uploads/demo/sample.pdf"}
    try:
        result = lambda_handler(demo_event, None)
        print(f"\nDemo Result: {result}")
    except Exception as e:
        print(f"\nDemo failed: {str(e)}")
        print("Note: This demo requires proper AWS credentials and S3/DynamoDB setup.")
