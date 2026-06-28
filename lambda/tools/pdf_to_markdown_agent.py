"""
Tool 1: PDF -> Markdown conversion.

Pulls the raw itemized-bill/EOB PDF from S3, extracts text + table structure,
and writes a Markdown version back to S3 for the downstream classify/extract
node to work from. Markdown (not raw text) preserves table rows for CPT/charge
columns much better than plain extracted text.
"""

import os
import logging
from io import BytesIO
from typing import Any, Dict

import pdfplumber

from utils.s3 import read_bytes_from_s3, write_text_to_s3

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def _table_to_markdown(table: list) -> str:
    """Render a pdfplumber-extracted table (list of rows) as a Markdown table."""
    if not table or not table[0]:
        return ""
    rows = [[(cell or "").strip().replace("\n", " ") for cell in row] for row in table]
    header, body = rows[0], rows[1:]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for row in body:
        # pad/truncate row to header width to keep the markdown table valid
        row = (row + [""] * len(header))[: len(header)]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def pdf_to_markdown_agent(
    bucket_name: str,
    s3_key: str,
    audit_id: str = None,
) -> Dict[str, Any]:
    """
    Convert a PDF object in S3 to Markdown and persist the result.

    Args:
        bucket_name: S3 bucket holding the uploaded PDF
        s3_key: key of the source PDF (e.g. "uploads/<auditId>/source.pdf")
        audit_id: optional audit id, used to namespace the output key

    Returns:
        {
            "status": "success" | "error",
            "execution_summary": str,
            "markdown_content": str,
            "markdown_s3_key": str,
            "page_count": int,
            "error": str  # only present if status == "error"
        }
    """
    try:
        logger.info("=" * 80)
        logger.info("PDF -> MARKDOWN AGENT INVOKED")
        logger.info(f"Source: s3://{bucket_name}/{s3_key}")
        logger.info("=" * 80)

        pdf_bytes = read_bytes_from_s3(bucket_name, s3_key)
        if pdf_bytes is None:
            return {
                "status": "error",
                "error": f"Source PDF not found at s3://{bucket_name}/{s3_key}",
                "execution_summary": "Failed: source PDF missing in S3",
            }

        markdown_parts = []
        page_count = 0

        try:
            with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
                page_count = len(pdf.pages)
                for i, page in enumerate(pdf.pages, start=1):
                    markdown_parts.append(f"## Page {i}\n")

                    text = page.extract_text() or ""
                    if text.strip():
                        markdown_parts.append(text.strip() + "\n")

                    tables = page.extract_tables()
                    for t_idx, table in enumerate(tables, start=1):
                        md_table = _table_to_markdown(table)
                        if md_table:
                            markdown_parts.append(f"\n**Table {t_idx} (page {i})**\n\n{md_table}\n")

        except Exception as e:
            logger.error(f"pdfplumber extraction failed: {str(e)}")
            return {
                "status": "error",
                "error": f"PDF extraction failed: {str(e)}",
                "execution_summary": "Failed to extract content from PDF",
            }

        markdown_content = "\n".join(markdown_parts).strip()

        if not markdown_content:
            return {
                "status": "error",
                "error": "PDF produced no extractable text (likely a scanned/image-only PDF; OCR not yet wired up)",
                "execution_summary": "Failed: no extractable text found in PDF",
            }

        namespace = audit_id or os.path.splitext(os.path.basename(s3_key))[0]
        markdown_s3_key = f"audits/{namespace}/source.md"

        write_text_to_s3(
            bucket_name=bucket_name,
            key=markdown_s3_key,
            text_content=markdown_content,
            content_type="text/markdown",
        )

        logger.info(f"Converted {page_count} page(s) -> {len(markdown_content)} chars -> {markdown_s3_key}")

        return {
            "status": "success",
            "execution_summary": f"Converted {page_count}-page PDF to Markdown ({len(markdown_content)} chars)",
            "markdown_content": markdown_content,
            "markdown_s3_key": markdown_s3_key,
            "page_count": page_count,
        }

    except Exception as e:
        logger.error(f"Unexpected error in pdf_to_markdown_agent: {str(e)}", exc_info=True)
        return {
            "status": "error",
            "error": f"pdf_to_markdown_agent failed: {str(e)}",
            "execution_summary": f"Unexpected error during PDF conversion: {str(e)}",
        }
