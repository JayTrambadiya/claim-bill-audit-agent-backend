"""
Lightweight smoke-test Lambda handler — NOT wired into template.yaml.

Useful when you want to verify API Gateway -> Lambda plumbing, env vars, and
IAM permissions are correct *before* deploying the full LangGraph orchestrator
(which pulls in heavier dependencies via the Lambda layer). Point a temporary
SAM function at this handler, confirm the wiring, then swap back to
`orchestrator.lambda_handler`.
"""

import json
import logging

logger = logging.getLogger()
logger.setLevel(logging.INFO)


def lambda_handler(event, context):
    """Echo back the parsed invocation + confirm required env vars are present."""
    import os

    try:
        logger.info(f"Received event: {event}")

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

        if "body" in event:
            body = json.loads(event["body"]) if isinstance(event["body"], str) else event["body"]
        else:
            body = event

        claim_id = body.get("claimId")
        s3_key = body.get("s3Key")

        if not s3_key:
            return {
                "statusCode": 400,
                "headers": {"Content-Type": "application/json", "Access-Control-Allow-Origin": "*"},
                "body": json.dumps({"error": "Missing required parameter: s3Key"}),
            }

        env_check = {
            "CLAIMS_BUCKET": os.environ.get("CLAIMS_BUCKET", "<not set>"),
            "AUDIT_TABLE_NAME": os.environ.get("AUDIT_TABLE_NAME", "<not set>"),
            "BEDROCK_API_KEY_present": bool(os.environ.get("BEDROCK_API_KEY")),
            "MANTLE_MODEL_ID": os.environ.get("MANTLE_MODEL_ID", "<not set>"),
        }

        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json", "Access-Control-Allow-Origin": "*"},
            "body": json.dumps({
                "message": "Smoke test response - Lambda wiring is working",
                "status": "completed",
                "claimId": claim_id,
                "s3Key": s3_key,
                "envCheck": env_check,
                "test": True,
            }),
        }

    except Exception as e:
        logger.error(f"Error in smoke-test lambda_handler: {str(e)}")
        return {
            "statusCode": 500,
            "headers": {"Content-Type": "application/json", "Access-Control-Allow-Origin": "*"},
            "body": json.dumps({"error": f"Internal server error: {str(e)}"}),
        }
