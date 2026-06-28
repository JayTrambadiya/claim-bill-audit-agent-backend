"""
Shared LLM factory for Bedrock Mantle (OpenAI-compatible) models.

Qwen3-Coder-480B and other open-weight Bedrock models are served through
the Mantle endpoint, not the classic bedrock-runtime InvokeModel/Converse
APIs. This wraps langchain_openai.ChatOpenAI pointed at Mantle so the
rest of the codebase (agents, LangGraph nodes) doesn't need to change
how it calls .invoke(messages).
"""

import os
import logging
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

# Default Mantle model id (OpenAI-style listing differs slightly from
# the bedrock-runtime model id — check the Bedrock Mantle model catalog
# if you swap models).
DEFAULT_MANTLE_MODEL = "qwen.qwen3-coder-480b-a35b-instruct"


def get_mantle_model(
        model_id: str = None,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        region: str = None,
):
    """
    Create a ChatOpenAI client pointed at the AWS Bedrock Mantle endpoint.

    Auth: requires BEDROCK_API_KEY (or AWS_BEARER_TOKEN_BEDROCK) env var,
    generated from the Bedrock console -> bedrock-mantle/api-keys page,
    or via the aws_bedrock_token_generator package for short-lived tokens.
    """
    region = region or os.getenv("AWS_REGION", "ap-south-1")
    model_id = model_id or os.getenv("MANTLE_MODEL_ID", DEFAULT_MANTLE_MODEL)

    api_key = os.getenv("BEDROCK_API_KEY") or os.getenv("AWS_BEARER_TOKEN_BEDROCK")
    if not api_key:
        raise RuntimeError(
            "No Bedrock Mantle API key found. Set BEDROCK_API_KEY or "
            "AWS_BEARER_TOKEN_BEDROCK in the Lambda environment."
        )

    base_url = f"https://bedrock-mantle.{region}.api.aws/v1"

    logger.info(f"Creating Mantle chat model: {model_id} @ {base_url}")

    return ChatOpenAI(
        model=model_id,
        base_url=base_url,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )