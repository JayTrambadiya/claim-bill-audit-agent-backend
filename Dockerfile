# Build context: repo root
# This image packages the LangGraph orchestrator for deployment as either a
# container-image Lambda OR (with a small entrypoint swap) Bedrock AgentCore
# Runtime — see README.md "Deploying to AgentCore Runtime" for the latter.
FROM public.ecr.aws/lambda/python:3.12

# Dependencies live in lambda/layer/requirements.txt (shared with the SAM layer)
COPY lambda/layer/requirements.txt ${LAMBDA_TASK_ROOT}/requirements.txt
RUN pip install -r ${LAMBDA_TASK_ROOT}/requirements.txt --target ${LAMBDA_TASK_ROOT}

# Copy function code and tools (paths are relative to lambda/, not repo root)
COPY lambda/orchestrator.py ${LAMBDA_TASK_ROOT}
COPY lambda/langgraph_hooks.py ${LAMBDA_TASK_ROOT}
COPY lambda/tools/ ${LAMBDA_TASK_ROOT}/tools/
COPY lambda/utils/ ${LAMBDA_TASK_ROOT}/utils/

CMD ["orchestrator.lambda_handler"]
