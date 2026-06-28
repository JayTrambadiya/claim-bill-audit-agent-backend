# Claims Audit Agent

A serverless, LangGraph-based agent that audits an uploaded itemized medical
bill or insurance EOB (Explanation of Benefits) against CMS price-transparency
MRF (machine-readable file) data, and flags billing discrepancies — overbilling,
duplicate line items, and unresolved/unverifiable codes.

> Adapted from AWS's [`aws-genai-campaign-review-langgraph`](https://github.com/aws-samples/sample-agentic-genai-agentcore)
> sample: same serverless LangGraph/AgentCore skeleton (SAM, Lambda, OTEL
> observability), repurposed end-to-end for medical claims auditing instead
> of campaign review. This version is backend/API-only — the original
> sample's CloudFront + S3 frontend was removed; bring your own frontend and
> point it at the API endpoints below.

---

# How it works
#Workflow Diagram<img width="1536" height="1024" alt="ChatGPT Image Jun 29, 2026, 02_55_34 AM" src="https://github.com/user-attachments/assets/5c2f2326-c899-4629-9415-b49ab472990a" />
#AWS Architecture Diagram<img width="1260" height="893" alt="diagram-export-6-29-2026-2_51_43-AM" src="https://github.com/user-attachments/assets/bf7b35eb-2492-43e9-b6b2-317f8da3a1b5" />


```
                 ┌─────────────────────────┐
  Upload (API)   │                         │
  ─────────────► │   UploadFunction (Node) │──┐
                  └─────────────────────────┘  │  writes PDF to
                                                 │  s3://<bucket>/uploads/...
                                                 ▼
                                    ┌─────────────────────────┐
                  S3 ObjectCreated  │     UnifiedBucket        │
                  ────────────────► │  (uploads/ prefix only)  │
                                    └────────────┬─────────────┘
                                                 │ invokes directly
                                                 ▼
                          ┌──────────────────────────────────────┐
                          │   ClaimsAuditOrchestratorFn (Python)  │
                          │         LangGraph 4-node pipeline      │
                          │                                        │
                          │  1. pdf_to_markdown                    │
                          │  2. classify_extract                   │
                          │  3. mrf_lookup                          │
                          │  4. compare_report                      │
                          └───────────────────┬────────────────────┘
                                               │ writes
                              ┌────────────────┼─────────────────┐
                              ▼                ▼                 ▼
                       S3 (markdown,    DynamoDB AuditTable   S3 (final
                       extracted JSON,  (one row per audit)   report .md)
                       MRF matches)

                                  ▲
                                  │ GET /audits, /audits/{auditId}
                          AuditsFunction (Node, DynamoDB-backed)
```

### The 4 LangGraph nodes (`lambda/tools/`)

| Node | File | What it does |
|---|---|---|
| 1. PDF → Markdown | `pdf_to_markdown_agent.py` | Extracts text + tables from the uploaded PDF (`pdfplumber`) into Markdown, preserving table structure for billing-code/charge columns. |
| 2. Classify + Extract | `classify_extract_agent.py` | LLM call (Qwen3-Coder-480B via Bedrock Mantle) classifies the doc as `itemized_bill` or `eob` and extracts structured fields: NPI, payer/plan, CPT/HCPCS codes, units, billed/allowed/paid amounts, CARC/RARC codes. |
| 3. MRF Lookup | `mrf_lookup_agent.py` | Resolves the relevant hospital/payer MRF rate for each billed code, via web search (or a configured third-party MRF-resolution API) + LLM extraction of the rate from search snippets. |
| 4. Compare + Report | `compare_report_agent.py` | **Deterministic** comparison (no LLM math): flags overbilling (billed > matched rate), duplicate line items, and unresolved codes. LLM is only used to write the human-readable Markdown report from the already-computed discrepancy list. |

State is threaded through the graph as a single `ClaimsAuditState` dict (see `orchestrator.py`).

---

## Repo layout

```
medical-bill-audit-agent/
├── README.md
├── template.yaml          # SAM template — all AWS resources
├── samconfig.toml          # sam deploy defaults
├── Dockerfile              # optional container-image build (Lambda or AgentCore Runtime)
├── lambda/
│   ├── orchestrator.py     # LangGraph orchestrator + Lambda handler
│   ├── orchestrator_test.py# lightweight wiring smoke test (not deployed)
│   ├── langgraph_hooks.py  # Logging / Memory / Metrics hooks
│   ├── requirements.txt    # placeholder — real deps live in layer/
│   ├── layer/requirements.txt
│   ├── tools/               # the 4 LangGraph nodes
│   ├── utils/               # llm.py (Mantle client), s3.py, dynamo.py
│   ├── upload/               # Node: POST /upload (manual upload path)
│   ├── audits_api/            # Node: GET /audits, GET /audits/{auditId}
```

---

## Prerequisites

- AWS account with Bedrock Mantle access enabled in your target region
- A Bedrock Mantle API key (Bedrock console → Mantle → API keys)
- AWS SAM CLI, Python 3.12, Node.js 20.x
- (Optional) A Tavily-compatible web search API key, for the MRF lookup node to actually find price-transparency pages

## 1. Store API keys in SSM (never commit them)

```bash
aws ssm put-parameter \
  --name /claims-audit-agent/bedrock-mantle-api-key \
  --type SecureString \
  --value "<your-mantle-api-key>" \
  --region ap-south-1

# Required even if you don't have a Tavily key yet — the template reads this
# parameter at deploy time (AWS::SSM::Parameter::Value<String>), so deploy
# will FAIL if it doesn't exist. Pass an empty string if you're not using
# web search at all.
aws ssm put-parameter \
  --name /claims-audit-agent/tavily-api-key \
  --type SecureString \
  --value "<your-tavily-api-key-or-empty-string>" \
  --region ap-south-1
```

> If you previously had this key hardcoded in `template.yaml` (it was, in the
> original campaign-review fork this repo was adapted from) — **rotate it**.
> Treat any key that was ever committed to source as compromised.

## 2. Build and deploy

```bash
sam build
sam deploy --guided   # first time, to confirm/save parameters
# subsequent deploys, e.g. to add a Serif key:
# sam deploy --parameter-overrides SerifApiKey=<your-key>
sam deploy
```

Optional parameters you can pass at deploy time (`sam deploy --parameter-overrides ...`):

| Parameter | Default | Purpose |
|---|---|---|
| `UploadPrefix` | `uploads/` | S3 prefix that auto-triggers the orchestrator |
| `SerifApiKey` | _(blank)_ | Serif Health API key — used by both Neuron (exact, provider-specific rates — priority) and the aggregate Payer Reimbursements API (market-benchmark fallback) |
| `SerifNeuronApiBaseUrl` | placeholder URL | ⚠️ Unverified — Neuron's real docs are account-gated; confirm once you have access |
| `SerifPricingApiBaseUrl` | `https://pricing-api.serifhealth.com/v1` | Confirmed real — Serif's older, publicly-documented aggregate API |
| `SerifProviderDirectoryBaseUrl` | placeholder URL | ⚠️ Unverified NPI→EIN crosswalk endpoint |

Note: `WebSearchApiKey` is **not** a deploy-time override here — it's read
from the `/claims-audit-agent/tavily-api-key` SSM parameter (see step 1
above), the same way the Mantle key is. Update the SSM parameter value
directly rather than passing it on the command line.

## 3. Try it

**Automatic path** — upload a PDF directly to S3 under `uploads/`:
```bash
aws s3 cp itemized_bill.pdf s3://<UnifiedBucket>/uploads/itemized_bill.pdf
```
This fires the orchestrator immediately (S3 `ObjectCreated` → Lambda invoke).

**Manual path** — via the API (what your frontend's upload button calls):
```bash
curl -X POST https://<ApiEndpoint>/upload -F "file=@itemized_bill.pdf"
# then, if you want to invoke the orchestrator synchronously instead of waiting for the S3 trigger:
curl -X POST https://<prod-api>/audit-claim -d '{"s3Key": "uploads/<key-from-upload-response>"}'
```

**Check results:**
```bash
curl https://<ApiEndpoint>/audits                       # list recent audits
curl https://<ApiEndpoint>/audits/<auditId>              # single audit
curl "https://<ApiEndpoint>/audits?claimId=<claimId>"     # by claim
curl "https://<ApiEndpoint>/audits?s3Key=<urlencoded-key>"
curl "https://<ApiEndpoint>/audits?filename=itemized_bill.pdf"
```

---

## API reference

| Method | Path | Description |
|---|---|---|
| `POST` | `/upload` | Multipart file upload → writes to S3 `uploads/` prefix (auto-triggers audit) |
| `POST` | `/audit-claim` | Manually invoke the orchestrator: `{"claimId": str, "s3Key": str}` |
| `GET` | `/audits` | List audits. Optional query params: `claimId`, `s3Key`, `filename`, `limit`, `nextToken` |
| `GET` | `/audits/{auditId}` | Fetch a single audit record |

**Audit record shape** (DynamoDB `AuditTable` item):
```json
{
  "auditId": "uuid",
  "claimId": "string",
  "s3Key": "uploads/...",
  "filename": "itemized_bill.pdf",
  "docType": "itemized_bill" | "eob" | "unknown",
  "status": "processing" | "completed" | "failed",
  "extractedParams": { "...see classify_extract_agent.py schema..." },
  "discrepancies": [ { "type": "overbilling" | "duplicate_line_item" | "unresolved_code", "...": "..." } ],
  "discrepancyCount": 2,
  "finalReportS3Key": "audits/<auditId>/final_report.md",
  "error": null,
  "createdAt": "ISO-8601",
  "updatedAt": "ISO-8601",
  "createdBy": "system",
  "updatedBy": "system"
}
```

---

## Deploying to Bedrock AgentCore Runtime instead of plain Lambda

The orchestrator already talks to the model the way AgentCore Runtime expects
(`langchain_openai.ChatOpenAI` against the Mantle base URL — see
`lambda/utils/llm.py`), so moving off Lambda mainly means swapping the entrypoint:

1. Use the provided `Dockerfile` as your base (it already installs from
   `lambda/layer/requirements.txt` and copies `orchestrator.py` + `tools/` + `utils/`).
2. Add the AgentCore Runtime entrypoint wrapper (`BedrockAgentCoreApp` +
   `@app.entrypoint`, exposing `/invocations` and `/ping`) around the existing
   `lambda_handler`/`orchestrator.invoke(...)` call — the LangGraph graph and
   all 4 tool nodes don't need to change.
3. Push the image to ECR and deploy via the AgentCore Runtime console/CLI,
   passing `BEDROCK_API_KEY` (from the same SSM parameter), `AUDIT_TABLE_NAME`,
   and `CLAIMS_BUCKET` as runtime environment variables.
4. Point the S3 trigger (or your own ingestion Lambda) at the AgentCore
   Runtime's invoke endpoint instead of the Lambda ARN.

This repo ships the Lambda-based deployment as the default since it's faster
to iterate on for a portfolio project; the AgentCore Runtime path is there for
when you want a persistent agent endpoint instead of a per-invocation function.

---

## Known limitations (worth knowing before you demo this)

- **Serif Neuron (exact rates) is a best-guess integration, unverified.**
  Neuron is Serif's flagship product and the one that actually returns
  provider-specific (EIN/NPI) negotiated rates — but its real API schema is
  behind a login-gated, JS-rendered docs site we could not access. The
  request/response shape in `_resolve_via_serif_neuron()` is a placeholder;
  confirm/fix it once you have Serif account access (ask for Neuron API
  Redoc/OpenAPI docs specifically).
- **The fallback tier returns market benchmarks, not exact rates.** When
  Neuron is unconfigured or has no match for a code, the tool falls back to
  Serif's older, publicly-documented "Payer Reimbursements" API
  (`/rates/code`, `/distributions/code` — confirmed real, from Serif's own
  blog examples). That data is aggregated across many providers for a given
  payer+region+code, not this specific provider's contracted rate. These
  fallback matches are labeled `rate_type: "market_benchmark"` and capped at
  `confidence: "medium"` so the report never overclaims "this exact contract
  was violated" when it's really "this bill is priced well above the market
  benchmark." Without any Serif key set, the tool falls back further to web
  search (weaker still).
- **Scanned/image-only PDFs aren't OCR'd.** `pdf_to_markdown_agent.py` uses
  `pdfplumber` text/table extraction only; a scanned bill with no embedded
  text layer will fail extraction. Add an OCR fallback (e.g. Textract) if you
  need to support scanned uploads.
- **No auth on the API Gateway routes** in this base setup — add a Cognito
  authorizer or API key before exposing this beyond local testing.
- **`/audits` falls back to a full table scan** when no filter is provided.
  Fine at portfolio scale; add a date-range GSI if this needs to handle real
  volume.
