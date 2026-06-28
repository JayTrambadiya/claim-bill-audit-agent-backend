"""
Tool 3: MRF lookup — via Serif Health's APIs.

MRF (machine-readable file) data is too large and inconsistently formatted to
download/parse wholesale inside a Lambda invocation, so this node resolves a
comparison rate for each billed code via Serif Health's hosted, pre-indexed
pricing data instead of scraping raw MRFs ourselves.

Serif actually has TWO relevant API products, and they are NOT the same thing:

  1. Neuron API (flagship, priority resolver here) — explicitly advertised to
     "retrieve negotiated rates by CPT/DRG, payer, AND PROVIDER" (i.e. an
     exact, EIN/NPI-specific negotiated rate, not an average). This is the
     one you actually want for billing-error detection. ⚠️ However: its real
     endpoint schema lives behind a login-gated, JS-rendered docs site
     (https://docs.serifhealth.com -> app.serifhealth.com/docs) that could
     not be pulled even via direct fetch. `_resolve_via_serif_neuron()`
     below is a best-guess request shape based only on their public product
     description — confirm/fix the endpoint path and field names once you
     have account access to their real Redoc/OpenAPI reference.

  2. "Payer Reimbursements API" (`pricing-api.serifhealth.com`) — an older,
     publicly documented product (confirmed real schema, from Serif's own
     blog post with working curl examples). This one is intentionally
     MARKET-AGGREGATE by design — it returns reimbursement aggregated across
     many providers for a payer+region+code, not a single provider's exact
     contracted rate:

       GET /v1/rates/code/{code}?region={state}&tier={professional|facility}[&payer=...]
           -> {"code": "27445", "count": 3178, "rates": [{"npi_count":..., "ein_count":...,
               "payer": "Cigna", "rate": 1621, ...}, ...]}

       GET /v1/distributions/code/{code}?region={state}&tier=...&site=...&payer=...&weighting=ein
           -> {"code": "90837", "npi_count":..., "ein_count":..., "weighting": "ein",
               "distribution": {"5th":..., ..., "50th":..., ..., "95th":...}}

     Kept here as the FALLBACK resolver: used only if Neuron isn't configured,
     fails, or has no match for a given code. Matches from this path are
     labeled `rate_type: "market_benchmark"` (not "negotiated") and capped at
     `confidence: "medium"`, to keep the distinction honest in the report —
     "priced above the market benchmark" is a real signal, but it is NOT the
     same claim as "this exact contracted rate was exceeded."

Auth: Serif's blog says to "contact us for a test API key" — no public
self-serve signup. The header name below (`x-api-key`) is a reasonable
default but NOT confirmed for either product; verify once you have a key.
"""

import os
import json
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

import requests

from utils.llm import get_mantle_model
from utils.s3 import write_text_to_s3

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

SERIF_API_KEY = os.getenv("SERIF_API_KEY")
SERIF_NEURON_API_BASE_URL = os.getenv("SERIF_NEURON_API_BASE_URL", "https://api.serifhealth.com/v1/neuron")
SERIF_PRICING_API_BASE_URL = os.getenv("SERIF_PRICING_API_BASE_URL", "https://pricing-api.serifhealth.com/v1")
SERIF_PROVIDER_DIRECTORY_BASE_URL = os.getenv(
    "SERIF_PROVIDER_DIRECTORY_BASE_URL", "https://api.serifhealth.com/v1/provider-directory"
)

# Fallback (used only if Serif isn't configured / a code can't be resolved via Serif):
# generic web search (Tavily-style: POST {api_key, query} -> {results: [...]})
WEB_SEARCH_API_URL = os.getenv("WEB_SEARCH_API_URL", "https://api.tavily.com/search")
WEB_SEARCH_API_KEY = os.getenv("WEB_SEARCH_API_KEY")

# How many days the resolved MRF source's own date can differ from the
# bill's date_of_service before we downgrade confidence for staleness.
MAX_FRESH_DAYS_HOSPITAL = 400   # hospital files: updated annually
MAX_FRESH_DAYS_PAYER = 45       # payer TiC files: updated monthly

# Best-effort full-name -> Serif payer slug normalization. Serif's own example
# uses short lowercase slugs (e.g. "bcbs"). Extend this as you observe real
# slugs accepted by their API.
_PAYER_SLUG_MAP = {
    "united healthcare": "uhc", "unitedhealthcare": "uhc", "uhc": "uhc",
    "cigna": "cigna",
    "aetna": "aetna",
    "blue cross blue shield": "bcbs", "bcbs": "bcbs",
    "humana": "humana",
    "anthem": "anthem",
}


# ---------------------------------------------------------------------------
# Helpers: date handling
# ---------------------------------------------------------------------------

def _parse_date(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m", "%m/%d/%Y", "%m-%d-%Y"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    return None


def _staleness_penalty(dos: Optional[str], source_date: Optional[str]) -> Optional[int]:
    """Return days between DOS and source date, or None if either is unparseable."""
    dos_dt, src_dt = _parse_date(dos), _parse_date(source_date)
    if not dos_dt or not src_dt:
        return None
    return abs((src_dt - dos_dt).days)


def _downgrade_confidence_for_staleness(match: Dict[str, Any], dos: Optional[str]) -> Dict[str, Any]:
    """Mutate a single mrf_match dict, lowering confidence if its source is stale relative to DOS."""
    source_date = match.get("source_date")
    is_payer_file = match.get("rate_type") in ("negotiated", "market_benchmark")
    threshold = MAX_FRESH_DAYS_PAYER if is_payer_file else MAX_FRESH_DAYS_HOSPITAL

    days_diff = _staleness_penalty(dos, source_date)
    if days_diff is None:
        return match

    match["days_from_date_of_service"] = days_diff
    if days_diff > threshold:
        if match.get("confidence") == "high":
            match["confidence"] = "medium"
        elif match.get("confidence") == "medium":
            match["confidence"] = "low"
        existing_notes = match.get("notes") or ""
        match["notes"] = (
            f"{existing_notes} Rate source dated {source_date} is {days_diff} days from "
            f"the bill's date of service ({dos}); may not reflect what was in effect "
            f"at time of service."
        ).strip()
    return match


# ---------------------------------------------------------------------------
# Helpers: mapping bill fields -> Serif query params
# ---------------------------------------------------------------------------

def _infer_tier(place_of_service_code: Optional[str]) -> str:
    """Rough POS-code -> billing tier heuristic. Facility codes per CMS POS list."""
    facility_pos_codes = {"19", "21", "22", "23", "24", "26", "31", "34", "41", "42", "51", "52", "56", "61"}
    if place_of_service_code and place_of_service_code in facility_pos_codes:
        return "facility"
    return "professional"


def _payer_slug(payer_name: Optional[str]) -> Optional[str]:
    if not payer_name:
        return None
    key = payer_name.strip().lower()
    for needle, slug in _PAYER_SLUG_MAP.items():
        if needle in key:
            return slug
    # Best-effort fallback: first word, lowercased — may not match Serif's real slug
    return key.split()[0] if key else None


def _serif_headers() -> Dict[str, str]:
    # ⚠️ Header name not confirmed against real Serif docs — verify once you
    # have account access. `x-api-key` is a common convention; some APIs use
    # `Authorization: Bearer <key>` instead.
    return {"x-api-key": SERIF_API_KEY} if SERIF_API_KEY else {}


# ---------------------------------------------------------------------------
# Serif Health resolver (primary)
# ---------------------------------------------------------------------------

def _resolve_via_serif_neuron(extracted_params: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """
    Query Serif's Neuron API for an EXACT, provider-specific negotiated rate
    per billed code (by EIN and/or NPI) — this is the product that actually
    answers "what does THIS provider get paid by THIS payer for this code,"
    as opposed to the market-aggregate `/rates/code` endpoint below.

    ⚠️ BEST-GUESS request/response shape. Neuron's real schema is behind a
    login-gated, JS-rendered docs site we could not pull — confirm the actual
    endpoint path, param names, and response fields once you have account
    access, then fix this function only (nothing downstream needs to change,
    since it still returns the same normalized mrf_match shape).

    Returns None if Serif isn't configured or we lack both EIN and NPI (Neuron
    is explicitly provider-keyed, so without an identifier there's nothing to
    query). Returns [] (not None) if Neuron is configured+queryable but no
    rate exists for the requested EIN/NPI+code+payer combination, so the
    caller knows to fall back to the aggregate API rather than treating it
    as "Neuron not configured."
    """
    if not SERIF_API_KEY:
        return None

    provider = extracted_params.get("provider") or {}
    payer = extracted_params.get("payer") or {}
    npi = provider.get("billing_npi") or provider.get("rendering_npi")
    ein = provider.get("tax_id") or _lookup_provider_ein(npi)
    payer_slug = _payer_slug(payer.get("name"))
    line_items = extracted_params.get("line_items", [])

    if not (npi or ein):
        logger.info("Skipping Neuron lookup: no NPI or EIN available for this provider")
        return None

    matches = []
    for li in line_items:
        code = li.get("code")
        if not code:
            continue
        try:
            resp = requests.get(
                f"{SERIF_NEURON_API_BASE_URL}/rates",
                headers=_serif_headers(),
                params={
                    "code": code,
                    "npi": npi or "",
                    "ein": ein or "",
                    "payer": payer_slug or "",
                    "modifiers": ",".join(li.get("modifiers") or []),
                    "place_of_service": extracted_params.get("place_of_service_code") or "",
                },
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()
            rate_rows = data.get("rates") or data.get("results") or []

            if not rate_rows:
                matches.append({
                    "code": code, "matched_rate": None, "rate_type": "unknown",
                    "source_url": None, "source_date": None, "confidence": "low",
                    "notes": "Neuron API returned no exact provider-specific rate for this code/EIN/NPI/payer combination",
                })
                continue

            best = rate_rows[0]
            rate = best.get("negotiated_rate") or best.get("rate")
            matches.append({
                "code": code,
                "matched_rate": float(rate) if rate not in (None, "") else None,
                "rate_type": "negotiated",  # exact, provider-specific — unlike the aggregate API below
                "source_url": best.get("source_url") or "https://www.serifhealth.com",
                "source_date": best.get("effective_date") or best.get("published_date"),
                "confidence": "high" if rate is not None else "low",
                "notes": f"Exact negotiated rate matched via Serif Neuron API (NPI={npi}, EIN={ein}, payer={payer_slug})",
            })

        except Exception as e:
            logger.warning(f"Neuron lookup failed for code {code} (falling back to aggregate API): {str(e)}")
            matches.append({
                "code": code, "matched_rate": None, "rate_type": "unknown",
                "source_url": None, "source_date": None, "confidence": "low",
                "notes": f"Neuron API call failed: {str(e)}",
            })

    return matches


def _lookup_provider_ein(npi: Optional[str]) -> Optional[str]:
    """
    Best-effort NPI -> EIN crosswalk via Serif's Provider Directory API.

    ⚠️ BEST-GUESS endpoint shape — their docs page is gated/JS-rendered and
    we could not pull a verified schema. Returns None on any failure; this
    is purely an enrichment step, never required for the rest of the pipeline.
    """
    if not SERIF_API_KEY or not npi:
        return None
    try:
        resp = requests.get(
            f"{SERIF_PROVIDER_DIRECTORY_BASE_URL}/npi/{npi}/relationships",
            headers=_serif_headers(),
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        eins = data.get("eins") or []
        return eins[0].get("ein") if eins else None
    except Exception as e:
        logger.info(f"Provider Directory EIN crosswalk skipped/failed (non-fatal): {str(e)}")
        return None


def _fetch_serif_rates_for_code(code: str, region: str, tier: str, payer_slug: Optional[str]) -> Optional[Dict[str, Any]]:
    if not SERIF_API_KEY:
        return None
    try:
        params = {"region": region, "tier": tier}
        if payer_slug:
            params["payer"] = payer_slug

        resp = requests.get(
            f"{SERIF_PRICING_API_BASE_URL}/rates/code/{code}",
            headers=_serif_headers(),
            params=params,
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.warning(f"Serif rates lookup failed for code {code}: {str(e)}")
        return None


def _fetch_serif_distribution_for_code(code: str, region: str, tier: str, payer_slug: Optional[str]) -> Optional[Dict[str, Any]]:
    if not SERIF_API_KEY:
        return None
    try:
        params = {"region": region, "tier": tier, "weighting": "ein"}
        if payer_slug:
            params["payer"] = payer_slug

        resp = requests.get(
            f"{SERIF_PRICING_API_BASE_URL}/distributions/code/{code}",
            headers=_serif_headers(),
            params=params,
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        logger.warning(f"Serif distributions lookup failed for code {code}: {str(e)}")
        return None


def _aggregate_match_for_code(code: str, region: str, tier: str, payer_slug: Optional[str]) -> Dict[str, Any]:
    """Resolve one code via Serif's aggregate rates/distributions API. Always returns a match dict (never None)."""
    rates_data = _fetch_serif_rates_for_code(code, region, tier, payer_slug)
    match_rate, source_payer, confidence, notes = None, None, "low", None

    if rates_data and rates_data.get("rates"):
        rates = rates_data["rates"]
        # Prefer an exact payer-slug match if we filtered by payer already
        # (Serif applies the filter server-side); otherwise pick the
        # candidate with the largest sample size (npi_count) as most reliable.
        best = max(rates, key=lambda r: r.get("npi_count", 0))
        match_rate = best.get("rate")
        source_payer = best.get("payer")
        confidence = "medium" if payer_slug else "low"
        notes = (
            f"Market benchmark from Serif rates API ({rates_data.get('count', '?')} contracts "
            f"sampled in region={region}, tier={tier}, payer={source_payer})."
        )
    else:
        # Fall back to the distribution endpoint (50th percentile) for this code
        dist_data = _fetch_serif_distribution_for_code(code, region, tier, payer_slug)
        distribution = (dist_data or {}).get("distribution") or {}
        median = distribution.get("50th")
        if median is not None:
            match_rate = median
            confidence = "low"  # broader market median, not even payer-filtered in this branch
            notes = (
                f"No direct rate match; using market median (50th percentile) from Serif "
                f"distributions API for region={region}, tier={tier}."
            )

    return {
        "code": code,
        "matched_rate": float(match_rate) if match_rate is not None else None,
        "rate_type": "market_benchmark",
        "source_url": "https://www.serifhealth.com",
        "source_date": None,  # Serif's documented response shape doesn't include a publish date field
        "confidence": confidence,
        "notes": notes or "No Serif rate or distribution data found for this code/region/tier.",
    }


def _resolve_via_serif_aggregate(extracted_params: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """
    FALLBACK resolver (used when Neuron is unconfigured or has no match):
    resolve a market-benchmark rate per billed code via Serif's rates API,
    falling back further to the distributions API (50th percentile) per code
    if no exact payer match is found. Returns None only if Serif isn't
    configured at all or region (state) couldn't be extracted from the bill.
    """
    if not SERIF_API_KEY:
        return None

    provider = extracted_params.get("provider") or {}
    payer = extracted_params.get("payer") or {}
    region = provider.get("state")
    tier = _infer_tier(extracted_params.get("place_of_service_code"))
    payer_slug = _payer_slug(payer.get("name"))
    line_items = extracted_params.get("line_items", [])

    if not region:
        logger.info("Skipping Serif aggregate lookup: no provider.state (region) extracted from the bill")
        return None

    matches = []
    for li in line_items:
        code = li.get("code")
        if not code:
            continue
        matches.append(_aggregate_match_for_code(code, region, tier, payer_slug))
    return matches




# ---------------------------------------------------------------------------
# Web search fallback (last resort)
# ---------------------------------------------------------------------------

def _build_search_queries(extracted_params: Dict[str, Any]) -> List[str]:
    provider = extracted_params.get("provider") or {}
    payer = extracted_params.get("payer") or {}
    provider_name = provider.get("name")
    tax_id = provider.get("tax_id")
    payer_name = payer.get("name")
    plan_name = payer.get("plan_name")
    dos = extracted_params.get("date_of_service")
    dos_dt = _parse_date(dos)
    year_month = dos_dt.strftime("%Y-%m") if dos_dt else None

    codes = [li.get("code") for li in extracted_params.get("line_items", []) if li.get("code")]
    codes = codes[:5]

    queries = []
    if tax_id:
        queries.append(f'"{tax_id}" standardcharges hospital price transparency machine readable file')
    if provider_name:
        suffix = f" {year_month}" if year_month else ""
        queries.append(f"{provider_name} hospital price transparency machine readable file standard charges{suffix}")
    if payer_name and plan_name:
        suffix = f" {year_month}" if year_month else ""
        queries.append(f"{payer_name} \"{plan_name}\" negotiated rate transparency in coverage file{suffix}")
    elif provider_name and payer_name:
        queries.append(f"{provider_name} {payer_name} negotiated rate transparency in coverage file")
    if codes and provider_name:
        queries.append(f"{provider_name} CPT {' '.join(codes)} negotiated rate")

    return queries or ["hospital price transparency machine readable file CPT rate lookup"]


def _web_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    if not WEB_SEARCH_API_KEY:
        logger.warning("WEB_SEARCH_API_KEY not set — skipping web search for MRF resolution")
        return []
    try:
        resp = requests.post(
            WEB_SEARCH_API_URL,
            json={"api_key": WEB_SEARCH_API_KEY, "query": query, "max_results": max_results},
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        return [
            {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")}
            for r in data.get("results", [])
        ]
    except Exception as e:
        logger.warning(f"Web search failed for query '{query}': {str(e)}")
        return []


def _resolve_via_web_search(extracted_params: Dict[str, Any]) -> List[Dict[str, str]]:
    queries = _build_search_queries(extracted_params)
    results = []
    for q in queries:
        results.extend(_web_search(q))
    return results


def _extract_rates_with_llm(
        line_items: List[Dict[str, Any]],
        raw_sources: List[Dict[str, str]],
        extracted_params: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """LLM-assisted rate extraction from web-search snippets — last-resort fallback."""
    try:
        model = get_mantle_model(temperature=0.0, max_tokens=3000)
    except Exception as e:
        logger.error(f"Failed to create Mantle model for MRF rate extraction: {str(e)}")
        return [
            {"code": li.get("code"), "matched_rate": None, "rate_type": "unknown",
             "source_url": None, "source_date": None, "confidence": "low",
             "notes": f"LLM init failed: {str(e)}"}
            for li in line_items
        ]

    codes = [li.get("code") for li in line_items if li.get("code")]
    dos = extracted_params.get("date_of_service")
    sources_text = "\n\n".join(
        f"SOURCE: {s['url']}\nTITLE: {s['title']}\nSNIPPET: {s['snippet']}" for s in raw_sources[:8]
    )

    system_prompt = (
        "You extract hospital/payer negotiated or gross billed rates for specific "
        "CPT/HCPCS codes from web-search snippets about price-transparency MRF files. "
        "You are conservative: if a snippet doesn't clearly state a rate for a given "
        "code, return matched_rate=null and confidence='low' rather than guessing. "
        "If a snippet mentions the file's own publish/effective date, extract that as "
        "source_date in YYYY-MM-DD format."
    )
    user_prompt = f"""Provider/payer context: {json.dumps(extracted_params.get('provider', {}))} / {json.dumps(extracted_params.get('payer', {}))}
Bill's date of service: {dos}

Billed codes to resolve: {codes}

Web search sources:
{sources_text}

Return ONLY a JSON array, one object per code:
[{{"code": str, "matched_rate": number|null, "rate_type": "negotiated"|"gross"|"cash"|"unknown",
   "source_url": str|null, "source_date": str|null, "confidence": "high"|"medium"|"low", "notes": str|null}}]"""

    try:
        response = model.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ])
        text = (response.content if hasattr(response, "content") else str(response)).strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()
        return json.loads(text)
    except Exception as e:
        logger.warning(f"LLM rate extraction failed/unparseable: {str(e)}")
        return [
            {"code": code, "matched_rate": None, "rate_type": "unknown",
             "source_url": None, "source_date": None, "confidence": "low",
             "notes": f"Extraction failed: {str(e)}"}
            for code in codes
        ]


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def mrf_lookup_agent(
        extracted_params: Dict[str, Any],
        audit_id: str = None,
        bucket_name: str = None,
) -> Dict[str, Any]:
    """
    Resolve a comparison rate for each billed code.

    Priority: Serif Health rates/distributions API -> web search (last resort).

    Returns:
        {
            "status": "success" | "error",
            "execution_summary": str,
            "mrf_matches": [
                {"code": str, "matched_rate": number|null,
                 "rate_type": "market_benchmark"|"negotiated"|"gross"|"cash"|"unknown",
                 "source_url": str|null, "source_date": str|null,
                 "days_from_date_of_service": int|null,
                 "confidence": "high"|"medium"|"low", "notes": str|null}
            ],
            "mrf_raw_sources": [{"title","url","snippet"}],
            "resolved_via": "serif_neuron" | "serif_neuron+aggregate" | "serif_aggregate" | "third_party_api" | "web_search" | "none",
            "error": str  # only present if status == "error"
        }
    """
    try:
        logger.info("=" * 80)
        logger.info("MRF LOOKUP AGENT INVOKED")
        logger.info("=" * 80)

        line_items = extracted_params.get("line_items", [])
        dos = extracted_params.get("date_of_service")

        if not line_items:
            return {
                "status": "error",
                "error": "No billed line items to look up against MRF data",
                "execution_summary": "Failed: no line items in extracted params",
            }

        raw_sources: List[Dict[str, str]] = []
        resolved_via = "none"

        neuron_matches = _resolve_via_serif_neuron(extracted_params)
        if neuron_matches is not None:
            resolved_via = "serif_neuron"
            mrf_matches = neuron_matches

            # For any code Neuron couldn't resolve, try Serif's aggregate
            # market-benchmark API per-code before giving up on that code.
            provider = extracted_params.get("provider") or {}
            region = provider.get("state")
            if region and SERIF_API_KEY:
                tier = _infer_tier(extracted_params.get("place_of_service_code"))
                payer_slug = _payer_slug((extracted_params.get("payer") or {}).get("name"))
                for i, m in enumerate(mrf_matches):
                    if m.get("matched_rate") is None:
                        fallback = _aggregate_match_for_code(m["code"], region, tier, payer_slug)
                        if fallback.get("matched_rate") is not None:
                            mrf_matches[i] = fallback
                            resolved_via = "serif_neuron+aggregate"
        else:
            aggregate_matches = _resolve_via_serif_aggregate(extracted_params)
            if False and aggregate_matches is not None:
                resolved_via = "serif_aggregate"
                mrf_matches = aggregate_matches
            else:
                raw_sources = _resolve_via_web_search(extracted_params)
                logger.info(f"Web search returned {len(raw_sources)} candidate source(s)")

                if not raw_sources:
                    mrf_matches = [
                        {
                            "code": li.get("code"),
                            "matched_rate": None,
                            "rate_type": "unknown",
                            "source_url": None,
                            "source_date": None,
                            "confidence": "low",
                            "notes": "No rate source could be resolved (Serif not configured, no third-party API, web search empty)",
                        }
                        for li in line_items
                    ]
                else:
                    resolved_via = "web_search"
                    mrf_matches = _extract_rates_with_llm(line_items, raw_sources, extracted_params)

        # Apply date-of-service staleness scoring to every match, regardless of source
        mrf_matches = [_downgrade_confidence_for_staleness(m, dos) for m in mrf_matches]

        mrf_matches_s3_key = None
        if bucket_name and audit_id:
            mrf_matches_s3_key = f"audits/{audit_id}/mrf_matches.json"
            try:
                write_text_to_s3(
                    bucket_name=bucket_name,
                    key=mrf_matches_s3_key,
                    text_content=json.dumps(
                        {"mrf_matches": mrf_matches, "sources": raw_sources, "resolved_via": resolved_via},
                        indent=2,
                    ),
                    content_type="application/json",
                )
            except Exception as e:
                logger.warning(f"Failed to persist mrf_matches.json: {str(e)}")

        matched_count = sum(1 for m in mrf_matches if m.get("matched_rate") is not None)
        return {
            "status": "success",
            "execution_summary": (
                f"Resolved rates for {matched_count}/{len(line_items)} billed code(s) "
                f"via {resolved_via} ({len(raw_sources)} raw source(s))"
            ),
            "mrf_matches": mrf_matches,
            "mrf_raw_sources": raw_sources,
            "resolved_via": resolved_via,
            "mrf_matches_s3_key": mrf_matches_s3_key,
        }

    except Exception as e:
        logger.error(f"Unexpected error in mrf_lookup_agent: {str(e)}", exc_info=True)
        return {
            "status": "error",
            "error": f"mrf_lookup_agent failed: {str(e)}",
            "execution_summary": f"Unexpected error during MRF lookup: {str(e)}",
        }
