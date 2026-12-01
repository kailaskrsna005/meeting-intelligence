"""Shared LLM client + a "call and validate" helper used by all three
chain steps (decisions.py, action_items.py, summary.py) -- none of them
talk to a provider directly, only to call_with_schema() here.

Groq is primary; Gemini is the fallback (reversed 2026-09-22 -- see
call_with_schema for why: Gemini's 20-requests-per-day free tier is the
only source of VISION in this project, so it is reserved for reading the
meeting roster rather than spent on text extraction Groq handles fine).
Either provider failing entirely falls through to the other (e.g. the account-level "AQ."-prefix key restriction we hit
once already -- a known, widespread Google-side issue, not something
fixable from our side -- or any other outage/error). Callers never need
to know which provider actually answered. Both support native
JSON-schema-constrained structured output, so the calling code is
identical either way.

Retries once per provider before falling through, per the original
plan: validate, retry, then flag "manual review needed" rather than
crash or accept garbage. Only returns None if BOTH providers failed.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from groq import Groq
from pydantic import BaseModel

load_dotenv(Path(__file__).resolve().parents[1] / '.env')

GEMINI_MODEL = "gemini-3-flash-preview"
# Checked against Groq's live model list (2026-09-22), not assumed. The
# previous value, llama-3.3-70b-versatile, had been REMOVED from Groq
# entirely -- every fallback call returned 404 "model does not exist".
# That went unnoticed for weeks because the fallback only runs when
# Gemini fails, and the two failed together for the first time on a real
# report: Gemini 503 (high demand), Groq 404, and all three LLM
# extractions came back empty.
#
# Lesson worth keeping: a fallback that is never exercised is not a
# fallback, it is an assumption. Worth re-checking this list whenever the
# chain misbehaves.
GROQ_MODEL = "openai/gpt-oss-120b"
TEMPERATURE = 0.1  # low -- consistent extraction, not creative variation

# Bound network I/O in the SDK itself. A Future timeout cannot cancel an
# in-flight HTTP request and used to leave retrying threads behind.
# Application retries are explicit below; SDK automatic retries are disabled.
REQUEST_TIMEOUT_SECONDS = 45

_gemini_client: genai.Client | None = None
_groq_client: Groq | None = None


def _get_gemini_client() -> genai.Client:
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip(),
            http_options=genai_types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000,
                retry_options=genai_types.HttpRetryOptions(attempts=1)))
    return _gemini_client


def _get_groq_client() -> Groq:
    global _groq_client
    if _groq_client is None:
        _groq_client = Groq(api_key=os.environ["GROQ_API_KEY"].strip(),
            timeout=REQUEST_TIMEOUT_SECONDS, max_retries=0)
    return _groq_client


def _call_gemini(prompt: str, response_model: type[BaseModel]) -> BaseModel:
    client = _get_gemini_client()
    config = genai_types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=response_model,
        temperature=TEMPERATURE,
    )
    response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt, config=config)
    if response.parsed is None:
        raise ValueError("Gemini response didn't match schema")
    return response.parsed


def _call_groq(prompt: str, response_model: type[BaseModel]) -> BaseModel:
    client = _get_groq_client()
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": response_model.__name__, "schema": response_model.model_json_schema()},
    }
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format=response_format,
        temperature=TEMPERATURE,
    )
    return response_model.model_validate_json(response.choices[0].message.content)


def call_with_schema(prompt: str, response_model: type[BaseModel]) -> BaseModel | None:
    """Tries Groq first, falling back to Gemini. Returns None if both
    failed -- the caller treats that as "manual review needed" rather
    than crashing.

    GROQ IS PRIMARY, which is a deliberate reversal. Gemini's free tier
    allows 20 requests PER DAY, and it is the ONLY provider here with a
    vision model -- so it is the only thing that can read the meeting
    roster off a frame. Spending that scarce quota on text extraction,
    which Groq does perfectly well, meant a couple of report rebuilds
    exhausted the day's budget and the roster then could not be read at
    all.

    So: the scarce capability is reserved for the task that requires it,
    and the plentiful one does the rest. Gemini remains the fallback, so
    if Groq is down nothing is lost.
    """
    for attempt in range(1, 3):
        try:
            return _call_groq(prompt, response_model)
        except Exception as e:
            print(f"  [Groq attempt {attempt}/2 failed: {type(e).__name__}]")

    print("  [Groq failed twice -- falling back to Gemini]")
    for attempt in range(1, 3):
        try:
            return _call_gemini(prompt, response_model)
        except Exception as e:
            print(f"  [Gemini attempt {attempt}/2 failed: {type(e).__name__}]")

    return None
