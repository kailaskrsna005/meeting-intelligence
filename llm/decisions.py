"""LLM chain, call 1 of 3: extract decisions made during the meeting."""

from client import call_with_schema
from schema import DecisionsResult

PROMPT_TEMPLATE = """You are analyzing a meeting transcript. Extract every concrete \
decision that was made during this meeting -- something the participants \
explicitly agreed on or settled, not just a topic they discussed.

Only include real decisions actually stated in the transcript. If no \
decisions were made, return an empty list.

Transcript:
{transcript}
"""


def extract_decisions(transcript: str) -> DecisionsResult | None:
    return call_with_schema(PROMPT_TEMPLATE.format(transcript=transcript), DecisionsResult)


if __name__ == "__main__":
    import sys

    text = sys.argv[1] if len(sys.argv) > 1 else input("Paste transcript: ")
    result = extract_decisions(text)
    if result is None:
        print("FAILED -- manual review needed")
    else:
        print(result.model_dump_json(indent=2))
