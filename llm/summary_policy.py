"""Shared summary instructions for combined, reconciled and fallback extraction."""
SUMMARY_INSTRUCTIONS = """Write a detailed, topic-organized factual summary in plain text.
Begin with a brief overview, then use separate paragraphs starting with a short
topic label followed by a colon. Cover each substantive topic: what was discussed,
specific requirements or constraints, alternatives and reasons actually stated,
the outcome or current status, and any explicit next step. Preserve meaningful
numbers, dates and technical details. Attribute contributions only where supported.
Distinguish proposals from accepted decisions and promises from tentative plans.
Omit greetings, filler and repetition. Do not pad a short conversation or impose
a topic count; scale detail to the content. Combine closely related layout or
implementation details into one coherent topic. Exclude isolated remarks about
remaining call time unless they affect an actual meeting outcome.
Do not invent rationale, agreement,
owners or deadlines. Mark consequential ambiguity as unclear rather than repairing
uncertain transcript wording. Never turn ambiguous spoken numbers into precise
ratios, dimensions or units: describe the topic and state that the numerical
detail is unclear. If including a numerical phrase, quote the transcript wording
verbatim rather than converting spoken number words into colon-separated ratios.
If a speaker corrects themselves, retain the final correction
or flag ambiguity rather than treating both versions as established facts.
Use blank lines between topic paragraphs, no HTML.
Use only transcript evidence, never camera behaviour, to describe the discussion."""
