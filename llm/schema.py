"""Pydantic schemas for the LLM reasoning chain's outputs. Gemini's
structured-output mode is constrained directly against these, so a
response is either a valid instance of one of these or it isn't --
no manual JSON-parsing/guessing needed.
"""

import re

from pydantic import BaseModel, field_validator


class ActionItem(BaseModel):
    task: str
    owner: str | None = None
    due: str | None = None

    @field_validator("owner")
    @classmethod
    def unknown_label_is_not_a_name(cls, value):
        if value is not None and re.fullmatch(
            r"(?:UNKNOWN(?:_SPEAKER|_TRACK_\d+)?|(?:PERSON|SPEAKER|TRACK)_\d+)",
            value.strip(), re.IGNORECASE,
        ):
            return None
        return value


class DecisionsResult(BaseModel):
    decisions: list[str]


class ActionItemsResult(BaseModel):
    action_items: list[ActionItem]


class PendingTopicsResult(BaseModel):
    pending_topics: list[str]


class SummaryResult(BaseModel):
    summary: str
