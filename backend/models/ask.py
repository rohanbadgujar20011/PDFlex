
from pydantic import BaseModel
from typing import Literal


class Message(BaseModel):
    """One chat message sent by the UI."""

    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    """Request body for POST /api/ask."""

    question: str
    doc_ids: list[str] | None = None
    history: list[Message] | None = None
