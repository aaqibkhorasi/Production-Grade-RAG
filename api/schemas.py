from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatMessage(BaseModel):
    # Only human/ai: the pipeline passes the role straight to LangChain, so
    # "system" would let a client inject a system prompt.
    role: Literal["human", "ai"]
    content: str = Field(max_length=8000)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=50)

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class CitationResponse(BaseModel):
    source_doc: str
    effective_date: str
    program: str
    chunk_text: str
    title: str
    url: str
    heading_path: str


class ConfidenceResponse(BaseModel):
    tier: str
    label: str
    reasons: list[str]


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]
    grounded: bool
    confidence: ConfidenceResponse
    trace_id: str


class FeedbackRequest(BaseModel):
    trace_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    value: Literal[1, -1]
    reason: Literal["wrong_program", "missing_detail", "not_what_i_asked", "other"] | None = None
    comment: str | None = Field(default=None, max_length=300)


class IngestResponse(BaseModel):
    chunks_ingested: int
