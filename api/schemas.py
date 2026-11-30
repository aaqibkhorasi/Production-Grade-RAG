from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    # Only human/ai: the pipeline passes the role straight to LangChain, so
    # "system" would let a client inject a system prompt.
    role: Literal["human", "ai"]
    content: str = Field(max_length=8000)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatMessage] = []


class CitationResponse(BaseModel):
    source_doc: str
    effective_date: str
    program: str
    chunk_text: str
    title: str
    url: str
    heading_path: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]
    grounded: bool


class IngestResponse(BaseModel):
    chunks_ingested: int
