"""Week 1 v2 demo API: one compact `/ask` endpoint for the intro class.

Run:
  uvicorn main:app --host 127.0.0.1 --port 8000 --reload
"""

import time
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from vector_store import (
    check_pinecone_health,
    ingest_document,
    query_similar,
)

THIS_DIR = Path(__file__).resolve().parent
load_dotenv(THIS_DIR / ".env")
load_dotenv(THIS_DIR.parent / ".env")

app = FastAPI(title="Week 1 v2 /ask Demo")
_client: OpenAI | None = None

ModelName = Literal["gpt-4o-mini", "gpt-4o", "o3-mini"]
DEFAULT_MODEL: ModelName = "gpt-4o-mini"
DEFAULT_TOP_K = 5
MODEL_PRICES_PER_1K: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.0025, 0.01),
    "gpt-4o-mini": (0.00015, 0.0006),
    "o3-mini": (0.0011, 0.0044),
}

GROUNDING_PROMPT_TEMPLATE = """You are a grounded question-answering assistant.

Rules:
1. Answer ONLY using facts explicitly stated in the retrieved context below. Do NOT use outside knowledge or make assumptions.
2. Cite the document_id in square brackets (e.g., [document_id]) for every chunk you rely on in your answer.
3. If the context is empty or does not contain enough information to answer the question reliably, refuse by stating that the provided context does not contain enough information to answer the question, and set confidence <= 0.2.
4. Set sources_needed to true whenever you cite retrieved chunks, or false if the context was insufficient.

Context:
{context}

Question:
{question}"""


class Answer(BaseModel):
    """The model output shape we want every caller to receive."""

    answer: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    sources_needed: bool


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    model: ModelName | None = None
    force_bad: bool = False
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=50)
    namespace: str | None = None


class AttemptResult(BaseModel):
    attempt: int
    step: str
    ok: bool
    message: str
    raw_output: str | None = None
    validation_error: str | None = None


class AskResponse(BaseModel):
    answer: Answer
    tokens_used: int
    model: str
    latency_ms: int
    cost_usd: float
    attempts: list[AttemptResult]
    retrieved_chunk_ids: list[str]


class IngestRequest(BaseModel):
    text: str = ""
    document_id: str = ""
    source: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    namespace: str | None = None


class IngestResponse(BaseModel):
    document_id: str
    chunks_indexed: int
    status: str


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    namespace: str | None = None
    filter: dict[str, Any] | None = None


class QueryMatch(BaseModel):
    id: str
    score: float
    text: str
    metadata: dict[str, Any]


class QueryResponse(BaseModel):
    matches: list[QueryMatch]
    namespace: str
    embedding_model: str
    latency_ms: int


class RetrieveChunk(BaseModel):
    id: str
    score: float
    document_id: str | None = None
    chunk_index: int | None = None
    source: str | None = None
    text: str
    metadata: dict[str, Any]


class DebugRetrieveResponse(BaseModel):
    query: str
    top_k: int
    namespace: str
    embedding_model: str
    chunks: list[RetrieveChunk]
    latency_ms: int


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/pinecone")
def pinecone_health() -> JSONResponse:
    """Debug/health endpoint to confirm Pinecone configuration and reachability."""
    status = check_pinecone_health()
    return JSONResponse(
        status_code=200 if status["ok"] else 503,
        content=status,
    )


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def compute_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    input_per_1k, output_per_1k = MODEL_PRICES_PER_1K.get(
        model, MODEL_PRICES_PER_1K[DEFAULT_MODEL]
    )
    return (prompt_tokens / 1000 * input_per_1k) + (
        completion_tokens / 1000 * output_per_1k
    )


def usage_counts(completion) -> tuple[int, int, int]:
    usage = completion.usage
    if usage is None:
        return 0, 0, 0
    return usage.total_tokens, usage.prompt_tokens, usage.completion_tokens


def call_structured_model(question: str, model: ModelName) -> tuple[Answer, int, int, int]:
    completion = get_client().chat.completions.parse(
        model=model,
        messages=[{"role": "user", "content": question}],
        response_format=Answer,
    )

    parsed = completion.choices[0].message.parsed
    if parsed is None:
        raise ValueError("Model returned no parseable structured output")

    total_tokens, prompt_tokens, completion_tokens = usage_counts(completion)
    return parsed, total_tokens, prompt_tokens, completion_tokens


def call_malformed_json_once(question: str, model: ModelName) -> tuple[str, int, int, int]:
    """Demo-only path: force one malformed response so students can see retry."""

    completion = get_client().chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": (
                    f"{question}\n\n"
                    "Reply with ONLY JSON using keys answer, confidence, sources_needed. "
                    "Set confidence to the string 'very high' instead of a number."
                ),
            }
        ],
    )

    raw = completion.choices[0].message.content or ""
    total_tokens, prompt_tokens, completion_tokens = usage_counts(completion)
    return raw, total_tokens, prompt_tokens, completion_tokens


def build_grounding_prompt(question: str, matches: list[dict[str, Any]]) -> str:
    """Format retrieved chunks and grounding rules into the generation prompt."""
    if not matches:
        context = "(No relevant chunks retrieved.)"
    else:
        sections: list[str] = []
        for idx, match in enumerate(matches, start=1):
            metadata = match.get("metadata") or {}
            doc_id = metadata.get("document_id") or "unknown"
            source = metadata.get("source") or ""
            score = match.get("score", 0.0)
            chunk_text = match.get("text", "")
            header = (
                f"[Chunk {idx}] chunk_id={match['id']} | document_id={doc_id}"
                + (f" | source={source}" if source else "")
                + f" | score={score:.4f}"
            )
            sections.append(f"{header}\n{chunk_text}")
        context = "\n\n---\n\n".join(sections)

    return GROUNDING_PROMPT_TEMPLATE.format(context=context, question=question)


@app.post("/ask")
def ask(body: AskRequest) -> AskResponse:
    clean_question = body.question.strip()
    if not clean_question:
        raise HTTPException(
            status_code=400,
            detail="Invalid input: 'question' must be a non-empty string.",
        )

    model = body.model or DEFAULT_MODEL
    last_error: str | None = None
    attempts: list[AttemptResult] = []
    total_tokens_used = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    start = time.perf_counter()

    retrieval = _search_vector_store(
        query_text=clean_question,
        top_k=body.top_k,
        namespace=body.namespace,
    )
    matches = retrieval["matches"]
    retrieved_chunk_ids = [match["id"] for match in matches]
    grounded_prompt = build_grounding_prompt(clean_question, matches)

    for attempt in range(2):
        try:
            if body.force_bad and attempt == 0:
                raw, tokens_used, prompt_tokens, completion_tokens = call_malformed_json_once(
                    grounded_prompt, model
                )
                total_tokens_used += tokens_used
                total_prompt_tokens += prompt_tokens
                total_completion_tokens += completion_tokens

                try:
                    answer = Answer.model_validate_json(raw)
                except ValidationError as exc:
                    last_error = str(exc)
                    attempts.append(
                        AttemptResult(
                            attempt=attempt + 1,
                            step="forced_bad_json",
                            ok=False,
                            message="Validation failed, so the endpoint retries with structured output.",
                            raw_output=raw,
                            validation_error=str(exc),
                        )
                    )
                    continue

                attempts.append(
                    AttemptResult(
                        attempt=attempt + 1,
                        step="forced_bad_json",
                        ok=True,
                        message="Unexpectedly passed validation.",
                        raw_output=raw,
                    )
                )
            else:
                answer, tokens_used, prompt_tokens, completion_tokens = call_structured_model(
                    grounded_prompt, model
                )
                total_tokens_used += tokens_used
                total_prompt_tokens += prompt_tokens
                total_completion_tokens += completion_tokens
                attempts.append(
                    AttemptResult(
                        attempt=attempt + 1,
                        step="structured_output",
                        ok=True,
                        message="Structured output matched the Answer schema.",
                    )
                )

            latency_ms = int((time.perf_counter() - start) * 1000)
            cost_usd = compute_cost_usd(
                model, total_prompt_tokens, total_completion_tokens
            )
            return AskResponse(
                answer=answer,
                tokens_used=total_tokens_used,
                model=model,
                latency_ms=latency_ms,
                cost_usd=round(cost_usd, 6),
                attempts=attempts,
                retrieved_chunk_ids=retrieved_chunk_ids,
            )
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            attempts.append(
                AttemptResult(
                    attempt=attempt + 1,
                    step="structured_output",
                    ok=False,
                    message="Structured output failed validation.",
                    validation_error=str(exc),
                )
            )

    raise HTTPException(
        status_code=502,
        detail=f"Model response failed schema validation after retry: {last_error}",
    )


# Example curl request:
#   curl -s -X POST http://127.0.0.1:8000/ingest \
#     -H "Content-Type: application/json" \
#     -d '{"document_id": "rag-notes-1", "text": "Retrieval-Augmented Generation retrieves relevant chunks before answering.", "metadata": {"source": "rag_notes.md"}}'
@app.post("/ingest")
def ingest(body: IngestRequest) -> IngestResponse:
    if not body.document_id.strip():
        raise HTTPException(
            status_code=400,
            detail="Invalid input: 'document_id' must be a non-empty string.",
        )
    if not body.text.strip():
        raise HTTPException(
            status_code=400,
            detail="Invalid input: 'text' must be a non-empty string.",
        )

    try:
        result = ingest_document(
            document_id=body.document_id,
            text=body.text,
            source=body.source,
            metadata=body.metadata,
            chunk_size=body.chunk_size,
            chunk_overlap=body.chunk_overlap,
            namespace=body.namespace,
            openai_client=get_client(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Pinecone ingest failed: {exc}",
        ) from exc

    return IngestResponse(**result)


def _search_vector_store(
    query_text: str,
    top_k: int,
    namespace: str | None = None,
    filter_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run vector-store similarity search with unified FastAPI error mapping."""
    try:
        return query_similar(
            query_text=query_text,
            top_k=top_k,
            namespace=namespace,
            filter_metadata=filter_metadata,
            openai_client=get_client(),
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Pinecone query failed: {exc}",
        ) from exc


@app.post("/query")
def query(body: QueryRequest) -> QueryResponse:
    start = time.perf_counter()
    result = _search_vector_store(
        query_text=body.query,
        top_k=body.top_k,
        namespace=body.namespace,
        filter_metadata=body.filter,
    )
    latency_ms = int((time.perf_counter() - start) * 1000)
    return QueryResponse(
        matches=[QueryMatch(**m) for m in result["matches"]],
        namespace=result["namespace"],
        embedding_model=result["embedding_model"],
        latency_ms=latency_ms,
    )


# Example curl request:
#   curl -s "http://127.0.0.1:8000/debug/retrieve?q=What%20is%20RAG%3F"
@app.get("/debug/retrieve")
def debug_retrieve(
    q: str = Query(default="", description="Question to embed and search against Pinecone."),
    top_k: int = Query(default=5, ge=1, le=50),
    namespace: str | None = Query(default=None),
) -> DebugRetrieveResponse:
    """Embed the question and return top-k chunks + scores without calling the LLM."""
    clean_query = q.strip()
    if not clean_query:
        raise HTTPException(
            status_code=400,
            detail="Invalid input: query parameter 'q' must be a non-empty string.",
        )

    start = time.perf_counter()
    result = _search_vector_store(
        query_text=clean_query,
        top_k=top_k,
        namespace=namespace,
    )
    latency_ms = int((time.perf_counter() - start) * 1000)

    chunks: list[RetrieveChunk] = []
    for match in result["matches"]:
        metadata = match.get("metadata") or {}
        raw_chunk_index = metadata.get("chunk_index")
        chunk_index = (
            int(raw_chunk_index)
            if isinstance(raw_chunk_index, (int, float)) and not isinstance(raw_chunk_index, bool)
            else None
        )
        raw_doc_id = metadata.get("document_id")
        raw_source = metadata.get("source")
        chunks.append(
            RetrieveChunk(
                id=match["id"],
                score=match["score"],
                document_id=str(raw_doc_id) if raw_doc_id is not None else None,
                chunk_index=chunk_index,
                source=str(raw_source) if raw_source is not None else None,
                text=match["text"],
                metadata=metadata,
            )
        )

    return DebugRetrieveResponse(
        query=clean_query,
        top_k=top_k,
        namespace=result["namespace"],
        embedding_model=result["embedding_model"],
        chunks=chunks,
        latency_ms=latency_ms,
    )
