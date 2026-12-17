"""Pinecone vector store and OpenAI embedding helpers.

Supports both Pinecone document-schema indexes (2026-07+ Documents API) and
legacy vector-only indexes (Vectors API).

Configuration is read from environment variables:
  - OPENAI_API_KEY: OpenAI API key for generating embeddings.
  - OPENAI_EMBEDDING_MODEL: Optional override (defaults to text-embedding-3-small).
  - PINECONE_API_KEY: Pinecone API key.
  - PINECONE_INDEX_NAME: Target Pinecone index name.
  - PINECONE_HOST: Optional direct index host URL (skips describe_index lookup).
  - PINECONE_NAMESPACE: Optional default namespace for upsert and query calls.
  - CHUNK_SIZE: Default RecursiveCharacterTextSplitter chunk size (default: 800).
  - CHUNK_OVERLAP: Default RecursiveCharacterTextSplitter chunk overlap (default: 100).
"""

import os
import uuid
from dataclasses import dataclass
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pinecone import DenseVectorQuery, EmbedQuery, Pinecone
from pinecone.models.indexes.schema import DenseVectorField, StringField

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_DOCUMENT_NAMESPACE = "default"
_RESERVED_VECTOR_FIELDS = {"_values", "_sparse_values"}

_openai_client: OpenAI | None = None
_pinecone_client: Pinecone | None = None
_index_info_cache: dict[tuple[str, str], "IndexSchemaInfo"] = {}


@dataclass(frozen=True)
class IndexSchemaInfo:
    """Resolved Pinecone index mode and relevant schema field names."""

    mode: str  # "documents" | "vectors"
    host: str | None = None
    embed_field: str | None = None
    embed_model: str | None = None
    dense_vector_field: str | None = None
    text_fields: tuple[str, ...] = ()


def get_embedding_model() -> str:
    """Return the embedding model used for both ingestion and querying."""
    return os.getenv("OPENAI_EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL


def get_default_namespace(mode: str = "vectors") -> str:
    """Return the configured default Pinecone namespace.

    Document-schema indexes require a non-empty namespace, so ``"default"`` is
    used when ``PINECONE_NAMESPACE`` is unset.
    """
    configured = os.getenv("PINECONE_NAMESPACE", "").strip()
    if configured:
        return configured
    return DEFAULT_DOCUMENT_NAMESPACE if mode == "documents" else ""


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}.") from exc


def get_chunk_config(
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> tuple[int, int]:
    """Resolve and validate chunk_size and chunk_overlap from args or env vars."""
    resolved_size = (
        chunk_size
        if chunk_size is not None
        else _parse_int_env("CHUNK_SIZE", DEFAULT_CHUNK_SIZE)
    )
    resolved_overlap = (
        chunk_overlap
        if chunk_overlap is not None
        else _parse_int_env("CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP)
    )
    if resolved_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if resolved_overlap < 0:
        raise ValueError("chunk_overlap must be 0 or greater.")
    if resolved_overlap >= resolved_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")
    return resolved_size, resolved_overlap


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[str]:
    """Split text into chunks using RecursiveCharacterTextSplitter."""
    resolved_size, resolved_overlap = get_chunk_config(chunk_size, chunk_overlap)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=resolved_size,
        chunk_overlap=resolved_overlap,
    )
    return [chunk for chunk in splitter.split_text(text) if chunk.strip()]


def _get_openai_client(openai_client: OpenAI | None = None) -> OpenAI:
    global _openai_client
    if openai_client is not None:
        return openai_client
    if _openai_client is None:
        if not os.getenv("OPENAI_API_KEY", "").strip():
            raise RuntimeError("OPENAI_API_KEY is not set.")
        _openai_client = OpenAI()
    return _openai_client


def get_pinecone_client() -> Pinecone:
    """Return a lazily initialized Pinecone client configured via PINECONE_API_KEY."""
    global _pinecone_client
    api_key = os.getenv("PINECONE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY is not set.")
    if _pinecone_client is None:
        _pinecone_client = Pinecone(api_key=api_key)
    return _pinecone_client


def _schema_info_from_model(index_model: Any) -> IndexSchemaInfo:
    schema = getattr(index_model, "schema", None)
    fields = getattr(schema, "fields", None) or {}
    host = getattr(index_model, "host", None)

    if not fields or set(fields.keys()) <= _RESERVED_VECTOR_FIELDS:
        return IndexSchemaInfo(mode="vectors", host=host)

    embed_field: str | None = None
    embed_model: str | None = None
    dense_vector_field: str | None = None
    text_fields: list[str] = []

    for name, field in fields.items():
        if isinstance(field, StringField):
            text_fields.append(name)
            if field.embed is not None and embed_field is None:
                embed_field = name
                embed_model = getattr(field.embed, "model", None)
        elif isinstance(field, DenseVectorField) and dense_vector_field is None:
            dense_vector_field = name

    return IndexSchemaInfo(
        mode="documents",
        host=host,
        embed_field=embed_field,
        embed_model=embed_model,
        dense_vector_field=dense_vector_field,
        text_fields=tuple(text_fields),
    )


def get_index_schema_info() -> IndexSchemaInfo:
    """Describe and cache whether the configured Pinecone index uses documents or vectors."""
    pc = get_pinecone_client()
    index_name = os.getenv("PINECONE_INDEX_NAME", "").strip()
    host = os.getenv("PINECONE_HOST", "").strip()
    if not index_name and not host:
        raise RuntimeError("Set PINECONE_INDEX_NAME (or PINECONE_HOST) in the environment.")

    cache_key = (index_name, host)
    if cache_key in _index_info_cache:
        return _index_info_cache[cache_key]

    index_model = None
    if index_name:
        index_model = pc.indexes.describe(index_name)
    elif host:
        normalized = host.removeprefix("https://").removeprefix("http://").rstrip("/")
        for candidate in pc.indexes.list():
            cand_host = (getattr(candidate, "host", "") or "").removeprefix("https://").removeprefix("http://").rstrip("/")
            if cand_host == normalized:
                index_model = candidate
                break

    info = (
        _schema_info_from_model(index_model)
        if index_model is not None
        else IndexSchemaInfo(mode="vectors", host=host or None)
    )
    _index_info_cache[cache_key] = info
    return info


def get_pinecone_index(host_override: str | None = None):
    """Return a handle to the configured Pinecone index."""
    pc = get_pinecone_client()
    index_name = os.getenv("PINECONE_INDEX_NAME", "").strip()
    host = os.getenv("PINECONE_HOST", "").strip() or (host_override or "").strip()
    if not index_name and not host:
        raise RuntimeError("Set PINECONE_INDEX_NAME (or PINECONE_HOST) in the environment.")

    return pc.Index(name=index_name, host=host)


def embed_texts(
    texts: list[str], openai_client: OpenAI | None = None
) -> list[list[float]]:
    """Embed a list of strings using the configured OpenAI embedding model."""
    if not texts:
        return []
    client = _get_openai_client(openai_client)
    model = get_embedding_model()
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in response.data]


def embed_query(text: str, openai_client: OpenAI | None = None) -> list[float]:
    """Embed a single query string using the same embedding model as ingestion."""
    return embed_texts([text], openai_client=openai_client)[0]


def _resolve_namespace(namespace: str | None, mode: str) -> str:
    if namespace is None:
        return get_default_namespace(mode=mode)
    cleaned = namespace.strip()
    if not cleaned and mode == "documents":
        return get_default_namespace(mode="documents")
    return cleaned


def upsert_documents(
    documents: list[dict[str, Any]],
    namespace: str | None = None,
    openai_client: OpenAI | None = None,
) -> dict[str, Any]:
    """Embed and upsert documents into either a document-schema or vector Pinecone index."""
    if not documents:
        raise ValueError("documents must contain at least one item.")

    schema_info = get_index_schema_info()
    resolved_namespace = _resolve_namespace(namespace, schema_info.mode)
    index = get_pinecone_index(host_override=schema_info.host)
    ids = [str(doc.get("id") or uuid.uuid4()) for doc in documents]

    if schema_info.mode == "documents":
        records: list[dict[str, Any]] = []
        if schema_info.embed_field and not schema_info.dense_vector_field:
            # Integrated-embedding document schema (e.g. chunk_text with text-embedding-3-small).
            # Pinecone embeds the schema's embed_field server-side on upsert.
            for doc_id, doc in zip(ids, documents):
                metadata = dict(doc.get("metadata") or {})
                record: dict[str, Any] = {
                    "_id": doc_id,
                    schema_info.embed_field: doc["text"],
                    **metadata,
                }
                if "title" in schema_info.text_fields and "title" not in record:
                    title_fallback = (
                        metadata.get("source")
                        or metadata.get("document_id")
                        or doc_id
                    )
                    if title_fallback:
                        record["title"] = str(title_fallback)
                records.append(record)
            embedding_model = schema_info.embed_model or get_embedding_model()
        else:
            vector_field = schema_info.dense_vector_field
            if not vector_field:
                raise RuntimeError(
                    "Document index schema has neither an embed string field nor a dense_vector field."
                )
            embeddings = embed_texts(
                [doc["text"] for doc in documents],
                openai_client=openai_client,
            )
            for doc_id, doc, embedding in zip(ids, documents, embeddings):
                metadata = dict(doc.get("metadata") or {})
                metadata.setdefault("text", doc["text"])
                records.append(
                    {
                        "_id": doc_id,
                        vector_field: embedding,
                        **metadata,
                    }
                )
            embedding_model = get_embedding_model()

        response = index.documents.upsert(
            namespace=resolved_namespace,
            documents=records,
        )
        upserted_count = getattr(response, "upserted_count", len(records))
        return {
            "upserted_count": upserted_count,
            "ids": ids,
            "namespace": resolved_namespace,
            "embedding_model": embedding_model,
        }

    embeddings = embed_texts(
        [doc["text"] for doc in documents],
        openai_client=openai_client,
    )
    vectors: list[dict[str, Any]] = []
    for doc_id, doc, embedding in zip(ids, documents, embeddings):
        metadata = dict(doc.get("metadata") or {})
        metadata["text"] = doc["text"]
        vectors.append(
            {
                "id": doc_id,
                "values": embedding,
                "metadata": metadata,
            }
        )

    response = index.upsert(vectors=vectors, namespace=resolved_namespace)
    upserted_count = getattr(response, "upserted_count", len(vectors))
    return {
        "upserted_count": upserted_count,
        "ids": ids,
        "namespace": resolved_namespace,
        "embedding_model": get_embedding_model(),
    }


def ingest_document(
    document_id: str,
    text: str,
    source: str | None = None,
    metadata: dict[str, Any] | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    namespace: str | None = None,
    openai_client: OpenAI | None = None,
) -> dict[str, Any]:
    """Chunk a document, embed chunks with text-embedding-3-small, and upsert to Pinecone."""
    clean_doc_id = document_id.strip()
    if not clean_doc_id:
        raise ValueError("document_id must not be empty.")
    if not text.strip():
        raise ValueError("text must not be empty.")

    base_metadata = dict(metadata or {})
    resolved_source = (source or "").strip() or str(base_metadata.get("source") or "").strip()

    chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        raise ValueError("text produced no non-empty chunks.")

    chunk_docs = []
    for chunk_index, chunk in enumerate(chunks):
        chunk_metadata = {
            **base_metadata,
            "document_id": clean_doc_id,
            "chunk_index": chunk_index,
            "source": resolved_source,
        }
        chunk_docs.append(
            {
                "id": f"{clean_doc_id}::chunk_{chunk_index}",
                "text": chunk,
                "metadata": chunk_metadata,
            }
        )

    result = upsert_documents(
        documents=chunk_docs,
        namespace=namespace,
        openai_client=openai_client,
    )
    return {
        "document_id": clean_doc_id,
        "chunks_indexed": result["upserted_count"],
        "status": "indexed",
    }


def query_similar(
    query_text: str,
    top_k: int = 5,
    namespace: str | None = None,
    filter_metadata: dict[str, Any] | None = None,
    openai_client: OpenAI | None = None,
) -> dict[str, Any]:
    """Query Pinecone using either the Documents API or Vectors API based on index schema."""
    schema_info = get_index_schema_info()
    resolved_namespace = _resolve_namespace(namespace, schema_info.mode)
    index = get_pinecone_index(host_override=schema_info.host)

    if schema_info.mode == "documents":
        if schema_info.embed_field and not schema_info.dense_vector_field:
            score_by = [EmbedQuery(field=schema_info.embed_field, query=query_text)]
            embedding_model = schema_info.embed_model or get_embedding_model()
        else:
            vector_field = schema_info.dense_vector_field
            if not vector_field:
                raise RuntimeError(
                    "Document index schema has neither an embed string field nor a dense_vector field."
                )
            query_vector = embed_query(query_text, openai_client=openai_client)
            score_by = [DenseVectorQuery(field=vector_field, values=query_vector)]
            embedding_model = get_embedding_model()

        search_kwargs: dict[str, Any] = {
            "namespace": resolved_namespace,
            "score_by": score_by,
            "top_k": top_k,
            "include_fields": ["*"],
        }
        if filter_metadata:
            search_kwargs["filter"] = filter_metadata

        results = index.documents.search(**search_kwargs)
        matches = []
        for match in getattr(results, "matches", []) or []:
            if hasattr(match, "to_dict"):
                doc_dict = match.to_dict()
            elif isinstance(getattr(match, "_data", None), dict):
                doc_dict = dict(match._data)
            else:
                doc_dict = dict(getattr(match, "metadata", None) or {})
            excluded = {"_id", "_score"}
            if schema_info.dense_vector_field:
                excluded.add(schema_info.dense_vector_field)
            metadata = {k: v for k, v in doc_dict.items() if k not in excluded}
            text_value = ""
            if schema_info.embed_field:
                text_value = str(metadata.get(schema_info.embed_field, "") or "")
            if not text_value:
                text_value = str(metadata.get("text", "") or "")
            matches.append(
                {
                    "id": match.id,
                    "score": float(match.score or 0.0),
                    "text": text_value,
                    "metadata": metadata,
                }
            )

        return {
            "matches": matches,
            "namespace": resolved_namespace,
            "embedding_model": embedding_model,
        }

    query_vector = embed_query(query_text, openai_client=openai_client)
    query_kwargs: dict[str, Any] = {
        "vector": query_vector,
        "top_k": top_k,
        "include_metadata": True,
        "namespace": resolved_namespace,
    }
    if filter_metadata:
        query_kwargs["filter"] = filter_metadata

    results = index.query(**query_kwargs)
    matches = []
    for match in getattr(results, "matches", []) or []:
        metadata = dict(getattr(match, "metadata", None) or {})
        matches.append(
            {
                "id": match.id,
                "score": match.score,
                "text": metadata.get("text", ""),
                "metadata": metadata,
            }
        )

    return {
        "matches": matches,
        "namespace": resolved_namespace,
        "embedding_model": get_embedding_model(),
    }


def check_pinecone_health() -> dict[str, Any]:
    """Verify Pinecone config, index schema mode, and reachability via describe_index_stats()."""
    index_name = os.getenv("PINECONE_INDEX_NAME", "").strip()
    host = os.getenv("PINECONE_HOST", "").strip()
    info: dict[str, Any] = {
        "ok": False,
        "index_name": index_name or None,
        "host_configured": bool(host),
        "namespace": get_default_namespace(),
        "embedding_model": get_embedding_model(),
    }

    try:
        schema_info = get_index_schema_info()
        index = get_pinecone_index(host_override=schema_info.host)
        stats = index.describe_index_stats()
        namespaces = {
            ns: getattr(summary, "vector_count", 0)
            for ns, summary in (getattr(stats, "namespaces", None) or {}).items()
        }
        info.update(
            {
                "ok": True,
                "mode": schema_info.mode,
                "namespace": get_default_namespace(mode=schema_info.mode),
                "embed_field": schema_info.embed_field,
                "dense_vector_field": schema_info.dense_vector_field,
                "embedding_model": schema_info.embed_model or get_embedding_model(),
                "dimension": getattr(stats, "dimension", None),
                "total_vector_count": getattr(stats, "total_vector_count", None),
                "namespaces": namespaces,
            }
        )
    except Exception as exc:
        info["error"] = str(exc)

    return info
