"""Minimal Streamlit UI for the RAG FastAPI service (`/ingest` and `/ask`).

The FastAPI backend is the single source of truth for chunking, embeddings,
retrieval, grounding, and generation.

Run:
  streamlit run streamlit-ui.py
"""

import json
import os
import re

import httpx
import streamlit as st
from dotenv import load_dotenv

MODELS = ["gpt-4o-mini", "gpt-4o", "o3-mini"]
CITATION_PATTERN = re.compile(r"\[([^\[\]]+)\]")


def get_default_api_base_url() -> str:
    """Return API_BASE_URL from env/.env, falling back to local FastAPI."""
    load_dotenv()
    return os.getenv("API_BASE_URL", "http://127.0.0.1:8000").strip() or "http://127.0.0.1:8000"


def build_ingest_payload(document_id: str, text: str, source: str = "") -> dict:
    """Build the JSON payload for POST /ingest."""
    payload: dict = {
        "document_id": document_id,
        "text": text,
    }
    clean_source = source.strip()
    if clean_source:
        payload["metadata"] = {"source": clean_source}
    return payload


def build_ask_payload(
    question: str,
    model: str,
    top_k: int = 5,
    force_bad: bool = False,
) -> dict:
    """Build the JSON payload for POST /ask."""
    return {
        "question": question,
        "model": model,
        "top_k": top_k,
        "force_bad": force_bad,
    }


def extract_citations(answer_text: str) -> list[str]:
    """Extract unique bracketed [document_id] citations in appearance order."""
    seen: set[str] = set()
    citations: list[str] = []
    for match in CITATION_PATTERN.findall(answer_text or ""):
        cleaned = match.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            citations.append(cleaned)
    return citations


def is_refusal_response(data: dict) -> bool:
    """Detect whether the /ask response represents an insufficient-context refusal."""
    answer_obj = data.get("answer")
    if not isinstance(answer_obj, dict):
        return False

    answer_text = str(answer_obj.get("answer", "")).lower()
    confidence = answer_obj.get("confidence")
    sources_needed = answer_obj.get("sources_needed")
    retrieved_chunk_ids = data.get("retrieved_chunk_ids")

    if sources_needed is False and isinstance(confidence, (int, float)) and confidence <= 0.2:
        return True
    if "does not contain enough information" in answer_text:
        return True
    if isinstance(retrieved_chunk_ids, list) and len(retrieved_chunk_ids) == 0 and sources_needed is False:
        return True
    return False


def call_json(method: str, url: str, payload: dict | None = None) -> tuple[int, dict | str]:
    """Call a FastAPI endpoint and return (http_status, parsed_json_or_text)."""
    try:
        if method == "POST":
            response = httpx.post(url, json=payload, timeout=120.0)
        else:
            response = httpx.get(url, timeout=10.0)

        try:
            return response.status_code, response.json()
        except json.JSONDecodeError:
            return response.status_code, response.text
    except httpx.ConnectError:
        return 0, {"error": f"Cannot reach {url}. Start the API server or check API base URL."}
    except httpx.HTTPError as exc:
        return 0, {"error": str(exc)}


def render_error(status: int, data: dict | str) -> None:
    if isinstance(data, dict):
        detail = data.get("detail") or data.get("error") or json.dumps(data)
    else:
        detail = str(data)
    prefix = f"HTTP {status}" if status else "Connection error"
    st.error(f"{prefix}: {detail}")


def render_attempts(data: dict | str) -> None:
    if not isinstance(data, dict):
        return

    attempts = data.get("attempts", [])
    if not attempts:
        return

    st.markdown("### Attempts")
    for attempt in attempts:
        status = "passed" if attempt.get("ok") else "failed"
        title = f"Attempt {attempt.get('attempt')}: {attempt.get('step')} ({status})"
        with st.expander(title, expanded=not attempt.get("ok", True)):
            st.write(attempt.get("message"))
            if attempt.get("raw_output"):
                st.markdown("**Raw model output**")
                st.code(attempt["raw_output"], language="json")
            if attempt.get("validation_error"):
                st.markdown("**Validation error**")
                st.code(attempt["validation_error"], language="text")


def render_ask_response(status: int, data: dict | str) -> None:
    if status == 0 or status >= 400 or not isinstance(data, dict) or "error" in data:
        render_error(status, data)
        if isinstance(data, dict):
            with st.expander("Raw JSON"):
                st.json(data)
        return

    answer = data.get("answer")
    if isinstance(answer, dict):
        answer_text = str(answer.get("answer", ""))
        refusal = is_refusal_response(data)
        citations = extract_citations(answer_text)
        retrieved_ids = data.get("retrieved_chunk_ids") or []

        st.markdown("### Answer")
        if refusal:
            st.warning("**Refusal (insufficient context):** The API declined to answer from the available documents.")
        st.write(answer_text)

        st.markdown("### Citations & Retrieved Chunks")
        cit_col, chunk_col = st.columns(2)
        with cit_col:
            st.markdown("**Cited `document_id`s**")
            if citations:
                st.write(", ".join(f"`{c}`" for c in citations))
            else:
                st.caption("None cited in answer")
        with chunk_col:
            st.markdown("**Retrieved chunk IDs**")
            if retrieved_ids:
                st.write(", ".join(f"`{cid}`" for cid in retrieved_ids))
            else:
                st.caption("No chunks retrieved")

        st.caption(
            f"confidence: {answer.get('confidence')} | "
            f"sources_needed: {answer.get('sources_needed')}"
        )

    metric_cols = st.columns(4)
    metric_cols[0].metric("Model", str(data.get("model", "-")))
    metric_cols[1].metric("Tokens", str(data.get("tokens_used", "-")))
    metric_cols[2].metric("Latency", f"{data.get('latency_ms', '-')} ms")
    metric_cols[3].metric("Cost", f"${data.get('cost_usd', '-')}")

    render_attempts(data)
    with st.expander("Raw JSON"):
        st.json(data)


def main() -> None:
    st.set_page_config(page_title="RAG Demo UI", layout="centered")
    st.title("RAG Demo UI (`/ingest` + `/ask`)")
    st.caption(
        "Thin Streamlit client calling your FastAPI RAG service. "
        "Chunking, embeddings, retrieval, and grounding all run on the API."
    )

    default_base_url = get_default_api_base_url()
    base_url = st.sidebar.text_input(
        "API base URL",
        default_base_url,
        help="Set API_BASE_URL in the environment (or .env) or paste your Render URL here.",
    ).rstrip("/")

    st.sidebar.markdown("### Service Health")
    if st.sidebar.button("Check API health"):
        status, data = call_json("GET", f"{base_url}/health")
        st.sidebar.markdown(f"**HTTP {status}**" if status else "**Not connected**")
        st.sidebar.json(data)
    if st.sidebar.button("Check Pinecone health"):
        status, data = call_json("GET", f"{base_url}/health/pinecone")
        st.sidebar.markdown(f"**HTTP {status}**" if status else "**Not connected**")
        st.sidebar.json(data)

    st.sidebar.markdown("### Run locally")
    st.sidebar.code("streamlit run streamlit-ui.py", language="bash")

    st.header("1. Ingest Document (`POST /ingest`)")
    with st.form("ingest_form"):
        col_id, col_source = st.columns(2)
        with col_id:
            document_id = st.text_input("Document ID", placeholder="e.g. handbook-pto-1")
        with col_source:
            source = st.text_input("Source filename (optional)", placeholder="e.g. handbook.md")
        doc_text = st.text_area(
            "Document text",
            placeholder="Paste document text to chunk, embed, and index...",
            height=150,
        )
        ingest_submitted = st.form_submit_button("Ingest Document")

    if ingest_submitted:
        ingest_payload = build_ingest_payload(document_id, doc_text, source)
        with st.spinner("Calling POST /ingest..."):
            status, data = call_json("POST", f"{base_url}/ingest", ingest_payload)
        if status == 200 and isinstance(data, dict):
            st.success(
                f"Indexed `{data.get('chunks_indexed')}` chunk(s) for "
                f"`{data.get('document_id')}` (status: `{data.get('status')}`)."
            )
            with st.expander("Raw JSON"):
                st.json(data)
        else:
            render_error(status, data)
            if isinstance(data, dict):
                with st.expander("Raw JSON"):
                    st.json(data)

    st.divider()

    st.header("2. Ask a Question (`POST /ask`)")
    with st.form("ask_form"):
        question = st.text_area(
            "Question",
            "What is our PTO policy?",
            height=100,
        )
        col_model, col_k = st.columns(2)
        with col_model:
            model = st.selectbox("Model", MODELS, index=0)
        with col_k:
            top_k = st.number_input("Top-k chunks", min_value=1, max_value=50, value=5, step=1)
        force_bad = st.checkbox(
            "Force a bad first response to demo validation + retry",
            value=False,
        )
        ask_submitted = st.form_submit_button("Ask", type="primary")

    if ask_submitted:
        ask_payload = build_ask_payload(question, model, int(top_k), force_bad)
        with st.spinner("Calling POST /ask..."):
            status, data = call_json("POST", f"{base_url}/ask", ask_payload)
        render_ask_response(status, data)


if __name__ == "__main__":
    main()
