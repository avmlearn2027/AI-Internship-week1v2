"""Unit tests for Pinecone vector store (documents & vectors APIs), chunking, and routes."""

import importlib.util
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from pinecone import DenseVectorQuery, Document, EmbedQuery
from pinecone.models.indexes.schema import (
    DenseVectorField,
    FieldEmbedConfig,
    IndexSchema,
    StringField,
)

import main
import vector_store


class VectorStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        vector_store._openai_client = None
        vector_store._pinecone_client = None
        vector_store._index_info_cache.clear()
        main._client = None

    def test_default_embedding_model_is_text_embedding_3_small(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(vector_store.get_embedding_model(), "text-embedding-3-small")

    def test_health_reports_missing_pinecone_config(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            status = vector_store.check_pinecone_health()
        self.assertFalse(status["ok"])
        self.assertIn("PINECONE_API_KEY", status["error"])

    def test_health_endpoint_returns_200_for_document_schema_index(self) -> None:
        fake_index = MagicMock()
        fake_index.describe_index_stats.return_value = SimpleNamespace(
            dimension=1536,
            total_vector_count=42,
            namespaces={"default": SimpleNamespace(vector_count=42)},
        )
        doc_schema = vector_store.IndexSchemaInfo(
            mode="documents",
            host="https://example.svc.pinecone.io",
            embed_field="chunk_text",
            embed_model="text-embedding-3-small",
            text_fields=("title", "chunk_text"),
        )

        with patch.dict(
            os.environ,
            {
                "PINECONE_API_KEY": "pc-test-key",
                "PINECONE_INDEX_NAME": "handbook-index",
            },
            clear=True,
        ), patch("vector_store.get_index_schema_info", return_value=doc_schema), patch(
            "vector_store.get_pinecone_index", return_value=fake_index
        ):
            client = TestClient(main.app)
            resp = client.get("/health/pinecone")

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["mode"], "documents")
        self.assertEqual(body["namespace"], "default")
        self.assertEqual(body["embed_field"], "chunk_text")
        self.assertEqual(body["dimension"], 1536)
        self.assertEqual(body["total_vector_count"], 42)
        self.assertEqual(body["embedding_model"], "text-embedding-3-small")

    def test_ingest_rejects_empty_input_with_400(self) -> None:
        client = TestClient(main.app)

        for payload in [
            {"document_id": "doc-1", "text": ""},
            {"document_id": "doc-1", "text": "   \n\t  "},
            {"document_id": "", "text": "Some content"},
            {"document_id": "   ", "text": "Some content"},
            {},
            {"document_id": "doc-1", "text": "Some content", "chunk_size": 100, "chunk_overlap": 100},
        ]:
            resp = client.post("/ingest", json=payload)
            self.assertEqual(resp.status_code, 400, f"Expected 400 for {payload}, got {resp.status_code}")
            self.assertIn("detail", resp.json())

    def test_ingest_and_query_document_schema_integrated_embed(self) -> None:
        long_text = " ".join(
            f"Sentence number {i} about retrieval augmented generation." for i in range(45)
        )
        index_model = SimpleNamespace(
            host="https://handbook.svc.pinecone.io",
            schema=IndexSchema(
                fields={
                    "title": StringField(store_text=True),
                    "chunk_text": StringField(
                        store_text=True,
                        embed=FieldEmbedConfig(
                            model="text-embedding-3-small",
                            dimension=1536,
                            metric="cosine",
                        ),
                    ),
                }
            ),
        )
        fake_pc = MagicMock()
        fake_pc.indexes.describe.return_value = index_model

        fake_index = MagicMock()
        fake_index.documents.upsert.side_effect = lambda namespace, documents: SimpleNamespace(
            upserted_count=len(documents)
        )
        fake_index.documents.search.return_value = SimpleNamespace(
            matches=[
                Document(
                    {
                        "_id": "rag-guide::chunk_0",
                        "_score": 0.95,
                        "chunk_text": "Sentence number 0 about retrieval augmented generation.",
                        "document_id": "rag-guide",
                        "chunk_index": 0,
                        "source": "rag_guide.md",
                    }
                )
            ]
        )
        fake_pc.Index.return_value = fake_index

        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-test",
                "PINECONE_API_KEY": "pc-test-key",
                "PINECONE_INDEX_NAME": "handbook-index",
                "CHUNK_SIZE": "300",
                "CHUNK_OVERLAP": "50",
            },
            clear=True,
        ), patch("vector_store.get_pinecone_client", return_value=fake_pc), patch(
            "main.get_client", return_value=MagicMock()
        ):
            client = TestClient(main.app)
            ingest_resp = client.post(
                "/ingest",
                json={
                    "document_id": "rag-guide",
                    "text": long_text,
                    "metadata": {"source": "rag_guide.md"},
                },
            )
            query_resp = client.post("/query", json={"query": "What is RAG?", "top_k": 3})

        self.assertEqual(ingest_resp.status_code, 200)
        ingest_body = ingest_resp.json()
        self.assertEqual(ingest_body["document_id"], "rag-guide")
        self.assertEqual(ingest_body["status"], "indexed")
        self.assertGreater(ingest_body["chunks_indexed"], 1)

        upsert_kwargs = fake_index.documents.upsert.call_args.kwargs
        self.assertEqual(upsert_kwargs["namespace"], "default")
        docs = upsert_kwargs["documents"]
        self.assertEqual(len(docs), ingest_body["chunks_indexed"])
        for idx, doc in enumerate(docs):
            self.assertEqual(doc["_id"], f"rag-guide::chunk_{idx}")
            self.assertEqual(doc["document_id"], "rag-guide")
            self.assertEqual(doc["chunk_index"], idx)
            self.assertEqual(doc["source"], "rag_guide.md")
            self.assertTrue(doc["chunk_text"])

        self.assertEqual(query_resp.status_code, 200)
        query_body = query_resp.json()
        self.assertEqual(query_body["namespace"], "default")
        self.assertEqual(query_body["embedding_model"], "text-embedding-3-small")
        self.assertEqual(query_body["matches"][0]["id"], "rag-guide::chunk_0")
        search_kwargs = fake_index.documents.search.call_args.kwargs
        self.assertIsInstance(search_kwargs["score_by"][0], EmbedQuery)
        self.assertEqual(search_kwargs["score_by"][0].field, "chunk_text")

    def test_ingest_and_query_document_schema_dense_vector(self) -> None:
        index_model = SimpleNamespace(
            host="https://dense-doc.svc.pinecone.io",
            schema=IndexSchema(
                fields={
                    "embedding": DenseVectorField(dimension=1536, metric="cosine"),
                }
            ),
        )
        fake_pc = MagicMock()
        fake_pc.indexes.describe.return_value = index_model

        fake_openai = MagicMock()
        fake_openai.embeddings.create.side_effect = [
            SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])]),
            SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2, 0.3])]),
        ]

        fake_index = MagicMock()
        fake_index.documents.upsert.side_effect = lambda namespace, documents: SimpleNamespace(
            upserted_count=len(documents)
        )
        fake_index.documents.search.return_value = SimpleNamespace(
            matches=[
                Document(
                    {
                        "_id": "doc-1::chunk_0",
                        "_score": 0.91,
                        "text": "Hello world",
                        "document_id": "doc-1",
                        "chunk_index": 0,
                        "source": "hello.txt",
                    }
                )
            ]
        )
        fake_pc.Index.return_value = fake_index

        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-test",
                "PINECONE_API_KEY": "pc-test-key",
                "PINECONE_INDEX_NAME": "dense-doc-index",
            },
            clear=True,
        ), patch("vector_store.get_pinecone_client", return_value=fake_pc), patch(
            "main.get_client", return_value=fake_openai
        ):
            client = TestClient(main.app)
            ingest_resp = client.post(
                "/ingest",
                json={"document_id": "doc-1", "text": "Hello world", "source": "hello.txt"},
            )
            query_resp = client.post("/query", json={"query": "hello", "top_k": 2})

        self.assertEqual(ingest_resp.status_code, 200)
        self.assertEqual(query_resp.status_code, 200)
        upsert_docs = fake_index.documents.upsert.call_args.kwargs["documents"]
        self.assertEqual(upsert_docs[0]["embedding"], [0.1, 0.2, 0.3])
        search_kwargs = fake_index.documents.search.call_args.kwargs
        self.assertIsInstance(search_kwargs["score_by"][0], DenseVectorQuery)
        self.assertEqual(search_kwargs["score_by"][0].field, "embedding")

    def test_ingest_and_query_legacy_vector_index(self) -> None:
        index_model = SimpleNamespace(
            host="https://legacy.svc.pinecone.io",
            schema=IndexSchema(
                fields={"_values": DenseVectorField(dimension=1536, metric="cosine")}
            ),
        )
        fake_pc = MagicMock()
        fake_pc.indexes.describe.return_value = index_model

        fake_openai = MagicMock()
        fake_openai.embeddings.create.side_effect = [
            SimpleNamespace(data=[SimpleNamespace(embedding=[0.4, 0.5, 0.6])]),
            SimpleNamespace(data=[SimpleNamespace(embedding=[0.4, 0.5, 0.6])]),
        ]

        fake_index = MagicMock()
        fake_index.upsert.side_effect = lambda vectors, namespace="": SimpleNamespace(
            upserted_count=len(vectors)
        )
        fake_index.query.return_value = SimpleNamespace(
            matches=[
                SimpleNamespace(
                    id="doc-2::chunk_0",
                    score=0.98,
                    metadata={
                        "text": "Legacy vector content",
                        "document_id": "doc-2",
                        "chunk_index": 0,
                        "source": "legacy.md",
                    },
                )
            ]
        )
        fake_pc.Index.return_value = fake_index

        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-test",
                "PINECONE_API_KEY": "pc-test-key",
                "PINECONE_INDEX_NAME": "legacy-index",
            },
            clear=True,
        ), patch("vector_store.get_pinecone_client", return_value=fake_pc), patch(
            "main.get_client", return_value=fake_openai
        ):
            client = TestClient(main.app)
            ingest_resp = client.post(
                "/ingest",
                json={"document_id": "doc-2", "text": "Legacy vector content", "source": "legacy.md"},
            )
            query_resp = client.post("/query", json={"query": "legacy", "top_k": 3})

        self.assertEqual(ingest_resp.status_code, 200)
        self.assertEqual(query_resp.status_code, 200)
        self.assertEqual(query_resp.json()["matches"][0]["id"], "doc-2::chunk_0")
        self.assertEqual(
            fake_openai.embeddings.create.call_args_list[0].kwargs["model"],
            "text-embedding-3-small",
        )
        self.assertEqual(
            fake_openai.embeddings.create.call_args_list[1].kwargs["model"],
            "text-embedding-3-small",
        )

    def test_debug_retrieve_rejects_empty_q_with_400(self) -> None:
        client = TestClient(main.app)
        for url in ["/debug/retrieve", "/debug/retrieve?q=", "/debug/retrieve?q=%20%20"]:
            resp = client.get(url)
            self.assertEqual(resp.status_code, 400, f"Expected 400 for {url}")
            self.assertIn("detail", resp.json())

    def test_debug_retrieve_returns_top_5_chunks_without_calling_llm(self) -> None:
        index_model = SimpleNamespace(
            host="https://dense-doc.svc.pinecone.io",
            schema=IndexSchema(
                fields={
                    "embedding": DenseVectorField(dimension=1536, metric="cosine"),
                }
            ),
        )
        fake_pc = MagicMock()
        fake_pc.indexes.describe.return_value = index_model

        fake_openai = MagicMock()
        fake_openai.embeddings.create.return_value = SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.2, 0.4, 0.6])]
        )

        fake_index = MagicMock()
        fake_index.documents.search.return_value = SimpleNamespace(
            matches=[
                Document(
                    {
                        "_id": f"handbook::chunk_{i}",
                        "_score": 0.9 - (i * 0.05),
                        "text": f"Chunk {i} content",
                        "document_id": "handbook",
                        "chunk_index": float(i),  # Pinecone returns numbers as floats
                        "source": "handbook.md",
                    }
                )
                for i in range(5)
            ]
        )
        fake_pc.Index.return_value = fake_index

        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-test",
                "PINECONE_API_KEY": "pc-test-key",
                "PINECONE_INDEX_NAME": "dense-doc-index",
            },
            clear=True,
        ), patch("vector_store.get_pinecone_client", return_value=fake_pc), patch(
            "main.get_client", return_value=fake_openai
        ):
            client = TestClient(main.app)
            resp = client.get("/debug/retrieve", params={"q": "How do I request PTO?"})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["query"], "How do I request PTO?")
        self.assertEqual(body["top_k"], 5)
        self.assertEqual(body["embedding_model"], "text-embedding-3-small")
        self.assertEqual(len(body["chunks"]), 5)
        self.assertEqual(body["chunks"][0]["document_id"], "handbook")
        self.assertEqual(body["chunks"][0]["chunk_index"], 0)
        self.assertAlmostEqual(body["chunks"][0]["score"], 0.9)

        search_kwargs = fake_index.documents.search.call_args.kwargs
        self.assertEqual(search_kwargs["top_k"], 5)
        fake_openai.embeddings.create.assert_called_once()
        fake_openai.chat.completions.parse.assert_not_called()
        fake_openai.chat.completions.create.assert_not_called()
        fake_openai.responses.create.assert_not_called()

    def test_ask_rejects_blank_question_with_400(self) -> None:
        client = TestClient(main.app)
        resp = client.post("/ask", json={"question": "   \n  "})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("detail", resp.json())

    def test_ask_uses_rag_grounding_prompt_preserves_tokens_cost_and_chunk_ids(self) -> None:
        index_model = SimpleNamespace(
            host="https://dense-doc.svc.pinecone.io",
            schema=IndexSchema(
                fields={
                    "embedding": DenseVectorField(dimension=1536, metric="cosine"),
                }
            ),
        )
        fake_pc = MagicMock()
        fake_pc.indexes.describe.return_value = index_model

        fake_openai = MagicMock()
        fake_openai.embeddings.create.return_value = SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.2, 0.4, 0.6])]
        )
        fake_openai.chat.completions.parse.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        parsed=main.Answer(
                            answer="Employees receive 20 days of PTO [pto-policy].",
                            confidence=0.95,
                            sources_needed=True,
                        )
                    )
                )
            ],
            usage=SimpleNamespace(total_tokens=250, prompt_tokens=200, completion_tokens=50),
        )

        fake_index = MagicMock()
        fake_index.documents.search.return_value = SimpleNamespace(
            matches=[
                Document(
                    {
                        "_id": "pto-policy::chunk_0",
                        "_score": 0.94,
                        "text": "Full-time employees receive 20 days of paid time off per year.",
                        "document_id": "pto-policy",
                        "chunk_index": 0.0,
                        "source": "handbook.md",
                    }
                ),
                Document(
                    {
                        "_id": "pto-policy::chunk_1",
                        "_score": 0.88,
                        "text": "Unused PTO carries over up to 5 days.",
                        "document_id": "pto-policy",
                        "chunk_index": 1.0,
                        "source": "handbook.md",
                    }
                ),
            ]
        )
        fake_pc.Index.return_value = fake_index

        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-test",
                "PINECONE_API_KEY": "pc-test-key",
                "PINECONE_INDEX_NAME": "dense-doc-index",
            },
            clear=True,
        ), patch("vector_store.get_pinecone_client", return_value=fake_pc), patch(
            "main.get_client", return_value=fake_openai
        ):
            client = TestClient(main.app)
            resp = client.post("/ask", json={"question": "How much PTO do employees get?"})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["retrieved_chunk_ids"], ["pto-policy::chunk_0", "pto-policy::chunk_1"])
        self.assertEqual(body["tokens_used"], 250)
        self.assertEqual(body["cost_usd"], 0.00006)
        self.assertEqual(body["model"], "gpt-4o-mini")
        self.assertEqual(body["answer"]["answer"], "Employees receive 20 days of PTO [pto-policy].")
        self.assertEqual(len(body["attempts"]), 1)

        search_kwargs = fake_index.documents.search.call_args.kwargs
        self.assertEqual(search_kwargs["top_k"], 5)

        parse_messages = fake_openai.chat.completions.parse.call_args.kwargs["messages"]
        prompt_sent = parse_messages[0]["content"]
        self.assertIn("Answer ONLY using facts explicitly stated", prompt_sent)
        self.assertIn("Cite the document_id", prompt_sent)
        self.assertIn("refuse", prompt_sent)
        self.assertIn("document_id=pto-policy", prompt_sent)
        self.assertIn("Full-time employees receive 20 days", prompt_sent)

    def test_ask_preserves_force_bad_retry_and_empty_retrieval(self) -> None:
        index_model = SimpleNamespace(
            host="https://handbook.svc.pinecone.io",
            schema=IndexSchema(
                fields={
                    "chunk_text": StringField(
                        store_text=True,
                        embed=FieldEmbedConfig(model="text-embedding-3-small", dimension=1536, metric="cosine"),
                    )
                }
            ),
        )
        fake_pc = MagicMock()
        fake_pc.indexes.describe.return_value = index_model

        fake_openai = MagicMock()
        fake_openai.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"answer": "bad", "confidence": "very high", "sources_needed": false}'
                    )
                )
            ],
            usage=SimpleNamespace(total_tokens=100, prompt_tokens=80, completion_tokens=20),
        )
        fake_openai.chat.completions.parse.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        parsed=main.Answer(
                            answer="The provided context does not contain enough information to answer the question.",
                            confidence=0.1,
                            sources_needed=False,
                        )
                    )
                )
            ],
            usage=SimpleNamespace(total_tokens=150, prompt_tokens=120, completion_tokens=30),
        )

        fake_index = MagicMock()
        fake_index.documents.search.return_value = SimpleNamespace(matches=[])
        fake_pc.Index.return_value = fake_index

        with patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "sk-test",
                "PINECONE_API_KEY": "pc-test-key",
                "PINECONE_INDEX_NAME": "handbook-index",
            },
            clear=True,
        ), patch("vector_store.get_pinecone_client", return_value=fake_pc), patch(
            "main.get_client", return_value=fake_openai
        ):
            client = TestClient(main.app)
            resp = client.post("/ask", json={"question": "What is the office Wi-Fi?", "force_bad": True})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["retrieved_chunk_ids"], [])
        self.assertEqual(body["tokens_used"], 250)
        self.assertEqual(len(body["attempts"]), 2)
        self.assertFalse(body["attempts"][0]["ok"])
        self.assertTrue(body["attempts"][1]["ok"])
        prompt_sent = fake_openai.chat.completions.parse.call_args.kwargs["messages"][0]["content"]
        self.assertIn("(No relevant chunks retrieved.)", prompt_sent)


class StreamlitUiHelperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ui_path = Path(__file__).resolve().parent / "streamlit-ui.py"
        spec = importlib.util.spec_from_file_location("streamlit_ui", ui_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.ui = module

    def test_api_base_url_reads_env_or_defaults(self) -> None:
        with patch("dotenv.load_dotenv"), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.ui.get_default_api_base_url(), "http://127.0.0.1:8000")
        with patch("dotenv.load_dotenv"), patch.dict(
            os.environ, {"API_BASE_URL": "https://my-rag-api.onrender.com"}, clear=True
        ):
            self.assertEqual(self.ui.get_default_api_base_url(), "https://my-rag-api.onrender.com")

    def test_payload_builders(self) -> None:
        self.assertEqual(
            self.ui.build_ingest_payload("doc-1", "hello", "notes.md"),
            {"document_id": "doc-1", "text": "hello", "metadata": {"source": "notes.md"}},
        )
        self.assertEqual(
            self.ui.build_ingest_payload("doc-1", "hello", ""),
            {"document_id": "doc-1", "text": "hello"},
        )
        self.assertEqual(
            self.ui.build_ask_payload("What is RAG?", "gpt-4o-mini", 5, False),
            {"question": "What is RAG?", "model": "gpt-4o-mini", "top_k": 5, "force_bad": False},
        )

    def test_extract_citations_and_refusal_detection(self) -> None:
        self.assertEqual(
            self.ui.extract_citations("PTO is 20 days [pto-policy] and rolls over [pto-policy] per [hr-faq]."),
            ["pto-policy", "hr-faq"],
        )
        self.assertFalse(
            self.ui.is_refusal_response(
                {
                    "answer": {"answer": "PTO is 20 days [pto-policy].", "confidence": 0.9, "sources_needed": True},
                    "retrieved_chunk_ids": ["pto-policy::chunk_0"],
                }
            )
        )
        self.assertTrue(
            self.ui.is_refusal_response(
                {
                    "answer": {
                        "answer": "The provided context does not contain enough information to answer the question.",
                        "confidence": 0.1,
                        "sources_needed": False,
                    },
                    "retrieved_chunk_ids": [],
                }
            )
        )


if __name__ == "__main__":
    unittest.main()
