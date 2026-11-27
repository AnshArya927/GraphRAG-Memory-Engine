import uuid
import pytest
from app.database.connection import init_db, get_db_session
from app.ingestion.pipeline import IngestionPipeline
from app.vector_store.faiss_store import FaissVectorStore

@pytest.fixture(autouse=True)
def setup_db():
    init_db()

def test_chat_ingestion_and_vector_search():
    user_id = f"user_ingest_{uuid.uuid4().hex[:8]}"
    pipeline = IngestionPipeline(user_id=user_id)

    chat_input = (
        "Rahul works at Google as a machine learning engineer. "
        "He is developing Gemini with Priya. "
        "Priya previously worked at Microsoft."
    )

    res = pipeline.ingest_chat(chat_input)
    assert res["status"] == "success"
    assert len(res["entities"]) >= 3
    assert len(res["relationships"]) >= 2
    assert len(res["facts"]) >= 2

    # Verify vector store retrieval
    vector_store = FaissVectorStore(user_id=user_id)
    search_res = vector_store.search("Where does Rahul work?", top_k=3)
    assert len(search_res) > 0
    # Top result should mention Rahul or Google
    top_text = search_res[0]["text"]
    assert "Rahul" in top_text or "Google" in top_text

def test_document_ingestion_and_deduplication():
    user_id = f"user_doc_{uuid.uuid4().hex[:8]}"
    pipeline = IngestionPipeline(user_id=user_id)

    doc_content = b"Graph databases store nodes and edges. NetworkX is a Python graph library."
    filename = "test_document.txt"

    res1 = pipeline.ingest_document(doc_content, filename)
    assert res1["status"] == "success"
    assert res1["chunks_count"] >= 1

    # Attempt re-ingesting exact same document
    res2 = pipeline.ingest_document(doc_content, filename)
    assert res2["status"] == "duplicate"
    assert res2["document_id"] == res1["document_id"]

def test_vector_rebuild_from_db():
    user_id = f"user_rebuild_{uuid.uuid4().hex[:8]}"
    pipeline = IngestionPipeline(user_id=user_id)
    pipeline.ingest_chat("Alice collaborates with Bob at OpenAI.")

    with get_db_session() as session:
        vstore = FaissVectorStore(user_id=user_id)
        assert vstore.index.ntotal > 0
        total_before = vstore.index.ntotal

        # Wipe local index files
        if vstore.index_file.exists():
            vstore.index_file.unlink()
        if vstore.meta_file.exists():
            vstore.meta_file.unlink()

        # Rebuild from SQLite
        vstore.rebuild_from_db(session)
        assert vstore.index.ntotal == total_before
