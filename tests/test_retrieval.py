import uuid
import pytest
from app.database.connection import init_db
from app.ingestion.pipeline import IngestionPipeline
from app.retrieval.hybrid import HybridGraphRAGRetriever

@pytest.fixture(autouse=True)
def setup_db():
    init_db()

def test_multi_hop_hybrid_retrieval():
    user_id = f"user_hybrid_{uuid.uuid4().hex[:8]}"
    pipeline = IngestionPipeline(user_id=user_id)

    # Ingest facts
    pipeline.ingest_chat("Rahul works at Google.")
    pipeline.ingest_chat("Rahul collaborates with Priya.")
    pipeline.ingest_chat("Priya previously worked at Microsoft.")
    pipeline.ingest_chat("Priya uses Python.")

    retriever = HybridGraphRAGRetriever(user_id=user_id)
    result = retriever.retrieve("Where did Rahul's collaborator previously work?", top_k=5, max_hops=2)

    assert result is not None
    # Verify Rahul was identified as a candidate entity
    assert "Rahul" in result["candidate_entities"]
    
    # Check that retrieved facts or context contains Microsoft and Priya
    context = result["grounded_context"]
    assert "Priya" in context
    assert "Microsoft" in context
    assert result["graph_paths_count"] > 0
