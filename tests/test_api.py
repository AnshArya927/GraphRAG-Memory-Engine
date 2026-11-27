import uuid
import pytest
from fastapi.testclient import TestClient
from main import app
from app.database.connection import init_db

@pytest.fixture(autouse=True)
def setup_db():
    init_db()

@pytest.fixture
def client():
    return TestClient(app)

def test_api_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"

def test_api_memory_lifecycle(client):
    user_id = f"user_api_{uuid.uuid4().hex[:8]}"

    # 1. Add memory
    res_add = client.post(
        "/api/memory/add",
        json={"statement": "Rahul works at Google as ML engineer.", "user_id": user_id}
    )
    assert res_add.status_code == 200
    data_add = res_add.json()
    assert data_add["status"] == "success"
    facts = data_add["data"]["facts"]
    assert len(facts) > 0
    fact_id = facts[0]["id"]

    # 2. Search memory
    res_search = client.post(
        "/api/memory/search",
        json={"query": "Where does Rahul work?", "user_id": user_id}
    )
    assert res_search.status_code == 200
    data_search = res_search.json()
    assert "Rahul" in data_search["data"]["candidate_entities"]

    # 3. Update memory
    res_update = client.post(
        "/api/memory/update",
        json={"memory_id": fact_id, "new_statement": "Rahul now works at DeepMind.", "user_id": user_id}
    )
    assert res_update.status_code == 200

    # 4. Delete memory
    res_del = client.delete(f"/api/memory/{fact_id}?user_id={user_id}")
    assert res_del.status_code == 200

def test_api_graph_visualization(client):
    user_id = f"user_vis_{uuid.uuid4().hex[:8]}"
    client.post("/api/memory/add", json={"statement": "Alice works with Bob.", "user_id": user_id})

    res_vis = client.get(f"/api/graph/visualize?user_id={user_id}")
    assert res_vis.status_code == 200
    data = res_vis.json()["data"]
    assert len(data["nodes"]) >= 2
    assert len(data["edges"]) >= 1

def test_api_agent_query(client):
    user_id = f"user_query_{uuid.uuid4().hex[:8]}"
    client.post("/api/memory/add", json={"statement": "Rahul collaborated with Priya.", "user_id": user_id})

    res_agent = client.post(
        "/api/query",
        json={"message": "Who did Rahul collaborate with?", "user_id": user_id}
    )
    assert res_agent.status_code == 200
    data = res_agent.json()["data"]
    assert data["answer"] is not None
    assert len(data["tool_calls"]) > 0
