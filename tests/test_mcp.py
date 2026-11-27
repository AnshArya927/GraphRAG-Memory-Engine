import json
import uuid
import pytest
from app.database.connection import init_db
from app.mcp.server import add_memory, search_memory, get_entity, traverse_graph

@pytest.fixture(autouse=True)
def setup_db():
    init_db()

def test_mcp_tools_execution():
    user_id = f"user_mcp_{uuid.uuid4().hex[:8]}"

    # 1. Add memory via MCP tool
    add_res_str = add_memory(
        statement="Rahul works at Google. Rahul collaborates with Priya.",
        user_id=user_id
    )
    add_res = json.loads(add_res_str)
    assert add_res["status"] == "success"

    # 2. Get entity via MCP tool
    ent_res_str = get_entity(entity_name="Rahul", user_id=user_id)
    ent_res = json.loads(ent_res_str)
    assert ent_res["canonical_name"] == "Rahul"

    # 3. Traverse graph via MCP tool
    trav_res_str = traverse_graph(start_entities=["Rahul"], max_depth=1, user_id=user_id)
    trav_res = json.loads(trav_res_str)
    assert len(trav_res["nodes"]) >= 2
    assert len(trav_res["edges"]) >= 1

    # 4. Search memory via MCP tool
    search_res_str = search_memory(query="Where does Rahul work?", user_id=user_id)
    search_res = json.loads(search_res_str)
    assert "Rahul" in search_res["candidate_entities"]
    assert len(search_res["facts"]) > 0
