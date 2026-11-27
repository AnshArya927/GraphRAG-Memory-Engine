import uuid
import pytest
from app.database.connection import init_db
from app.agent.memory_agent import MemoryAgent

@pytest.fixture(autouse=True)
def setup_db():
    init_db()

def test_agent_dynamic_tool_calling():
    user_id = f"user_agent_{uuid.uuid4().hex[:8]}"
    agent = MemoryAgent(user_id=user_id)

    # 1. Add memory via tool
    res_add = agent.tool_registry.execute("add_memory", {"statement": "Rahul collaborates with Priya at Google."})
    assert res_add["status"] == "success"

    # 2. Ask question requiring retrieval
    res_chat = agent.chat("Who collaborates with Rahul?")
    assert res_chat["answer"] is not None
    assert len(res_chat["tool_calls"]) > 0
    assert res_chat["tool_calls"][0]["tool"] == "search_memory"
    assert "Rahul" in str(res_chat["answer"]) or "Priya" in str(res_chat["answer"])
