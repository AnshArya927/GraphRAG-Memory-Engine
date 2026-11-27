import pytest
from app.database.connection import init_db, get_db_session
from app.graph.engine import KnowledgeGraphEngine
from app.graph.resolution import EntityResolver

@pytest.fixture(autouse=True)
def setup_db():
    init_db()

def test_entity_creation_and_resolution():
    with get_db_session() as session:
        engine = KnowledgeGraphEngine(user_id="user_graph_test")
        
        # Add Rahul
        rahul = engine.get_or_create_entity(
            name="Rahul Sharma",
            entity_type="PERSON",
            description="ML Engineer",
            session=session,
            aliases=["Rahul"]
        )
        assert rahul.id is not None
        assert rahul.canonical_name == "Rahul Sharma"

        # Resolve via alias "Rahul"
        resolved = engine.resolver.resolve("Rahul", "PERSON", "user_graph_test", session)
        assert resolved is not None
        assert resolved.id == rahul.id

        # Resolve via exact canonical name case-insensitive
        resolved_exact = engine.resolver.resolve("rahul sharma", "PERSON", "user_graph_test", session)
        assert resolved_exact is not None
        assert resolved_exact.id == rahul.id

def test_relationship_and_multi_hop_traversal():
    with get_db_session() as session:
        engine = KnowledgeGraphEngine(user_id="user_traversal_test")
        
        # Create Rahul, Priya, Microsoft
        rahul = engine.get_or_create_entity("Rahul", "PERSON", "ML Engineer", session)
        priya = engine.get_or_create_entity("Priya", "PERSON", "Senior AI Scientist", session)
        msft = engine.get_or_create_entity("Microsoft", "ORGANIZATION", "Tech company", session)
        python_tool = engine.get_or_create_entity("Python", "TECHNOLOGY", "Programming language", session)

        # Rahul collaborates with Priya
        engine.add_relationship(rahul.id, priya.id, "COLLABORATES_WITH", session, confidence=0.95)
        # Priya worked at Microsoft
        engine.add_relationship(priya.id, msft.id, "WORKED_AT", session, confidence=0.90)
        # Priya uses Python
        engine.add_relationship(priya.id, python_tool.id, "USES", session, confidence=0.99)

        # Traverse 2-hops from Rahul
        res = engine.traverse(start_entity_ids=[rahul.id], session=session, max_depth=2)
        
        # Check that Priya and Microsoft are discovered in subgraph
        node_names = [n["name"] for n in res["nodes"]]
        assert "Rahul" in node_names
        assert "Priya" in node_names
        assert "Microsoft" in node_names
        assert "Python" in node_names

        # Check paths
        paths = res["paths"]
        assert len(paths) >= 3  # (Rahul->Priya), (Rahul->Priya->Microsoft), (Rahul->Priya->Python)
        
        # Verify 2-hop path exists
        two_hop_targets = [p["end_node"] for p in paths if p["depth"] == 2]
        assert msft.id in two_hop_targets
        assert python_tool.id in two_hop_targets

def test_graph_persistence_survives_restart():
    user_id = "user_persistence_test"
    with get_db_session() as session:
        engine = KnowledgeGraphEngine(user_id=user_id)
        e1 = engine.get_or_create_entity("Alpha", "CONCEPT", "First node", session)
        e2 = engine.get_or_create_entity("Beta", "CONCEPT", "Second node", session)
        e1_id, e2_id = e1.id, e2.id
        engine.add_relationship(e1_id, e2_id, "LEADS_TO", session, confidence=1.0)
    
    # Simulate restart by instantiating new engine and syncing from DB
    with get_db_session() as session:
        new_engine = KnowledgeGraphEngine(user_id=user_id)
        assert new_engine.graph.number_of_nodes() == 0
        
        new_engine.sync_from_db(session)
        assert new_engine.graph.number_of_nodes() == 2
        assert new_engine.graph.number_of_edges() == 1
        assert new_engine.graph.has_edge(e1_id, e2_id)
