import re
from typing import Dict, Any, List, Optional, Set
from sqlalchemy.orm import Session
from app.config import settings
from app.database.connection import get_db_session
from app.database.models import Entity, Fact
from app.graph.engine import KnowledgeGraphEngine
from app.vector_store.faiss_store import FaissVectorStore
from app.retrieval.rrf import reciprocal_rank_fusion
from app.core.logging import logger

class HybridGraphRAGRetriever:
    """
    True Hybrid GraphRAG Retrieval Engine.
    Combines dense semantic vector retrieval (FAISS) with multi-hop graph traversal (NetworkX/SQLite)
    and Reciprocal Rank Fusion (RRF) to discover connected multi-hop facts with provenance.
    """

    def __init__(self, user_id: str):
        self.user_id = user_id
        self.graph_engine = KnowledgeGraphEngine(user_id=user_id)
        self.vector_store = FaissVectorStore(user_id=user_id)

    def extract_candidate_entities(self, query: str, session: Session) -> List[Entity]:
        """Identifies mentioned or resolved entities in the user's query."""
        # 1. Match capitalized words/phrases
        potential_names = re.findall(r"\b[A-Z][a-zA-Z0-9_\s]{1,30}\b", query)
        matched_entities = []
        seen_ids = set()

        for name in potential_names:
            ent = self.graph_engine.resolver.resolve(name.strip(), None, self.user_id, session)
            if ent and ent.id not in seen_ids:
                seen_ids.add(ent.id)
                matched_entities.append(ent)

        # 2. Check if any known canonical entity name appears as a substring
        all_entities = session.query(Entity).filter(Entity.user_id == self.user_id).all()
        for ent in all_entities:
            if ent.id not in seen_ids:
                pattern = rf"\b{re.escape(ent.canonical_name)}\b"
                if re.search(pattern, query, re.IGNORECASE):
                    seen_ids.add(ent.id)
                    matched_entities.append(ent)

        return matched_entities

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        max_hops: int = 2,
        min_similarity: float = 0.25
    ) -> Dict[str, Any]:
        """
        Executes hybrid retrieval:
        1. Vector search for candidate facts and chunks.
        2. Graph traversal expanding candidate entities.
        3. RRF Fusion combining vector rank and graph path relevance.
        4. Context construction with evidence attribution.
        """
        logger.info(f"Hybrid retrieval for query: '{query}' (user: {self.user_id})")

        with get_db_session() as session:
            self.graph_engine.sync_from_db(session)

            # Step 1: Semantic Vector Search
            vector_results = self.vector_store.search(
                query=query,
                top_k=top_k * 2,
                min_similarity=min_similarity
            )

            # Convert vector results to standard format
            vector_ranked_list = []
            for i, vr in enumerate(vector_results):
                vector_ranked_list.append({
                    "id": vr["record_id"],
                    "statement": vr["text"],
                    "source": "vector_search",
                    "similarity": round(vr["score"], 4),
                    "metadata": vr.get("metadata", {}),
                    "reason": f"Semantic similarity match ({vr['score']:.2f})"
                })

            # Step 2: Entity Identification & Graph Traversal
            query_entities = self.extract_candidate_entities(query, session)
            candidate_entity_ids = [e.id for e in query_entities]

            # Also add entities mentioned in top vector facts
            for vr in vector_results[:3]:
                if vr["record_type"] == "fact":
                    fact_obj = session.query(Fact).filter(Fact.id == vr["record_id"]).first()
                    if fact_obj:
                        if fact_obj.subject_id and fact_obj.subject_id not in candidate_entity_ids:
                            candidate_entity_ids.append(fact_obj.subject_id)
                        if fact_obj.object_id and fact_obj.object_id not in candidate_entity_ids:
                            candidate_entity_ids.append(fact_obj.object_id)

            graph_traversal = {}
            graph_ranked_list = []
            if candidate_entity_ids:
                graph_traversal = self.graph_engine.traverse(
                    start_entity_ids=candidate_entity_ids,
                    session=session,
                    max_depth=max_hops
                )

                # Convert supporting facts into ranked items based on path scores
                for sf in graph_traversal.get("supporting_facts", []):
                    graph_ranked_list.append({
                        "id": sf["id"],
                        "statement": sf["statement"],
                        "source": "graph_traversal",
                        "metadata": {"source_ref": sf.get("source_ref")},
                        "reason": "Connected via multi-hop knowledge graph path"
                    })

            # Step 3: Reciprocal Rank Fusion
            ranked_inputs = [r for r in [vector_ranked_list, graph_ranked_list] if r]
            if ranked_inputs:
                fused_facts = reciprocal_rank_fusion(ranked_inputs, id_key="id", k=settings.DEFAULT_RRF_K)
            else:
                fused_facts = []

            # Limit to top_k
            final_facts = fused_facts[:top_k]

            # Step 4: Construct Grounded Context
            context_lines = []
            for idx, item in enumerate(final_facts, 1):
                reason = item.get("reason", "Retrieved evidence")
                score_info = f"[RRF: {item.get('rrf_score', 0):.4f}]" if "rrf_score" in item else ""
                context_lines.append(f"{idx}. {item['statement']} ({reason}) {score_info}")

            grounded_context = "\n".join(context_lines)

            return {
                "query": query,
                "candidate_entities": [e.canonical_name for e in query_entities],
                "vector_matches_count": len(vector_ranked_list),
                "graph_paths_count": len(graph_traversal.get("paths", [])),
                "retrieved_facts": final_facts,
                "graph_subgraph": {
                    "nodes": graph_traversal.get("nodes", []),
                    "edges": graph_traversal.get("edges", []),
                    "paths": graph_traversal.get("paths", [])
                },
                "grounded_context": grounded_context
            }
