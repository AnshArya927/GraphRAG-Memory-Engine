import networkx as nx
from typing import Dict, List, Optional, Set, Any
from sqlalchemy.orm import Session
from app.database.models import Entity, EntityAlias, Relationship, Fact, MemoryOperation
from app.graph.resolution import EntityResolver
from app.core.logging import logger

class KnowledgeGraphEngine:
    """
    Persistent Knowledge Graph Engine.
    Uses NetworkX for high-performance in-memory graph algorithms & traversal,
    and SQLite as the permanent, ACID-compliant source of truth.
    Supports user/tenant memory isolation.
    """

    def __init__(self, user_id: str, resolver: Optional[EntityResolver] = None):
        self.user_id = user_id
        self.resolver = resolver or EntityResolver()
        self.graph = nx.DiGraph()

    def sync_from_db(self, session: Session):
        """Reconstructs the NetworkX DiGraph directly from SQLite for this user."""
        self.graph.clear()
        entities = session.query(Entity).filter(Entity.user_id == self.user_id).all()
        for e in entities:
            self.graph.add_node(
                e.id,
                canonical_name=e.canonical_name,
                entity_type=e.entity_type,
                description=e.description or "",
                aliases=[a.alias for a in e.aliases]
            )

        relationships = session.query(Relationship).filter(
            Relationship.user_id == self.user_id,
            Relationship.is_active == True
        ).all()
        for r in relationships:
            # Only add edge if both nodes exist in the graph
            if self.graph.has_node(r.source_id) and self.graph.has_node(r.target_id):
                self.graph.add_edge(
                    r.source_id,
                    r.target_id,
                    id=r.id,
                    relation_type=r.relation_type,
                    confidence=r.confidence,
                    source_ref=r.source_ref
                )
        logger.info(f"Loaded graph for user {self.user_id}: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")

    def get_or_create_entity(
        self,
        name: str,
        entity_type: str,
        description: Optional[str],
        session: Session,
        aliases: Optional[List[str]] = None
    ) -> Entity:
        """Resolves existing entity or creates a new entity with aliases in DB and graph."""
        existing = self.resolver.resolve(name, entity_type, self.user_id, session)
        if existing:
            # Update description if currently empty
            if description and not existing.description:
                existing.description = description
                session.flush()

            # Add new aliases if provided
            if aliases:
                current_aliases = {a.alias.lower() for a in existing.aliases}
                for al in aliases:
                    if al.lower() not in current_aliases and al.lower() != existing.canonical_name.lower():
                        new_alias = EntityAlias(
                            entity_id=existing.id,
                            alias=al,
                            user_id=self.user_id
                        )
                        session.add(new_alias)
                session.flush()

            # Ensure node is in memory graph
            if not self.graph.has_node(existing.id):
                self.graph.add_node(
                    existing.id,
                    canonical_name=existing.canonical_name,
                    entity_type=existing.entity_type,
                    description=existing.description or "",
                    aliases=[a.alias for a in existing.aliases]
                )
            return existing

        # Create new Entity
        new_entity = Entity(
            canonical_name=name.strip(),
            entity_type=entity_type.strip().upper(),
            description=description,
            user_id=self.user_id
        )
        session.add(new_entity)
        session.flush()

        # Add aliases
        if aliases:
            for al in set(aliases):
                if al.strip().lower() != new_entity.canonical_name.lower():
                    session.add(EntityAlias(
                        entity_id=new_entity.id,
                        alias=al.strip(),
                        user_id=self.user_id
                    ))
            session.flush()

        # Update in-memory graph
        self.graph.add_node(
            new_entity.id,
            canonical_name=new_entity.canonical_name,
            entity_type=new_entity.entity_type,
            description=new_entity.description or "",
            aliases=[a.alias for a in new_entity.aliases]
        )

        # Log memory operation
        op = MemoryOperation(
            operation_type="ADD_ENTITY",
            entity_id=new_entity.id,
            details_json=f'{{"canonical_name": "{new_entity.canonical_name}", "entity_type": "{new_entity.entity_type}"}}',
            user_id=self.user_id
        )
        session.add(op)
        session.flush()

        return new_entity

    def add_relationship(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        session: Session,
        confidence: float = 1.0,
        source_ref: Optional[str] = None
    ) -> Relationship:
        """Adds a directed relationship between entities, updating both DB and graph."""
        rel_type = relation_type.strip().upper()
        # Check if identical active relationship exists
        existing_rel = session.query(Relationship).filter(
            Relationship.user_id == self.user_id,
            Relationship.source_id == source_id,
            Relationship.target_id == target_id,
            Relationship.relation_type == rel_type,
            Relationship.is_active == True
        ).first()

        if existing_rel:
            existing_rel.confidence = max(existing_rel.confidence, confidence)
            if source_ref and not existing_rel.source_ref:
                existing_rel.source_ref = source_ref
            session.flush()
            rel = existing_rel
        else:
            rel = Relationship(
                source_id=source_id,
                target_id=target_id,
                relation_type=rel_type,
                confidence=confidence,
                source_ref=source_ref,
                user_id=self.user_id,
                is_active=True
            )
            session.add(rel)
            session.flush()

        # Update in-memory graph
        self.graph.add_edge(
            source_id,
            target_id,
            id=rel.id,
            relation_type=rel.relation_type,
            confidence=rel.confidence,
            source_ref=rel.source_ref
        )
        return rel

    def get_entity_by_id(self, entity_id: str, session: Session) -> Optional[Dict[str, Any]]:
        """Returns entity details by unique ID."""
        entity = session.query(Entity).filter(
            Entity.id == entity_id,
            Entity.user_id == self.user_id
        ).first()
        if not entity:
            return None
        return {
            "id": entity.id,
            "canonical_name": entity.canonical_name,
            "entity_type": entity.entity_type,
            "description": entity.description,
            "aliases": [a.alias for a in entity.aliases],
            "created_at": entity.created_at.isoformat(),
            "updated_at": entity.updated_at.isoformat()
        }

    def find_entity_by_name(self, name: str, session: Session) -> Optional[Dict[str, Any]]:
        """Finds entity by canonical name or alias."""
        ent = self.resolver.resolve(name, None, self.user_id, session)
        if not ent:
            return None
        return self.get_entity_by_id(ent.id, session)

    def get_neighbors(
        self,
        entity_id: str,
        session: Session,
        hops: int = 1,
        relation_types: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """Retrieves 1-hop or 2-hop connected entities and edges."""
        if not self.graph.has_node(entity_id):
            return []

        rel_filter = {r.upper() for r in relation_types} if relation_types else None
        results = []
        visited_nodes: Set[str] = {entity_id}
        queue = [(entity_id, 0)]

        while queue:
            curr_node, depth = queue.pop(0)
            if depth >= hops:
                continue

            # Outgoing edges
            for nbr in self.graph.successors(curr_node):
                edge_data = self.graph.get_edge_data(curr_node, nbr)
                if rel_filter and edge_data.get("relation_type") not in rel_filter:
                    continue

                nbr_data = self.graph.nodes[nbr]
                results.append({
                    "hop": depth + 1,
                    "direction": "outgoing",
                    "from_id": curr_node,
                    "to_id": nbr,
                    "target_name": nbr_data.get("canonical_name"),
                    "target_type": nbr_data.get("entity_type"),
                    "relation_type": edge_data.get("relation_type"),
                    "confidence": edge_data.get("confidence", 1.0),
                    "source_ref": edge_data.get("source_ref")
                })
                if nbr not in visited_nodes and depth + 1 < hops:
                    visited_nodes.add(nbr)
                    queue.append((nbr, depth + 1))

            # Incoming edges
            for pred in self.graph.predecessors(curr_node):
                edge_data = self.graph.get_edge_data(pred, curr_node)
                if rel_filter and edge_data.get("relation_type") not in rel_filter:
                    continue

                pred_data = self.graph.nodes[pred]
                results.append({
                    "hop": depth + 1,
                    "direction": "incoming",
                    "from_id": pred,
                    "to_id": curr_node,
                    "target_name": pred_data.get("canonical_name"),
                    "target_type": pred_data.get("entity_type"),
                    "relation_type": edge_data.get("relation_type"),
                    "confidence": edge_data.get("confidence", 1.0),
                    "source_ref": edge_data.get("source_ref")
                })
                if pred not in visited_nodes and depth + 1 < hops:
                    visited_nodes.add(pred)
                    queue.append((pred, depth + 1))

        return results

    def traverse(
        self,
        start_entity_ids: List[str],
        session: Session,
        max_depth: int = 2,
        relation_types: Optional[List[str]] = None,
        min_confidence: float = 0.5
    ) -> Dict[str, Any]:
        """
        Executes bounded multi-hop traversal from starting entity IDs.
        Calculates path scores with distance decay and fetches supporting facts.
        """
        rel_filter = {r.upper() for r in relation_types} if relation_types else None
        visited_nodes: Set[str] = set()
        subgraph_nodes: List[Dict[str, Any]] = []
        subgraph_edges: List[Dict[str, Any]] = []
        paths: List[Dict[str, Any]] = []

        # Queue contains: (current_node_id, current_depth, current_path_nodes, current_path_edges, current_score)
        queue = []
        for start_id in start_entity_ids:
            if self.graph.has_node(start_id):
                queue.append((start_id, 0, [start_id], [], 1.0))
                visited_nodes.add(start_id)
                n_data = self.graph.nodes[start_id]
                subgraph_nodes.append({
                    "id": start_id,
                    "name": n_data.get("canonical_name"),
                    "type": n_data.get("entity_type"),
                    "description": n_data.get("description", "")
                })

        decay_factor = 0.7  # Score decreases with hop distance

        while queue:
            curr_node, depth, path_nodes, path_edges, path_score = queue.pop(0)

            if depth >= max_depth:
                continue

            # Check all outgoing edges
            for neighbor in self.graph.successors(curr_node):
                edge_data = self.graph.get_edge_data(curr_node, neighbor)
                rel_type = edge_data.get("relation_type")
                conf = edge_data.get("confidence", 1.0)

                if conf < min_confidence:
                    continue
                if rel_filter and rel_type not in rel_filter:
                    continue

                new_score = path_score * conf * decay_factor
                new_path_nodes = path_nodes + [neighbor]
                edge_info = {
                    "source": curr_node,
                    "target": neighbor,
                    "relation_type": rel_type,
                    "confidence": conf,
                    "source_ref": edge_data.get("source_ref")
                }
                new_path_edges = path_edges + [edge_info]

                subgraph_edges.append(edge_info)
                paths.append({
                    "start_node": path_nodes[0],
                    "end_node": neighbor,
                    "depth": depth + 1,
                    "score": round(new_score, 4),
                    "nodes": new_path_nodes,
                    "edges": new_path_edges
                })

                if neighbor not in visited_nodes:
                    visited_nodes.add(neighbor)
                    nbr_data = self.graph.nodes.get(neighbor, {})
                    subgraph_nodes.append({
                        "id": neighbor,
                        "name": nbr_data.get("canonical_name", ""),
                        "type": nbr_data.get("entity_type", ""),
                        "description": nbr_data.get("description", "")
                    })
                    queue.append((neighbor, depth + 1, new_path_nodes, new_path_edges, new_score))

        # Fetch supporting facts for traversed entities
        node_ids = list(visited_nodes)
        facts = session.query(Fact).filter(
            Fact.user_id == self.user_id,
            Fact.is_current == True,
            (Fact.subject_id.in_(node_ids) | Fact.object_id.in_(node_ids))
        ).all()

        fact_data = [
            {
                "id": f.id,
                "statement": f.statement,
                "subject_id": f.subject_id,
                "predicate": f.predicate,
                "object_id": f.object_id,
                "confidence": f.confidence,
                "source_ref": f.source_ref
            }
            for f in facts
        ]

        # Deduplicate edges
        unique_edges = []
        seen_edges = set()
        for e in subgraph_edges:
            key = (e["source"], e["target"], e["relation_type"])
            if key not in seen_edges:
                seen_edges.add(key)
                unique_edges.append(e)

        return {
            "start_entities": start_entity_ids,
            "nodes": subgraph_nodes,
            "edges": unique_edges,
            "paths": sorted(paths, key=lambda x: x["score"], reverse=True),
            "supporting_facts": fact_data
        }

    def merge_entities_safely(
        self,
        source_id: str,
        target_id: str,
        session: Session
    ) -> bool:
        """
        Safely merges source entity into target entity:
        - Transfers all aliases
        - Re-points all incoming and outgoing relationships
        - Re-points all facts
        - Removes source entity
        - Logs memory operation for auditability
        """
        if source_id == target_id:
            return False

        source = session.query(Entity).filter(Entity.id == source_id, Entity.user_id == self.user_id).first()
        target = session.query(Entity).filter(Entity.id == target_id, Entity.user_id == self.user_id).first()

        if not source or not target:
            return False

        # 1. Add source canonical name as an alias of target
        session.add(EntityAlias(
            entity_id=target.id,
            alias=source.canonical_name,
            user_id=self.user_id
        ))

        # 2. Transfer all existing aliases
        for al in source.aliases:
            al.entity_id = target.id

        # 3. Re-point relationships
        for rel in source.outgoing_relationships:
            rel.source_id = target.id
        for rel in source.incoming_relationships:
            rel.target_id = target.id

        # 4. Re-point facts
        session.query(Fact).filter(Fact.subject_id == source.id).update({"subject_id": target.id})
        session.query(Fact).filter(Fact.object_id == source.id).update({"object_id": target.id})

        # 5. Log operation
        op = MemoryOperation(
            operation_type="MERGE_ENTITIES",
            entity_id=target.id,
            details_json=f'{{"merged_from": "{source.canonical_name}" ({source.id}), "into": "{target.canonical_name}" ({target.id})}}',
            user_id=self.user_id
        )
        session.add(op)

        # 6. Delete source
        session.delete(source)
        session.flush()

        # Re-sync graph
        self.sync_from_db(session)
        logger.info(f"Successfully merged entity {source.canonical_name} into {target.canonical_name}")
        return True
