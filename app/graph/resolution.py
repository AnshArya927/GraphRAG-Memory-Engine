import re
from difflib import SequenceMatcher
from typing import Optional, List, Tuple
from sqlalchemy.orm import Session
from app.database.models import Entity, EntityAlias
from app.core.logging import logger

class EntityResolver:
    """
    Multi-stage entity resolution:
    1. Text normalization
    2. Exact canonical name match
    3. Alias match
    4. Fuzzy match (SequenceMatcher threshold >= 0.88)
    5. Safe fallback (no false-positive merges)
    """

    def __init__(self, fuzzy_threshold: float = 0.88):
        self.fuzzy_threshold = fuzzy_threshold

    @staticmethod
    def normalize_name(name: str) -> str:
        """Normalizes entity name for uniform matching."""
        if not name:
            return ""
        name = name.strip()
        name = re.sub(r"\s+", " ", name)
        return name

    def resolve(
        self,
        name: str,
        entity_type: Optional[str],
        user_id: str,
        session: Session
    ) -> Optional[Entity]:
        """
        Resolves an entity candidate to an existing Entity in the database.
        Returns the resolved Entity, or None if it should be treated as a new entity.
        """
        normalized = self.normalize_name(name)
        if not normalized:
            return None

        # Stage 1: Exact canonical name match (case-insensitive) for the user
        canonical_match = session.query(Entity).filter(
            Entity.user_id == user_id,
            Entity.canonical_name.ilike(normalized)
        ).first()
        if canonical_match:
            logger.debug(f"Resolved '{name}' via canonical match -> {canonical_match.canonical_name} ({canonical_match.id})")
            return canonical_match

        # Stage 2: Alias match (case-insensitive)
        alias_match = session.query(EntityAlias).filter(
            EntityAlias.user_id == user_id,
            EntityAlias.alias.ilike(normalized)
        ).first()
        if alias_match:
            logger.debug(f"Resolved '{name}' via alias match -> {alias_match.entity.canonical_name} ({alias_match.entity.id})")
            return alias_match.entity

        # Stage 3: Fuzzy matching against candidates with the same or compatible entity_type
        query = session.query(Entity).filter(Entity.user_id == user_id)
        if entity_type:
            query = query.filter(Entity.entity_type == entity_type)
        candidates = query.all()

        best_entity = None
        best_score = 0.0

        for cand in candidates:
            # Score canonical name
            cand_norm = self.normalize_name(cand.canonical_name)
            sim = SequenceMatcher(None, normalized.lower(), cand_norm.lower()).ratio()
            if sim > best_score:
                best_score = sim
                best_entity = cand

            # Score aliases
            for al in cand.aliases:
                al_norm = self.normalize_name(al.alias)
                sim_al = SequenceMatcher(None, normalized.lower(), al_norm.lower()).ratio()
                if sim_al > best_score:
                    best_score = sim_al
                    best_entity = cand

        if best_score >= self.fuzzy_threshold and best_entity:
            logger.info(f"Resolved '{name}' via fuzzy match (score={best_score:.2f}) -> {best_entity.canonical_name}")
            return best_entity

        return None
