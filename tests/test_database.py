import pytest
from app.database.connection import init_db, get_db_session
from app.database.models import User, Entity, EntityAlias, Relationship, Fact

def test_database_init():
    init_db()
    with get_db_session() as session:
        user = session.query(User).filter_by(username="test_admin").first()
        if not user:
            user = User(username="test_admin")
            session.add(user)
            session.flush()

        assert user.id is not None
        assert user.username == "test_admin"

def test_entity_creation_and_cascade():
    with get_db_session() as session:
        entity = Entity(
            canonical_name="Google",
            entity_type="ORGANIZATION",
            description="Technology multinational",
            user_id="user_1"
        )
        session.add(entity)
        session.flush()

        alias = EntityAlias(
            entity_id=entity.id,
            alias="Alphabet",
            user_id="user_1"
        )
        session.add(alias)
        session.flush()

        assert len(entity.aliases) == 1
        assert entity.aliases[0].alias == "Alphabet"
