"""Knowledge store against a real Neo4j. Run with:  uv run pytest -m live

Needs NEO4J_URI (plus NEO4J_USERNAME/PASSWORD as required) and KNOWLEDGE_TEST_DATABASE naming an
existing THROWAWAY database on that server with APOC. Every test wipes that database.
"""

import dataclasses
import os
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from neo4j import Driver

from streaming_agent.config import AgentConfig
from streaming_agent.knowledge.model import (
    ExtractedEntity,
    ExtractedRelation,
    ExtractedSubclass,
    Extraction,
    VocabularyEntry,
)
from streaming_agent.knowledge.store import (
    KnowledgeSettings,
    KnowledgeStore,
    TurnSource,
    connect_driver,
    knowledge_settings,
)

TEST_DATABASE = os.getenv("KNOWLEDGE_TEST_DATABASE", "").strip()

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.getenv("NEO4J_URI"), reason="NEO4J_URI not set"),
    pytest.mark.skipif(not TEST_DATABASE, reason="KNOWLEDGE_TEST_DATABASE not set"),
]

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
ALICE = ExtractedEntity("p", "Alice", "alice", "Person", "A human being.")
ACME = ExtractedEntity("c", "The Acme, Inc.", "acme inc", "Company", "A business.", ("ACME",))
WORKS_AT = ExtractedRelation("p", "WORKS_AT", "c", "user", 0.7, "Employed by.")


def turn(n: int, minutes: int = 0) -> TurnSource:
    return TurnSource("live-session", n, T0 + timedelta(minutes=minutes))


@pytest.fixture
def settings() -> KnowledgeSettings:
    base = knowledge_settings(AgentConfig.from_env())
    assert base is not None
    return dataclasses.replace(base, database=TEST_DATABASE)


@pytest.fixture
def driver(settings: KnowledgeSettings) -> Iterator[Driver]:
    driver = connect_driver(settings)
    driver.execute_query("MATCH (n) DETACH DELETE n", database_=TEST_DATABASE)
    yield driver
    driver.close()


@pytest.fixture
async def knowledge(settings: KnowledgeSettings, driver: Driver) -> AsyncIterator[KnowledgeStore]:
    knowledge = KnowledgeStore(settings)
    yield knowledge
    await knowledge.close()


def rows(driver: Driver, query: str, **params: Any) -> list[dict[str, Any]]:
    records, _, _ = driver.execute_query(query, params, database_=TEST_DATABASE)
    return [record.data() for record in records]


async def test_schema_is_idempotent(knowledge: KnowledgeStore, driver: Driver) -> None:
    await knowledge.ensure_schema()
    await KnowledgeStore(knowledge.settings).ensure_schema()
    names = {r["name"] for r in rows(driver, "SHOW CONSTRAINTS YIELD name RETURN name")}
    assert {
        "knowledge_class_name",
        "knowledge_relation_type_name",
        "knowledge_property_key_name",
        "knowledge_entity_id",
        "knowledge_source_id",
    } <= names
    indexes = rows(driver, "SHOW FULLTEXT INDEXES YIELD name, state RETURN name, state")
    assert {"name": "knowledge_entity_names", "state": "ONLINE"} in indexes


async def test_two_turns_give_one_relation_with_merged_provenance(
    knowledge: KnowledgeStore, driver: Driver
) -> None:
    first = Extraction((ALICE, ACME), (WORKS_AT,))
    second = Extraction(
        (ALICE, ExtractedEntity("c", "acme", "acme", "Company")),
        (dataclasses.replace(WORKS_AT, asserted_by="assistant", confidence=0.9),),
    )
    created = await knowledge.upsert(first, turn(1))
    updated = await knowledge.upsert(second, turn(2, minutes=5))
    assert (created.entities_created, created.relations_created) == (2, 1)
    assert (updated.entities_reused, updated.relations_updated) == (2, 1)
    (rel,) = rows(driver, "MATCH ()-[r:WORKS_AT]->() RETURN properties(r) AS r")
    r = rel["r"]
    assert r["count"] == 2 and r["confidence"] == 0.9
    assert sorted(r["asserted_by"]) == ["assistant", "user"]
    assert sorted(r["sources"]) == ["live-session:1", "live-session:2"]
    assert r["first_seen"] <= r["last_seen"]
    (rt,) = rows(driver, "MATCH (t:RelationType) RETURN properties(t) AS t")
    assert rt["t"]["usage_count"] == 2 and rt["t"]["domain"] == ["Person"]
    assert rt["t"]["range"] == ["Company"] and rt["t"]["description"] == "Employed by."


async def test_same_turn_re_upsert_is_idempotent(knowledge: KnowledgeStore, driver: Driver) -> None:
    extraction = Extraction((ALICE, ACME), (WORKS_AT,))
    await knowledge.upsert(extraction, turn(1))
    await knowledge.upsert(extraction, turn(1))
    assert rows(driver, "MATCH ()-[r:WORKS_AT]->() RETURN r.count AS n") == [{"n": 1}]
    assert rows(driver, "MATCH (s:Source) RETURN count(s) AS n") == [{"n": 1}]
    mentions = rows(driver, "MATCH (:Source)-[m:MENTIONS]->() RETURN count(m) AS n")
    assert mentions == [{"n": 2}]


async def test_resolution_reuses_same_class_and_links_near_match(
    knowledge: KnowledgeStore, driver: Driver
) -> None:
    await knowledge.upsert(Extraction((ACME,)), turn(1))
    await knowledge.upsert(Extraction((ExtractedEntity("c", "acme", "acme", "Company"),)), turn(2))
    person = ExtractedEntity("x", "Acme Inc", "acme inc", "Person")
    result = await knowledge.upsert(Extraction((person,)), turn(3))
    assert result.entities_created == 1
    counts = rows(
        driver,
        "MATCH (e:Entity)-[:INSTANCE_OF]->(c:Class) RETURN c.name AS c, count(e) AS n ORDER BY c",
    )
    assert counts == [{"c": "Company", "n": 1}, {"c": "Person", "n": 1}]
    links = rows(
        driver,
        "MATCH (:Entity)-[r:POSSIBLY_SAME_AS]->(:Entity) RETURN r.score AS score",
    )
    assert len(links) == 1 and links[0]["score"] > 0


async def test_subclass_reverse_pair_is_skipped(knowledge: KnowledgeStore, driver: Driver) -> None:
    await knowledge.upsert(
        Extraction(subclasses=(ExtractedSubclass("Laptop", "Product"),)), turn(1)
    )
    await knowledge.upsert(
        Extraction(subclasses=(ExtractedSubclass("Product", "Laptop"),)), turn(2)
    )
    links = rows(
        driver, "MATCH (a:Class)-[:SUBCLASS_OF]->(b:Class) RETURN a.name AS a, b.name AS b"
    )
    assert links == [{"a": "Laptop", "b": "Product"}]


async def test_properties_never_overwrite_reserved_keys_and_vocabulary_orders_by_usage(
    knowledge: KnowledgeStore, driver: Driver
) -> None:
    acme = dataclasses.replace(ACME, properties={"name": "Evil", "founded_year": 1999})
    await knowledge.upsert(Extraction((ALICE, acme), (WORKS_AT,)), turn(1))
    await knowledge.upsert(Extraction((ALICE,)), turn(2))
    (entity,) = rows(driver, "MATCH (e:Entity {norm_name: 'acme inc'}) RETURN properties(e) AS e")
    assert entity["e"]["name"] == "The Acme, Inc."
    assert entity["e"]["prop_name"] == "Evil" and entity["e"]["prop_founded_year"] == 1999
    classes, relation_types = await knowledge.vocabulary(10)
    assert classes == [
        VocabularyEntry("Person", "A human being.", 2),
        VocabularyEntry("Company", "A business.", 1),
    ]
    assert relation_types == [VocabularyEntry("WORKS_AT", "Employed by.", 1)]


async def test_self_loops_and_meta_model_types_are_not_written(
    knowledge: KnowledgeStore, driver: Driver
) -> None:
    extraction = Extraction(
        (ACME, ExtractedEntity("b", "ACME", "acme", "Company"), ALICE),
        (
            ExtractedRelation("c", "OWNS", "b", "user", 0.9),
            ExtractedRelation("p", "INSTANCE_OF", "c", "user", 0.9),
        ),
        (ExtractedSubclass("Laptop", "Laptop"),),
    )
    result = await knowledge.upsert(extraction, turn(1))
    assert result.relations_skipped == 2
    assert rows(driver, "MATCH ()-[r:OWNS]->() RETURN count(r) AS n") == [{"n": 0}]
    entity_links = "MATCH (:Entity)-[r:INSTANCE_OF]->(:Entity) RETURN count(r) AS n"
    assert rows(driver, entity_links) == [{"n": 0}]
    assert rows(driver, "MATCH (t:RelationType) RETURN count(t) AS n") == [{"n": 0}]
    assert rows(driver, "MATCH ()-[r:SUBCLASS_OF]->() RETURN count(r) AS n") == [{"n": 0}]
