from typing import Any

import pytest

from streaming_agent.knowledge.model import (
    EXTRACTION_SCHEMA,
    ExtractedEntity,
    ExtractedRelation,
    ExtractedSubclass,
    Extraction,
    normalize_class_name,
    normalize_entity_name,
    normalize_property_key,
    normalize_relation_type,
    validate_extraction,
)


def _entity(ref: str, name: str, cls: object = "Person", **extra: Any) -> dict[str, Any]:
    return {
        "ref": ref,
        "name": name,
        "class": cls,
        "class_description": "",
        "aliases": [],
        "properties": {},
        **extra,
    }


def _relation(subject: str, obj: str, predicate: str = "works at", **extra: Any) -> dict[str, Any]:
    return {
        "subject_ref": subject,
        "predicate": predicate,
        "predicate_description": "",
        "object_ref": obj,
        "asserted_by": "user",
        "confidence": 0.9,
        "evidence": "",
        **extra,
    }


def _validate(raw: object, min_confidence: float = 0.6, max_items: int = 50) -> Extraction:
    return validate_extraction(raw, min_confidence=min_confidence, max_items=max_items)


def _two_entities(*relations: object) -> dict[str, Any]:
    return {
        "entities": [_entity("e1", "Ana"), _entity("e2", "Acme", "Company")],
        "relations": list(relations),
        "subclasses": [],
    }


# --- AC1: happy path -------------------------------------------------------------------------


def test_validate_extraction_normalizes_all_names() -> None:
    raw = {
        "entities": [
            _entity("e1", "Ana Pop", "employees", properties={"birthYear": 1990}),
            _entity("e2", "The Acme Store", "retail stores", aliases=["Acme"]),
        ],
        "relations": [_relation("e1", "e2", "employedBy")],
        "subclasses": [{"sub": "retail stores", "super": "shops"}],
    }
    result = _validate(raw)
    assert [(e.class_name, e.norm_name) for e in result.entities] == [
        ("Employee", "ana pop"),
        ("RetailStore", "acme store"),
    ]
    assert result.entities[0].properties == {"birth_year": 1990}
    assert [r.predicate for r in result.relations] == ["EMPLOYED_BY"]
    assert result.subclasses == (ExtractedSubclass("RetailStore", "Shop"),)


def test_validate_extraction_keeps_provenance_fields() -> None:
    raw = {
        "entities": [
            _entity("e1", " Ana ", class_description="A human.", aliases=["Ana P.", " ", 3]),
            _entity("e2", "Acme", "Company"),
        ],
        "relations": [
            _relation(
                "e1",
                "e2",
                asserted_by="assistant",
                confidence=0.75,
                evidence="Ana works at Acme",
                predicate_description="Employment.",
            )
        ],
        "subclasses": [],
    }
    result = _validate(raw)
    assert result.entities[0] == ExtractedEntity(
        ref="e1",
        name="Ana",
        norm_name="ana",
        class_name="Person",
        class_description="A human.",
        aliases=("Ana P.",),
        properties={},
    )
    assert result.relations == (
        ExtractedRelation(
            subject_ref="e1",
            predicate="WORKS_AT",
            object_ref="e2",
            asserted_by="assistant",
            confidence=0.75,
            predicate_description="Employment.",
            evidence="Ana works at Acme",
        ),
    )


def test_extraction_schema_requires_top_level_lists() -> None:
    assert EXTRACTION_SCHEMA["required"] == ["entities", "relations", "subclasses"]
    relation = EXTRACTION_SCHEMA["properties"]["relations"]["items"]["properties"]
    assert relation["asserted_by"]["enum"] == ["user", "assistant"]
    assert (relation["confidence"]["minimum"], relation["confidence"]["maximum"]) == (0, 1)


# --- AC2: normalizers ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("laptops", "Laptop"),
        ("retail store", "RetailStore"),
        ("retail stores", "RetailStore"),
        ("RetailStore", "RetailStore"),
        ("categories", "Category"),
        ("boxes", "Box"),
        ("branches", "Branch"),
        ("addresses", "Address"),
        ("address", "Address"),
        ("status", "Status"),
        ("CEO", "Ceo"),
        ("  product-line  ", "ProductLine"),
    ],
)
def test_normalize_class_name(raw: str, expected: str) -> None:
    assert normalize_class_name(raw) == expected


@pytest.mark.parametrize("raw", ["", "  ", "!!", "1st place", "x" * 65])
def test_unnormalizable_class_name_returns_none(raw: str) -> None:
    assert normalize_class_name(raw) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("works at", "WORKS_AT"),
        ("employedBy", "EMPLOYED_BY"),
        ("WORKS_AT", "WORKS_AT"),
        ("  works-at!! ", "WORKS_AT"),
        ("is part of", "IS_PART_OF"),
        ("locatedIn2", "LOCATED_IN2"),
    ],
)
def test_normalize_relation_type(raw: str, expected: str) -> None:
    assert normalize_relation_type(raw) == expected


@pytest.mark.parametrize("raw", ["", "!!", "x", "1st", "a" * 42, "lucrează la"])
def test_unnormalizable_relation_type_returns_none(raw: str) -> None:
    assert normalize_relation_type(raw) is None


def test_relation_with_invalid_predicate_is_dropped() -> None:
    raw = _two_entities(_relation("e1", "e2", "!!"), _relation("e2", "e1", "employs"))
    assert [r.predicate for r in _validate(raw).relations] == ["EMPLOYS"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("foundedYear", "founded_year"),
        ("Founded year", "founded_year"),
        ("head-count", "head_count"),
        ("snake_case", "snake_case"),
    ],
)
def test_normalize_property_key(raw: str, expected: str) -> None:
    assert normalize_property_key(raw) == expected


@pytest.mark.parametrize("raw", ["", "--", "2nd_name"])
def test_unnormalizable_property_key_returns_none(raw: str) -> None:
    assert normalize_property_key(raw) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("The Acme, Inc.", "acme inc"),
        ("  ANA   Pop ", "ana pop"),
        ("an apple", "apple"),
        ("The", "the"),
        ("Cluj-Napoca", "cluj napoca"),
        ("Brașov", "brașov"),
        ("...", ""),
    ],
)
def test_normalize_entity_name(raw: str, expected: str) -> None:
    assert normalize_entity_name(raw) == expected


def test_unnormalizable_class_drops_entity() -> None:
    raw = _two_entities()
    raw["entities"][1]["class"] = "!!"
    assert [e.ref for e in _validate(raw).entities] == ["e1"]


def test_property_keys_colliding_after_normalization_keep_first() -> None:
    raw = _two_entities()
    raw["entities"][0]["properties"] = {"birthYear": 1990, "birth year": 1991}
    assert _validate(raw).entities[0].properties == {"birth_year": 1990}


# --- AC3: dropping invalid relations and malformed entities ---------------------------------


def test_relation_with_unknown_ref_is_dropped() -> None:
    raw = _two_entities(_relation("e1", "e9"), _relation("e9", "e2"), _relation("e1", "e2"))
    assert [(r.subject_ref, r.object_ref) for r in _validate(raw).relations] == [("e1", "e2")]


def test_self_loop_relation_is_dropped() -> None:
    raw = _two_entities(_relation("e1", "e1", "knows"), _relation("e1", "e2"))
    assert [r.predicate for r in _validate(raw).relations] == ["WORKS_AT"]


def test_relation_below_min_confidence_is_dropped() -> None:
    raw = _two_entities(_relation("e1", "e2", confidence=0.59), _relation("e2", "e1", "employs"))
    assert [r.predicate for r in _validate(raw, min_confidence=0.6).relations] == ["EMPLOYS"]


def test_relation_at_min_confidence_is_kept() -> None:
    raw = _two_entities(_relation("e1", "e2", confidence=0.6))
    assert len(_validate(raw, min_confidence=0.6).relations) == 1


def test_integer_confidence_is_accepted() -> None:
    raw = _two_entities(_relation("e1", "e2", confidence=1))
    assert _validate(raw).relations[0].confidence == 1.0


@pytest.mark.parametrize("confidence", [True, "0.9", 1.5, -0.1, float("nan"), None])
def test_relation_with_invalid_confidence_is_dropped(confidence: object) -> None:
    raw = _two_entities(_relation("e1", "e2", confidence=confidence))
    assert _validate(raw, min_confidence=0.0).relations == ()


@pytest.mark.parametrize("asserted_by", ["system", "User", "", None, "both"])
def test_relation_with_invalid_asserted_by_is_dropped(asserted_by: object) -> None:
    raw = _two_entities(_relation("e1", "e2", asserted_by=asserted_by))
    assert _validate(raw).relations == ()


def test_non_dict_relation_is_dropped() -> None:
    raw = _two_entities("e1 WORKS_AT e2", _relation("e1", "e2"))
    assert len(_validate(raw).relations) == 1


def test_duplicate_relations_keep_first() -> None:
    raw = _two_entities(
        _relation("e1", "e2", confidence=0.7), _relation("e1", "e2", "worksAt", confidence=0.9)
    )
    assert [r.confidence for r in _validate(raw).relations] == [0.7]


@pytest.mark.parametrize(
    "bad_entity",
    [
        "not a dict",
        {"name": "Acme", "class": "Company"},
        _entity("", "Acme", "Company"),
        _entity("e2", "   ", "Company"),
        _entity("e2", "Acme", ""),
        _entity("e2", "...", "Company"),
        _entity("e2", "Acme", 42),
    ],
)
def test_malformed_entity_and_its_relations_are_dropped(bad_entity: object) -> None:
    raw = {
        "entities": [_entity("e1", "Ana"), bad_entity, _entity("e3", "Cluj", "City")],
        "relations": [_relation("e1", "e2"), _relation("e1", "e3", "lives in")],
        "subclasses": [],
    }
    result = _validate(raw)
    assert [e.ref for e in result.entities] == ["e1", "e3"]
    assert [r.predicate for r in result.relations] == ["LIVES_IN"]


def test_duplicate_entity_ref_keeps_first() -> None:
    raw = {"entities": [_entity("e1", "Ana"), _entity("e1", "Bob")], "relations": []}
    assert [e.name for e in _validate(raw).entities] == ["Ana"]


def test_invalid_aliases_become_empty() -> None:
    raw = {"entities": [_entity("e1", "Ana", aliases="Ana P.")]}
    assert _validate(raw).entities[0].aliases == ()


@pytest.mark.parametrize("properties", ["x", None, ["a"]])
def test_non_dict_properties_become_empty(properties: object) -> None:
    raw = {"entities": [_entity("e1", "Ana", properties=properties)]}
    assert _validate(raw).entities[0].properties == {}


def test_non_scalar_property_values_are_dropped() -> None:
    props = {
        "city": "Cluj",
        "age": 30,
        "height": 1.7,
        "active": True,
        "tags": ["a"],
        "address": {"street": "x"},
        "score": float("inf"),
        "nothing": None,
        "--": "bad key",
    }
    raw = {"entities": [_entity("e1", "Ana", properties=props)]}
    assert _validate(raw).entities[0].properties == {
        "city": "Cluj",
        "age": 30,
        "height": 1.7,
        "active": True,
    }


def test_invalid_subclass_pairs_are_dropped() -> None:
    raw = {
        "entities": [],
        "relations": [],
        "subclasses": [
            "not a dict",
            {"sub": "laptops", "super": "laptop"},
            {"sub": "!!", "super": "Device"},
            {"sub": "Laptop"},
            {"sub": "laptops", "super": "computers"},
            {"sub": "Laptop", "super": "Computer"},
        ],
    }
    assert _validate(raw).subclasses == (ExtractedSubclass("Laptop", "Computer"),)


# --- AC4: caps -------------------------------------------------------------------------------


def test_entities_capped_at_max_items() -> None:
    raw = {"entities": [_entity(f"e{i}", f"Person {i}") for i in range(5)]}
    assert [e.ref for e in _validate(raw, max_items=3).entities] == ["e0", "e1", "e2"]


def test_relations_capped_at_max_items() -> None:
    raw = {
        "entities": [_entity("e1", "Ana"), _entity("e2", "Bob")],
        "relations": [_relation("e1", "e2", f"rel {chr(97 + i)}") for i in range(5)],
    }
    assert [r.predicate for r in _validate(raw, max_items=2).relations] == ["REL_A", "REL_B"]


def test_subclasses_capped_at_max_items() -> None:
    raw = {"subclasses": [{"sub": f"Kind{chr(65 + i)}", "super": "Thing"} for i in range(4)]}
    assert len(_validate(raw, max_items=2).subclasses) == 2


def test_relations_to_entities_cut_by_cap_are_dropped() -> None:
    raw = {
        "entities": [_entity("e1", "Ana"), _entity("e2", "Bob"), _entity("e3", "Cy")],
        "relations": [_relation("e1", "e3", "knows"), _relation("e1", "e2", "knows")],
    }
    result = _validate(raw, max_items=2)
    assert [(r.subject_ref, r.object_ref) for r in result.relations] == [("e1", "e2")]


# --- AC5: non-dict / missing lists -----------------------------------------------------------


@pytest.mark.parametrize("raw", [None, [], "text", 42, ["entities"]])
def test_non_dict_input_returns_empty_extraction(raw: object) -> None:
    result = _validate(raw)
    assert result == Extraction()
    assert result.is_empty


@pytest.mark.parametrize(
    "raw",
    [{}, {"entities": "x", "relations": {}, "subclasses": None}, {"other": []}],
)
def test_missing_or_non_list_top_level_returns_empty_extraction(raw: dict[str, Any]) -> None:
    assert _validate(raw) == Extraction()


def test_missing_subclasses_keeps_entities_and_relations() -> None:
    raw = _two_entities(_relation("e1", "e2"))
    del raw["subclasses"]
    result = _validate(raw)
    assert (len(result.entities), len(result.relations), result.subclasses) == (2, 1, ())
    assert not result.is_empty


@pytest.mark.parametrize("min_confidence", [-0.1, 1.1, float("nan")])
def test_invalid_min_confidence_argument_is_rejected(min_confidence: float) -> None:
    with pytest.raises(ValueError, match="min_confidence"):
        _validate({}, min_confidence=min_confidence)


def test_invalid_max_items_argument_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_items"):
        _validate({}, max_items=0)
