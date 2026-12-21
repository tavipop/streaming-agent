"""Ontology extraction model: schema, normalizers and validation. Pure (no I/O, no SDK types).

The extractor (knowledge/extractor.py) asks Claude for output matching `EXTRACTION_SCHEMA`.
`validate_extraction` turns that untrusted output into an `Extraction`: names are normalized
(classes `UpperCamelCase` singular, relation types `UPPER_SNAKE`, property keys `snake_case`,
entity `norm_name` casefolded without punctuation or leading article) and malformed items
are dropped. It never raises on bad model output.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias, cast

PropertyValue: TypeAlias = str | int | float | bool
AssertedBy: TypeAlias = Literal["user", "assistant"]

ASSERTERS: frozenset[str] = frozenset({"user", "assistant"})
RELATION_TYPE_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,40}$")
MAX_CLASS_NAME_LENGTH = 64

_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD_RE = re.compile(r"[^\W_]+")
_ARTICLES = frozenset({"the", "a", "an"})
_KEEP_FINAL_S = ("ss", "us", "is")

EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ref": {
                        "type": "string",
                        "description": "Local id, unique in this extraction (e1, e2, ...).",
                    },
                    "name": {"type": "string", "description": "Name as used in the exchange."},
                    "class": {
                        "type": "string",
                        "description": "Singular class name, e.g. Person, RetailStore.",
                    },
                    "class_description": {
                        "type": "string",
                        "description": "One sentence defining the class.",
                    },
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "properties": {
                        "type": "object",
                        "description": "Literal attributes of the entity (snake_case keys).",
                        "additionalProperties": {"type": ["string", "number", "boolean"]},
                    },
                },
                "required": ["ref", "name", "class", "class_description", "aliases", "properties"],
                "additionalProperties": False,
            },
        },
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subject_ref": {"type": "string"},
                    "predicate": {
                        "type": "string",
                        "description": "Relation type in UPPER_SNAKE_CASE, e.g. WORKS_AT.",
                    },
                    "predicate_description": {
                        "type": "string",
                        "description": "One sentence defining the relation type.",
                    },
                    "object_ref": {"type": "string"},
                    "asserted_by": {"type": "string", "enum": ["user", "assistant"]},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "evidence": {
                        "type": "string",
                        "description": "Short quote from the exchange that states the fact.",
                    },
                },
                "required": [
                    "subject_ref",
                    "predicate",
                    "predicate_description",
                    "object_ref",
                    "asserted_by",
                    "confidence",
                    "evidence",
                ],
                "additionalProperties": False,
            },
        },
        "subclasses": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"sub": {"type": "string"}, "super": {"type": "string"}},
                "required": ["sub", "super"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["entities", "relations", "subclasses"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class VocabularyEntry:
    """A known class or relation type, offered to the extractor for reuse."""

    name: str
    description: str
    usage_count: int = 0


@dataclass(frozen=True)
class ExtractedEntity:
    ref: str
    name: str
    norm_name: str
    class_name: str
    class_description: str = ""
    aliases: tuple[str, ...] = ()
    properties: Mapping[str, PropertyValue] = field(default_factory=dict)


@dataclass(frozen=True)
class ExtractedRelation:
    subject_ref: str
    predicate: str
    object_ref: str
    asserted_by: AssertedBy
    confidence: float
    predicate_description: str = ""
    evidence: str = ""


@dataclass(frozen=True)
class ExtractedSubclass:
    subclass: str
    superclass: str


@dataclass(frozen=True)
class Extraction:
    entities: tuple[ExtractedEntity, ...] = ()
    relations: tuple[ExtractedRelation, ...] = ()
    subclasses: tuple[ExtractedSubclass, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (self.entities or self.relations or self.subclasses)


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(_CAMEL_BOUNDARY_RE.sub(" ", text))


def _singular(word: str) -> str:
    if len(word) <= 3:
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("sses", "xes", "ches", "shes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(_KEEP_FINAL_S):
        return word[:-1]
    return word


def normalize_class_name(raw: str) -> str | None:
    """`"retail stores"` -> `"RetailStore"`; None if nothing usable remains."""
    words = [w.lower() for w in _words(raw)]
    if not words or not words[0][0].isalpha():
        return None
    words[-1] = _singular(words[-1])
    name = "".join(w[0].upper() + w[1:] for w in words)
    return name if len(name) <= MAX_CLASS_NAME_LENGTH else None


def normalize_relation_type(raw: str) -> str | None:
    """`"works at"` / `"employedBy"` -> `"WORKS_AT"` / `"EMPLOYED_BY"`; None if invalid."""
    name = "_".join(_words(raw)).upper()
    return name if RELATION_TYPE_RE.fullmatch(name) else None


def normalize_property_key(raw: str) -> str | None:
    """`"foundedYear"` / `"Founded year"` -> `"founded_year"`; None if nothing usable remains."""
    words = [w.lower() for w in _words(raw)]
    if not words or not words[0][0].isalpha():
        return None
    return "_".join(words)


def normalize_entity_name(raw: str) -> str:
    """Matching key for an entity: `"The Acme, Inc."` -> `"acme inc"`. May be empty."""
    words = _WORD_RE.findall(raw.casefold())
    if len(words) > 1 and words[0] in _ARTICLES:
        words = words[1:]
    return " ".join(words)


def validate_extraction(raw: object, *, min_confidence: float, max_items: int) -> Extraction:
    """Validate and normalize raw extractor output. Never raises on malformed `raw`.

    Malformed entities are dropped along with the relations that reference them. Relations are
    dropped for unknown refs, self-loops, invalid predicates, an `asserted_by` other than
    user/assistant, or a confidence outside [0, 1] or below `min_confidence`. Each list is
    capped at `max_items`; relations to entities cut by the cap are dropped.
    """
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError(f"min_confidence must be between 0 and 1, got {min_confidence!r}")
    if max_items < 1:
        raise ValueError(f"max_items must be a positive integer, got {max_items!r}")
    if not isinstance(raw, dict):
        return Extraction()
    entities = _entities(_list(raw, "entities"))[:max_items]
    refs = {entity.ref for entity in entities}
    relations = _relations(_list(raw, "relations"), refs, min_confidence)[:max_items]
    subclasses = _subclasses(_list(raw, "subclasses"))[:max_items]
    return Extraction(tuple(entities), tuple(relations), tuple(subclasses))


def _list(raw: dict[Any, Any], key: str) -> list[Any]:
    value = raw.get(key)
    return value if isinstance(value, list) else []


def _text(item: dict[Any, Any], key: str) -> str:
    value = item.get(key)
    return value.strip() if isinstance(value, str) else ""


def _entities(items: list[Any]) -> list[ExtractedEntity]:
    result: list[ExtractedEntity] = []
    seen: set[str] = set()
    for item in items:
        entity = _entity(item)
        if entity is not None and entity.ref not in seen:
            seen.add(entity.ref)
            result.append(entity)
    return result


def _entity(item: object) -> ExtractedEntity | None:
    if not isinstance(item, dict):
        return None
    ref, name = _text(item, "ref"), _text(item, "name")
    class_name = normalize_class_name(_text(item, "class"))
    norm_name = normalize_entity_name(name)
    if not (ref and name and class_name and norm_name):
        return None
    return ExtractedEntity(
        ref=ref,
        name=name,
        norm_name=norm_name,
        class_name=class_name,
        class_description=_text(item, "class_description"),
        aliases=_aliases(item.get("aliases")),
        properties=_properties(item.get("properties")),
    )


def _aliases(raw: object) -> tuple[str, ...]:
    if not isinstance(raw, list):
        return ()
    stripped = (alias.strip() for alias in raw if isinstance(alias, str))
    return tuple(dict.fromkeys(alias for alias in stripped if alias))


def _properties(raw: object) -> dict[str, PropertyValue]:
    if not isinstance(raw, dict):
        return {}
    result: dict[str, PropertyValue] = {}
    for key, value in raw.items():
        norm_key = normalize_property_key(key) if isinstance(key, str) else None
        if norm_key is None or norm_key in result or not _is_scalar(value):
            continue
        result[norm_key] = cast(PropertyValue, value)
    return result


def _is_scalar(value: object) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    return isinstance(value, str | int | bool)


def _relations(items: list[Any], refs: set[str], min_confidence: float) -> list[ExtractedRelation]:
    result: list[ExtractedRelation] = []
    seen: set[tuple[str, str, str]] = set()
    for item in items:
        relation = _relation(item, refs, min_confidence)
        if relation is None:
            continue
        key = (relation.subject_ref, relation.predicate, relation.object_ref)
        if key not in seen:
            seen.add(key)
            result.append(relation)
    return result


def _relation(item: object, refs: set[str], min_confidence: float) -> ExtractedRelation | None:
    if not isinstance(item, dict):
        return None
    subject, obj = _text(item, "subject_ref"), _text(item, "object_ref")
    predicate = normalize_relation_type(_text(item, "predicate"))
    asserted_by = item.get("asserted_by")
    confidence = item.get("confidence")
    if (
        subject not in refs
        or obj not in refs
        or subject == obj
        or predicate is None
        or asserted_by not in ASSERTERS
        or not _valid_confidence(confidence, min_confidence)
    ):
        return None
    return ExtractedRelation(
        subject_ref=subject,
        predicate=predicate,
        object_ref=obj,
        asserted_by=cast(AssertedBy, asserted_by),
        confidence=float(cast(float, confidence)),
        predicate_description=_text(item, "predicate_description"),
        evidence=_text(item, "evidence"),
    )


def _valid_confidence(value: object, min_confidence: float) -> bool:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    return min_confidence <= value <= 1.0


def _subclasses(items: list[Any]) -> list[ExtractedSubclass]:
    result: list[ExtractedSubclass] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        sub = normalize_class_name(_text(item, "sub"))
        sup = normalize_class_name(_text(item, "super"))
        if sub is None or sup is None or sub == sup:
            continue
        pair = ExtractedSubclass(sub, sup)
        if pair not in result:
            result.append(pair)
    return result
