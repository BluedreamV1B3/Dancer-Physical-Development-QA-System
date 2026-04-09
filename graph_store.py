"""
Local file-backed graph store for CRUM-RAG.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from config import GRAPH_STORE_PATH
from rag.embeddings import cosine_similarity, describe_embedding_backend, get_embedding


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "knowledge_base"
TOKEN_PATTERN = re.compile(r"[a-z0-9']+")

NODE_FILE_MAP = {
    "Skill": "skills.json",
    "Technique": "techniques.json",
    "Concept": "concepts.json",
    "Analogy": "analogies.json",
    "BodyPart": "body_parts.json",
}

EXPECTED_NODE_COUNTS = {
    "Analogy": 8,
    "BodyPart": 14,
    "Concept": 8,
    "Skill": 8,
    "Technique": 6,
}

EXPECTED_REL_COUNTS = {
    "BUILDS_ON": 6,
    "GROUNDED_IN": 7,
    "HAS_ANALOGY": 9,
    "INVOLVES_BODY_PART": 42,
    "RELATED_TO": 6,
    "REQUIRES_TECHNIQUE": 7,
}


def load_json(filename: str):
    with (DATA_DIR / filename).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_local_graph_store(output_path: str | None = None) -> dict:
    skills = load_json("skills.json")
    techniques = load_json("techniques.json")
    concepts = load_json("concepts.json")
    analogies = load_json("analogies.json")
    body_parts = load_json("body_parts.json")
    relationships = load_json("relationships.json")

    store = {
        "metadata": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "embedding_backend": describe_embedding_backend(),
        },
        "nodes": {
            "Skill": [_with_embedding(skill, skill["description"]) for skill in skills],
            "Technique": [_with_embedding(technique, technique["description"]) for technique in techniques],
            "Concept": [_with_embedding(concept, concept["description"]) for concept in concepts],
            "Analogy": [
                _with_embedding(
                    {
                        **analogy,
                        "name": f"{analogy['source_domain']} -> {analogy['target_domain']}",
                    },
                    analogy["mapping_description"],
                )
                for analogy in analogies
            ],
            "BodyPart": body_parts,
        },
        "relationships": relationships,
    }

    if output_path is not None:
        save_graph_store(store, output_path)

    return store


def _with_embedding(node: dict, text: str) -> dict:
    return {**node, "embedding": get_embedding(text)}


def save_graph_store(store: dict, output_path: str | None = None) -> Path:
    target = Path(output_path or GRAPH_STORE_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=target.parent,
        delete=False,
        suffix=".tmp",
    ) as handle:
        json.dump(store, handle, indent=2, ensure_ascii=False)
        temp_path = Path(handle.name)

    temp_path.replace(target)
    clear_graph_store_cache()
    return target


@lru_cache(maxsize=4)
def load_graph_store(store_path: str = GRAPH_STORE_PATH) -> dict:
    target = Path(store_path)
    if not target.exists():
        build_local_graph_store(str(target))

    try:
        with target.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError:
        build_local_graph_store(str(target))
        with target.open("r", encoding="utf-8") as handle:
            return json.load(handle)


def clear_graph_store_cache() -> None:
    load_graph_store.cache_clear()


def search_nodes(
    store: dict,
    label: str,
    query_embedding: list[float],
    top_k: int,
    query_text: str = "",
) -> list[dict]:
    query_tokens = set(TOKEN_PATTERN.findall(query_text.lower()))
    query_lower = query_text.lower()
    scored = []
    for node in store["nodes"].get(label, []):
        embedding = node.get("embedding")
        if embedding is None:
            continue
        score = cosine_similarity(query_embedding, embedding)
        score += _lexical_bonus(node, query_tokens, query_lower)
        scored.append({**node, "score": score})

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


def get_skill_graph_context(store: dict, skill_name: str) -> dict:
    technique_lookup = {node["name"]: node for node in store["nodes"]["Technique"]}
    concept_lookup = {node["name"]: node for node in store["nodes"]["Concept"]}
    analogy_lookup = {node["source_domain"]: node for node in store["nodes"]["Analogy"]}

    techniques = [
        technique_lookup[edge["to_technique"]]
        for edge in store["relationships"]["REQUIRES_TECHNIQUE"]
        if edge["from_skill"] == skill_name and edge["to_technique"] in technique_lookup
    ]

    analogies = []
    for technique in techniques:
        for edge in store["relationships"]["HAS_ANALOGY"]:
            if edge["from_technique"] == technique["name"]:
                analogy = analogy_lookup.get(edge["to_analogy_source"])
                if analogy is not None:
                    analogies.append(analogy)

    concepts = [
        concept_lookup[edge["to_concept"]]
        for edge in store["relationships"]["GROUNDED_IN"]
        if edge["from_skill"] == skill_name and edge["to_concept"] in concept_lookup
    ]

    body_parts = []
    for technique in techniques:
        for edge in store["relationships"]["INVOLVES_BODY_PART"]:
            if edge["from_technique"] == technique["name"]:
                body_parts.extend(edge["to_body_parts"])

    prerequisites = [
        edge["to_skill"]
        for edge in store["relationships"]["BUILDS_ON"]
        if edge["from_skill"] == skill_name
    ]

    return {
        "techniques": _dedupe_records(techniques, "name"),
        "analogies": _dedupe_records(analogies, "name"),
        "concepts": _dedupe_records(concepts, "name"),
        "body_parts": _dedupe_values(body_parts),
        "prerequisites": _dedupe_values(prerequisites),
    }


def verify_graph_store(store: dict) -> bool:
    all_ok = True

    for label, expected in EXPECTED_NODE_COUNTS.items():
        actual = len(store["nodes"].get(label, []))
        if actual != expected:
            all_ok = False

    relationship_counts = {
        "REQUIRES_TECHNIQUE": len(store["relationships"]["REQUIRES_TECHNIQUE"]),
        "BUILDS_ON": len(store["relationships"]["BUILDS_ON"]),
        "GROUNDED_IN": len(store["relationships"]["GROUNDED_IN"]),
        "HAS_ANALOGY": len(store["relationships"]["HAS_ANALOGY"]),
        "RELATED_TO": len(store["relationships"]["RELATED_TO"]),
        "INVOLVES_BODY_PART": sum(
            len(edge["to_body_parts"]) for edge in store["relationships"]["INVOLVES_BODY_PART"]
        ),
    }

    for relationship, expected in EXPECTED_REL_COUNTS.items():
        if relationship_counts.get(relationship) != expected:
            all_ok = False

    return all_ok


def _dedupe_records(records: list[dict], key: str) -> list[dict]:
    deduped = {}
    for record in records:
        deduped[record[key]] = record
    return list(deduped.values())


def _dedupe_values(values: list[str]) -> list[str]:
    ordered = []
    seen = set()
    for value in values:
        if value not in seen:
            ordered.append(value)
            seen.add(value)
    return ordered


def _lexical_bonus(node: dict, query_tokens: set[str], query_lower: str) -> float:
    if not query_tokens:
        return 0.0

    text_parts = []
    for key in (
        "name",
        "description",
        "mapping_description",
        "source_domain",
        "target_domain",
        "domain",
    ):
        value = node.get(key)
        if value:
            text_parts.append(str(value).lower())

    combined_text = " ".join(text_parts)
    node_tokens = set(TOKEN_PATTERN.findall(combined_text))
    if not node_tokens:
        return 0.0

    overlap = len(query_tokens & node_tokens) / len(query_tokens)
    bonus = overlap * 0.35

    name = str(node.get("name", "")).lower().strip()
    if name and name in query_lower:
        bonus += 0.75

    return bonus
