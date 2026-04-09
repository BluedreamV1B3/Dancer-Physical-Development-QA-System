"""
Basic tests for the CRUM-RAG pipeline.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from graph_store import EXPECTED_NODE_COUNTS, build_local_graph_store, verify_graph_store
from rag.pipeline import run_query
from rag.prompts import (
    ANALOGIES_SYSTEM_PROMPT,
    IMAGES_SYSTEM_PROMPT,
    MODE_PROMPTS,
    RULES_SYSTEM_PROMPT,
)


def test_mode_prompts_exist():
    assert "images" in MODE_PROMPTS
    assert "rules" in MODE_PROMPTS
    assert "analogies" in MODE_PROMPTS


def test_mode_prompts_are_distinct():
    assert "visualization" in IMAGES_SYSTEM_PROMPT.lower() or "spatial" in IMAGES_SYSTEM_PROMPT.lower()
    assert "if-then" in RULES_SYSTEM_PROMPT.lower() or "step-by-step" in RULES_SYSTEM_PROMPT.lower()
    assert "analogi" in ANALOGIES_SYSTEM_PROMPT.lower() or "metaphor" in ANALOGIES_SYSTEM_PROMPT.lower()


def test_mode_prompts_require_json():
    for mode, prompt in MODE_PROMPTS.items():
        assert "json" in prompt.lower(), f"{mode} prompt does not mention JSON"


def test_seed_data_files_exist():
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base")
    expected_files = [
        "skills.json",
        "techniques.json",
        "concepts.json",
        "analogies.json",
        "body_parts.json",
        "relationships.json",
    ]
    for filename in expected_files:
        filepath = os.path.join(data_dir, filename)
        assert os.path.exists(filepath), f"Missing: {filename}"


def test_seed_data_counts():
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base")

    with open(os.path.join(data_dir, "skills.json"), encoding="utf-8") as handle:
        assert len(json.load(handle)) == 8

    with open(os.path.join(data_dir, "techniques.json"), encoding="utf-8") as handle:
        assert len(json.load(handle)) == 6

    with open(os.path.join(data_dir, "concepts.json"), encoding="utf-8") as handle:
        assert len(json.load(handle)) == 8

    with open(os.path.join(data_dir, "analogies.json"), encoding="utf-8") as handle:
        assert len(json.load(handle)) == 8

    with open(os.path.join(data_dir, "body_parts.json"), encoding="utf-8") as handle:
        assert len(json.load(handle)) == 14


def test_relationships_structure():
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base")
    with open(os.path.join(data_dir, "relationships.json"), encoding="utf-8") as handle:
        relationships = json.load(handle)

    expected_types = [
        "REQUIRES_TECHNIQUE",
        "BUILDS_ON",
        "GROUNDED_IN",
        "HAS_ANALOGY",
        "INVOLVES_BODY_PART",
        "RELATED_TO",
    ]
    for relationship_type in expected_types:
        assert relationship_type in relationships, f"Missing relationship type: {relationship_type}"


def test_body_parts_consistency():
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base")

    with open(os.path.join(data_dir, "body_parts.json"), encoding="utf-8") as handle:
        valid_names = {body_part["name"] for body_part in json.load(handle)}

    with open(os.path.join(data_dir, "relationships.json"), encoding="utf-8") as handle:
        relationships = json.load(handle)

    for entry in relationships["INVOLVES_BODY_PART"]:
        for body_part in entry["to_body_parts"]:
            assert body_part in valid_names, (
                f"Body part '{body_part}' in {entry['from_technique']} "
                f"not found in body_parts.json"
            )


def test_local_graph_build_verifies():
    store = build_local_graph_store()

    assert verify_graph_store(store)
    assert {label: len(nodes) for label, nodes in store["nodes"].items()} == EXPECTED_NODE_COUNTS


def test_run_query_offline_pipeline():
    result = run_query("How do I perform a Dimestop?", "rules")

    assert result["mode"] == "rules"
    assert result["instruction"]
    assert result["retrieved_chunks"]
    assert result["complexity_estimate"]["step_count"] >= 3
