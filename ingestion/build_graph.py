"""
Local graph ingestion script for CRUM-RAG.

Builds a file-backed graph store from the seed JSON files, writes it to disk,
and verifies the resulting node and relationship counts.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import GRAPH_STORE_PATH
from graph_store import (
    EXPECTED_NODE_COUNTS,
    EXPECTED_REL_COUNTS,
    build_local_graph_store,
    get_skill_graph_context,
    save_graph_store,
    verify_graph_store,
)


def print_verification(store: dict) -> None:
    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)

    print("\nNode counts:")
    for label, expected in sorted(EXPECTED_NODE_COUNTS.items()):
        actual = len(store["nodes"].get(label, []))
        status = "OK" if actual == expected else "WARN"
        print(f"  [{status}] {label}: {actual} (expected {expected})")

    print("\nRelationship counts:")
    actual_relationship_counts = {
        "REQUIRES_TECHNIQUE": len(store["relationships"]["REQUIRES_TECHNIQUE"]),
        "BUILDS_ON": len(store["relationships"]["BUILDS_ON"]),
        "GROUNDED_IN": len(store["relationships"]["GROUNDED_IN"]),
        "HAS_ANALOGY": len(store["relationships"]["HAS_ANALOGY"]),
        "RELATED_TO": len(store["relationships"]["RELATED_TO"]),
        "INVOLVES_BODY_PART": sum(
            len(edge["to_body_parts"]) for edge in store["relationships"]["INVOLVES_BODY_PART"]
        ),
    }

    for rel_type, expected in sorted(EXPECTED_REL_COUNTS.items()):
        actual = actual_relationship_counts.get(rel_type, 0)
        status = "OK" if actual == expected else "WARN"
        print(f"  [{status}] {rel_type}: {actual} (expected {expected})")

    print("\nSpot check - Dimestop subgraph:")
    dimestop_context = get_skill_graph_context(store, "Dimestop")
    for technique in dimestop_context["techniques"]:
        print(f"  REQUIRES_TECHNIQUE -> Technique: {technique['name']}")
    for concept in dimestop_context["concepts"]:
        print(f"  GROUNDED_IN -> Concept: {concept['name']}")
    for prerequisite in dimestop_context["prerequisites"]:
        print(f"  BUILDS_ON -> Skill: {prerequisite}")

    if verify_graph_store(store):
        print("\nAll verification checks passed!")
    else:
        print("\nSome checks failed - review warnings above.")


def main() -> None:
    print("CRUM-RAG Local Graph Ingestion")
    print("=" * 60)
    print(f"Writing graph store to: {GRAPH_STORE_PATH}")

    store = build_local_graph_store()
    output_path = save_graph_store(store, GRAPH_STORE_PATH)

    print("\nGraph store created successfully.")
    print(f"Output: {output_path}")
    print(f"Embedding backend: {store['metadata']['embedding_backend']}")
    print(
        "Summary: "
        + json.dumps(
            {label: len(nodes) for label, nodes in store["nodes"].items()},
            indent=2,
        )
    )

    print_verification(store)


if __name__ == "__main__":
    main()
