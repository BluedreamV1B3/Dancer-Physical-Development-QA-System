"""
Seed data generator for CRUM-RAG knowledge base.

The JSON files in data/knowledge_base/ are already populated with curated content.
This script validates that all required files exist and have the expected record counts.
Run it to verify data integrity before graph ingestion.
"""

import json
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base")

EXPECTED_COUNTS = {
    "skills.json": 8,
    "techniques.json": 6,
    "concepts.json": 8,
    "analogies.json": 8,
    "body_parts.json": 14,
    "relationships.json": None,  # dict, not list
}

EXPECTED_RELATIONSHIP_COUNTS = {
    "REQUIRES_TECHNIQUE": 7,
    "BUILDS_ON": 6,
    "GROUNDED_IN": 7,
    "HAS_ANALOGY": 9,
    "INVOLVES_BODY_PART": 6,  # 6 entries (each with a list of body parts)
    "RELATED_TO": 6,
}


def validate_seed_data() -> bool:
    """Validate that all seed data files exist and have correct record counts."""
    all_ok = True

    for filename, expected_count in EXPECTED_COUNTS.items():
        filepath = os.path.join(DATA_DIR, filename)

        if not os.path.exists(filepath):
            print(f"  [MISSING] {filename}")
            all_ok = False
            continue

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        if expected_count is None:
            # relationships.json is a dict
            if not isinstance(data, dict):
                print(f"  [ERROR] {filename}: expected dict, got {type(data).__name__}")
                all_ok = False
            else:
                for rel_type, expected in EXPECTED_RELATIONSHIP_COUNTS.items():
                    actual = len(data.get(rel_type, []))
                    if actual != expected:
                        print(f"  [WARN] {filename}.{rel_type}: expected {expected}, got {actual}")
                        all_ok = False
                    else:
                        print(f"  [OK] {filename}.{rel_type}: {actual} records")
        else:
            actual = len(data)
            if actual != expected_count:
                print(f"  [WARN] {filename}: expected {expected_count}, got {actual}")
                all_ok = False
            else:
                print(f"  [OK] {filename}: {actual} records")

    return all_ok


if __name__ == "__main__":
    print("Validating seed data files...\n")
    ok = validate_seed_data()
    print(f"\n{'All checks passed.' if ok else 'Some checks failed — review warnings above.'}")
