"""
Batch experiment runner: N queries x 3 modes -> results JSON + CSV.
"""

from __future__ import annotations

import json
import os
import sys
import csv
from datetime import datetime

try:  # pragma: no cover - optional dependency
    import pandas as pd
except ImportError:  # pragma: no cover - fallback handled below
    pd = None

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rag.pipeline import run_query

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

EXPERIMENT_QUERIES = [
    "How do I synchronize my movements to the beat?",
    "Explain rhythmic subdivision in robotic dance",
    "How do I stay on tempo during freestyle?",
    "How can I create variations in my freestyle?",
    "How do I combine Dimestop and Body Isolation creatively?",
    "How do I develop my own robotic dance style?",
    "How do I perform a Dimestop?",
    "Explain Body Isolation for beginners",
    "How do I execute a clean pop/hit?",
    "What techniques help with waving in robotic dance?",
]

MODES = ["images", "rules", "analogies"]


def run_experiment(queries: list[str] = None, modes: list[str] = None) -> list[dict]:
    if queries is None:
        queries = EXPERIMENT_QUERIES
    if modes is None:
        modes = MODES

    os.makedirs(RESULTS_DIR, exist_ok=True)

    results = []
    total = len(queries) * len(modes)
    count = 0

    for query in queries:
        for mode in modes:
            count += 1
            print(f"[{count}/{total}] Query: '{query[:50]}...' | Mode: {mode}")

            try:
                result = run_query(query, mode)
                results.append(result)
                print(f"  -> OK ({len(result.get('instruction', ''))} chars)")
            except Exception as error:
                print(f"  -> ERROR: {error}")
                results.append(
                    {
                        "query": query,
                        "mode": mode,
                        "error": str(error),
                        "timestamp": datetime.utcnow().isoformat(),
                    }
                )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(RESULTS_DIR, f"experiment_{timestamp}.json")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {json_path}")

    csv_path = os.path.join(RESULTS_DIR, f"experiment_{timestamp}.csv")
    _export_csv(results, csv_path)
    print(f"CSV exported to: {csv_path}")

    return results


def _export_csv(results: list[dict], csv_path: str):
    rows = []
    for result in results:
        if "error" in result:
            rows.append(
                {
                    "query": result["query"],
                    "mode": result["mode"],
                    "error": result["error"],
                }
            )
            continue

        complexity = result.get("complexity_estimate", {})
        rows.append(
            {
                "query": result["query"],
                "mode": result["mode"],
                "learner_level": result.get("learner_level", ""),
                "model": result.get("model", ""),
                "instruction_length": len(result.get("instruction", "")),
                "word_count": complexity.get("word_count", ""),
                "cognitive_markers": "; ".join(result.get("cognitive_markers", [])),
                "num_retrieved_chunks": len(result.get("retrieved_chunks", [])),
                "timestamp": result.get("timestamp", ""),
                "rule_count": complexity.get("rule_count", ""),
                "step_count": complexity.get("step_count", ""),
                "spatial_terms_count": complexity.get("spatial_terms_count", ""),
                "visualization_cues_count": complexity.get("visualization_cues_count", ""),
                "analogy_count": complexity.get("analogy_count", ""),
                "mapping_count": complexity.get("mapping_count", ""),
            }
        )

    if pd is not None:
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        return

    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run_experiment()
