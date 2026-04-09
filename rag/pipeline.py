"""
Orchestrator pipeline: takes query + mode and returns a structured JSON result.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import LLM_MODEL
from rag.generator import generate_instruction
from rag.retriever import retrieve


def run_query(
    query: str,
    mode: str,
    learner_level: str = "novice",
    top_k: int = 5,
    driver=None,
) -> dict:
    """
    Full RAG pipeline: retrieve -> generate -> return structured result.

    The ``driver`` argument is retained for backward compatibility.
    """
    if mode not in ("images", "rules", "analogies"):
        raise ValueError(f"Invalid mode: {mode}. Must be 'images', 'rules', or 'analogies'.")

    retrieval_result = retrieve(query, mode, top_k=top_k, driver=driver)
    gen_result = generate_instruction(
        mode=mode,
        retrieved_chunks=retrieval_result["chunks"],
        graph_context=retrieval_result["graph_context"],
        query=query,
        learner_level=learner_level,
    )

    output_chunks = [
        {
            "text": chunk["text"][:500],
            "node_type": chunk["node_type"],
            "score": round(chunk["score"], 4),
            "name": chunk.get("name", ""),
        }
        for chunk in retrieval_result["chunks"]
    ]

    return {
        "query": query,
        "mode": mode,
        "learner_level": learner_level,
        "retrieved_chunks": output_chunks,
        "instruction": gen_result.get("instruction", ""),
        "cognitive_markers": gen_result.get("cognitive_markers", []),
        "complexity_estimate": gen_result.get("complexity_estimate", {}),
        "model": LLM_MODEL if gen_result.get("backend") != "template" else "template-local",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


if __name__ == "__main__":
    result = run_query("How do I perform a Dimestop?", "rules")
    print(json.dumps(result, indent=2))
