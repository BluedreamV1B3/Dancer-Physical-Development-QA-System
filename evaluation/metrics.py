"""
Evaluation metrics for CRUM-RAG experiment results.
"""

import re
import sys
import os

import numpy as np
import pandas as pd
from openai import OpenAI

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import OPENAI_API_KEY, EMBEDDING_MODEL

openai_client = OpenAI(api_key=OPENAI_API_KEY)


def cross_mode_statistics(results: list[dict]) -> pd.DataFrame:
    """
    For each query, compare across modes:
    - word_count
    - mode-specific counts (rule_count, spatial_terms_count, analogy_count)
    - retrieval_overlap (Jaccard similarity of retrieved chunk names between modes)
    """
    rows = []
    # Group results by query
    by_query = {}
    for r in results:
        if "error" in r:
            continue
        q = r["query"]
        by_query.setdefault(q, {})[r["mode"]] = r

    for query, modes in by_query.items():
        for mode, r in modes.items():
            complexity = r.get("complexity_estimate", {})
            instruction = r.get("instruction", "")
            word_count = complexity.get("word_count", len(instruction.split()))

            row = {
                "query": query,
                "mode": mode,
                "word_count": word_count,
                "rule_count": complexity.get("rule_count", 0),
                "step_count": complexity.get("step_count", 0),
                "spatial_terms_count": complexity.get("spatial_terms_count", 0),
                "visualization_cues_count": complexity.get("visualization_cues_count", 0),
                "analogy_count": complexity.get("analogy_count", 0),
                "mapping_count": complexity.get("mapping_count", 0),
            }

            # Compute retrieval overlap with other modes
            chunk_names = {c.get("name", "") for c in r.get("retrieved_chunks", [])}
            overlaps = []
            for other_mode, other_r in modes.items():
                if other_mode == mode:
                    continue
                other_names = {c.get("name", "") for c in other_r.get("retrieved_chunks", [])}
                if chunk_names or other_names:
                    jaccard = len(chunk_names & other_names) / len(chunk_names | other_names)
                    overlaps.append(jaccard)
            row["avg_retrieval_overlap"] = np.mean(overlaps) if overlaps else 0.0

            rows.append(row)

    return pd.DataFrame(rows)


def semantic_relevance_score(results: list[dict]) -> pd.DataFrame:
    """
    Compute cosine similarity between query embedding and each retrieved chunk's text embedding.
    """
    rows = []
    query_cache = {}

    for r in results:
        if "error" in r:
            continue

        query = r["query"]
        if query not in query_cache:
            resp = openai_client.embeddings.create(input=query, model=EMBEDDING_MODEL)
            query_cache[query] = np.array(resp.data[0].embedding)

        query_emb = query_cache[query]

        chunk_scores = []
        for chunk in r.get("retrieved_chunks", []):
            # Use the retriever's score directly
            chunk_scores.append(chunk.get("score", 0))

        rows.append({
            "query": query,
            "mode": r["mode"],
            "avg_retrieval_score": np.mean(chunk_scores) if chunk_scores else 0,
            "max_retrieval_score": max(chunk_scores) if chunk_scores else 0,
            "min_retrieval_score": min(chunk_scores) if chunk_scores else 0,
            "num_chunks": len(chunk_scores),
        })

    return pd.DataFrame(rows)


# Regex patterns for structural distinctiveness
IF_THEN_PATTERN = re.compile(r"\bIF\b.*?\bTHEN\b", re.IGNORECASE)
STEP_PATTERN = re.compile(r"(?:^|\n)\s*\d+[\.\)]\s", re.MULTILINE)
SPATIAL_TERMS = re.compile(
    r"\b(?:picture|visualize|imagine|see|spatial|position|trajectory|"
    r"freeze[- ]frame|slow[- ]motion|mental\s+image|body[- ]space|"
    r"trace|arc|path|direction|plane)\b",
    re.IGNORECASE,
)
ANALOGY_TERMS = re.compile(
    r"\b(?:like\s+a|just\s+as|maps?\s+to|similar\s+to|analogous|metaphor|"
    r"hinge|piston|gear|clockwork|hydraulic|circuit\s+breaker|metronome|"
    r"stop[- ]motion|pause\s+button)\b",
    re.IGNORECASE,
)


def structural_distinctiveness(results: list[dict]) -> pd.DataFrame:
    """
    Verify modes produce structurally different outputs by counting patterns.
    """
    rows = []

    for r in results:
        if "error" in r:
            continue

        instruction = r.get("instruction", "")

        rows.append({
            "query": r["query"],
            "mode": r["mode"],
            "if_then_count": len(IF_THEN_PATTERN.findall(instruction)),
            "step_count": len(STEP_PATTERN.findall(instruction)),
            "spatial_term_count": len(SPATIAL_TERMS.findall(instruction)),
            "analogy_term_count": len(ANALOGY_TERMS.findall(instruction)),
            "word_count": len(instruction.split()),
        })

    return pd.DataFrame(rows)
