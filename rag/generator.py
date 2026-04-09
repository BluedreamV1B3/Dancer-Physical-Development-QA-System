"""
Instruction generation with an OpenAI path and an offline template fallback.
"""

from __future__ import annotations

import json
import re

from config import LLM_MODEL, OPENAI_API_KEY, RESOLVED_GENERATOR_BACKEND
from rag.prompts import MODE_PROMPTS

try:  # pragma: no cover - exercised only when optional dependency is installed
    from openai import OpenAI
except ImportError:  # pragma: no cover - offline mode does not require the package
    OpenAI = None


_openai_client = OpenAI(api_key=OPENAI_API_KEY) if OpenAI and OPENAI_API_KEY else None


def generate_instruction(
    mode: str,
    retrieved_chunks: list[dict],
    graph_context: str,
    query: str,
    learner_level: str = "novice",
) -> dict:
    """
    Generate a structured instruction with the configured backend.

    Returns a dict with: instruction, cognitive_markers, complexity_estimate.
    """
    if RESOLVED_GENERATOR_BACKEND == "openai" and _openai_client is not None:
        try:
            return _generate_with_openai(
                mode=mode,
                retrieved_chunks=retrieved_chunks,
                graph_context=graph_context,
                query=query,
                learner_level=learner_level,
            )
        except Exception:
            pass

    return _generate_with_template(
        mode=mode,
        retrieved_chunks=retrieved_chunks,
        graph_context=graph_context,
        query=query,
        learner_level=learner_level,
    )


def _generate_with_openai(
    mode: str,
    retrieved_chunks: list[dict],
    graph_context: str,
    query: str,
    learner_level: str,
) -> dict:
    system_prompt = MODE_PROMPTS[mode]

    context_parts = []
    if graph_context:
        context_parts.append("=== GRAPH CONTEXT ===\n" + graph_context)

    context_parts.append("=== RETRIEVED KNOWLEDGE CHUNKS ===")
    for chunk in retrieved_chunks[:8]:
        context_parts.append(
            f"[{chunk['node_type']}] (score: {chunk['score']:.3f}) {chunk.get('name', '')}\n"
            f"{chunk['text']}"
        )

    user_message = (
        f"Learner level: {learner_level}\n"
        f"Query: {query}\n\n"
        f"Retrieved knowledge:\n{'\n\n'.join(context_parts)}\n\n"
        f"Generate the instruction as a JSON object. Output ONLY valid JSON, no markdown fences."
    )

    response = _openai_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        temperature=0.7,
        response_format={"type": "json_object"},
    )

    raw_text = response.choices[0].message.content or ""
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text.strip())
    raw_text = re.sub(r"\s*```$", "", raw_text.strip())

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        return {
            "instruction": raw_text,
            "cognitive_markers": [],
            "complexity_estimate": {},
            "_parse_error": True,
        }


def _generate_with_template(
    mode: str,
    retrieved_chunks: list[dict],
    graph_context: str,
    query: str,
    learner_level: str,
) -> dict:
    skill_chunk = next((chunk for chunk in retrieved_chunks if chunk["node_type"] == "Skill"), None)
    technique_chunks = [chunk for chunk in retrieved_chunks if chunk["node_type"] == "Technique"][:3]
    analogy_chunks = [chunk for chunk in retrieved_chunks if chunk["node_type"] == "Analogy"][:2]

    if mode == "images":
        instruction = _images_template(query, learner_level, skill_chunk, technique_chunks)
        markers = [
            "spatial_reasoning",
            "mental_simulation",
            "visual_imagery",
            "kinesthetic_imagery",
        ]
    elif mode == "rules":
        instruction = _rules_template(query, learner_level, skill_chunk, technique_chunks)
        markers = [
            "procedural_encoding",
            "sequential_processing",
            "conditional_logic",
            "rule_application",
        ]
    else:
        instruction = _analogies_template(query, learner_level, skill_chunk, technique_chunks, analogy_chunks)
        markers = [
            "structural_mapping",
            "schema_formation",
            "analogical_transfer",
            "relational_reasoning",
        ]

    return {
        "instruction": instruction,
        "cognitive_markers": markers,
        "complexity_estimate": _estimate_complexity(instruction, mode),
        "backend": "template",
        "graph_context_used": bool(graph_context),
    }


def _images_template(
    query: str,
    learner_level: str,
    skill_chunk: dict | None,
    technique_chunks: list[dict],
) -> str:
    skill_name = skill_chunk["name"] if skill_chunk else "the movement"
    lead = (
        f"Picture yourself as a precise machine learning {skill_name} at a {learner_level} pace. "
        f"Before you move, run a slow-motion mental replay of the answer to '{query}'."
    )
    details = []
    for chunk in technique_chunks:
        body_parts = ", ".join(chunk.get("body_parts", [])[:4])
        details.append(
            f"Visualize {chunk['name'].lower()} as a clear freeze-frame through {body_parts}. "
            f"{chunk['text'][:180].rstrip()}."
        )

    close = (
        "As you execute, imagine each body segment arriving sharply into place, "
        "holding the position like a still image, then releasing without blur."
    )
    return "\n\n".join([lead, *details, close]).strip()


def _rules_template(
    query: str,
    learner_level: str,
    skill_chunk: dict | None,
    technique_chunks: list[dict],
) -> str:
    skill_name = skill_chunk["name"] if skill_chunk else "the movement"
    steps = [
        f"1. Set your posture for {skill_name} and match the movement difficulty to a {learner_level} learner.",
        f"2. IF you begin the phrase from '{query}', THEN choose one clear rhythm count and commit to it before moving.",
    ]

    step_number = 3
    for chunk in technique_chunks:
        actions = chunk.get("joint_actions", [])[:2]
        actions_text = "; ".join(actions) if actions else chunk["text"][:120].rstrip()
        steps.append(
            f"{step_number}. IF you apply {chunk['name']}, THEN execute {actions_text}."
        )
        step_number += 1

    steps.append(
        f"{step_number}. IF any body part drifts after the stop, THEN reduce speed and repeat until the endpoint is mechanically clean."
    )
    return "\n".join(steps)


def _analogies_template(
    query: str,
    learner_level: str,
    skill_chunk: dict | None,
    technique_chunks: list[dict],
    analogy_chunks: list[dict],
) -> str:
    skill_name = skill_chunk["name"] if skill_chunk else "the movement"
    lines = [
        f"Think of {skill_name} as a mechanical system scaled for a {learner_level} learner responding to '{query}'."
    ]

    if analogy_chunks:
        for chunk in analogy_chunks:
            lines.append(
                f"{chunk['name']} maps onto the dance action because {chunk['text'][:220].rstrip()}."
            )
    else:
        for chunk in technique_chunks[:2]:
            lines.append(
                f"Treat {chunk['name']} like a machine component: one part activates, transfers force, then resets without extra motion."
            )

    lines.append(
        "Use those mappings to judge every repetition: if the movement would break the machine metaphor, refine the shape until the structure is consistent."
    )
    return "\n\n".join(lines)


def _estimate_complexity(instruction: str, mode: str) -> dict:
    words = re.findall(r"\b\w+\b", instruction)
    metrics = {"word_count": len(words)}

    if mode == "images":
        spatial_terms = re.findall(
            r"\b(left|right|forward|back|arc|angle|position|space|frame|segment)\b",
            instruction.lower(),
        )
        visualization_terms = re.findall(
            r"\b(picture|visualize|imagine|replay|image|freeze-frame|slow-motion)\b",
            instruction.lower(),
        )
        metrics["spatial_terms_count"] = len(spatial_terms)
        metrics["visualization_cues_count"] = len(visualization_terms)
    elif mode == "rules":
        metrics["rule_count"] = len(re.findall(r"\bif\b", instruction.lower()))
        metrics["step_count"] = len(re.findall(r"^\d+\.", instruction, flags=re.MULTILINE))
    else:
        metrics["analogy_count"] = len(re.findall(r"\blike|maps|metaphor|system\b", instruction.lower()))
        metrics["mapping_count"] = len(re.findall(r"\bmap|maps|mapping\b", instruction.lower()))

    return metrics
