"""
Hybrid retriever for CRUM-RAG using a local file-backed graph store.

Mode-aware context assembly:
  - Images: prioritize spatial/body-part information
  - Rules: prioritize procedural/joint-action information
  - Analogies: prioritize analogy mappings
"""

from __future__ import annotations

from graph_store import get_skill_graph_context, load_graph_store, search_nodes
from rag.embeddings import get_embedding


def retrieve(query: str, mode: str, top_k: int = 5, driver=None) -> dict:
    """
    Hybrid retrieval: vector search across all node types + graph traversal.

    The ``driver`` argument is kept for backward compatibility and is ignored in
    the local backend.
    """
    store = load_graph_store()
    query_embedding = get_embedding(query)
    chunks = []
    graph_data = {}

    skill_k = top_k
    tech_k = top_k if mode == "rules" else 3
    concept_k = 3
    analogy_k = top_k if mode == "analogies" else 3

    skill_results = search_nodes(store, "Skill", query_embedding, skill_k, query_text=query)
    skill_names = []
    for record in skill_results:
        chunks.append(
            {
                "text": record["description"],
                "node_type": "Skill",
                "score": record["score"],
                "name": record["name"],
            }
        )
        skill_names.append(record["name"])

    technique_results = search_nodes(store, "Technique", query_embedding, tech_k, query_text=query)
    for record in technique_results:
        chunks.append(
            {
                "text": record["description"],
                "node_type": "Technique",
                "score": record["score"],
                "name": record["name"],
                "body_parts": record["body_parts"],
                "joint_actions": record["joint_actions"],
            }
        )

    concept_results = search_nodes(store, "Concept", query_embedding, concept_k, query_text=query)
    for record in concept_results:
        chunks.append(
            {
                "text": record["description"],
                "node_type": "Concept",
                "score": record["score"],
                "name": record["name"],
            }
        )

    analogy_results = search_nodes(store, "Analogy", query_embedding, analogy_k, query_text=query)
    for record in analogy_results:
        chunks.append(
            {
                "text": record["mapping_description"],
                "node_type": "Analogy",
                "score": record["score"],
                "name": record["name"],
            }
        )

    for skill_name in skill_names[:3]:
        graph_data[skill_name] = get_skill_graph_context(store, skill_name)

    chunks.sort(key=lambda chunk: chunk["score"], reverse=True)
    graph_context = _assemble_context(graph_data, mode)

    return {
        "chunks": chunks,
        "graph_context": graph_context,
    }


def _assemble_context(graph_data: dict, mode: str) -> str:
    sections = []

    for skill_name, data in graph_data.items():
        if mode == "images":
            sections.append(_format_images_context(skill_name, data))
        elif mode == "rules":
            sections.append(_format_rules_context(skill_name, data))
        elif mode == "analogies":
            sections.append(_format_analogies_context(skill_name, data))

    return "\n\n".join(sections)


def _format_images_context(skill_name: str, data: dict) -> str:
    lines = [f"=== SKILL: {skill_name} ==="]

    if data["body_parts"]:
        lines.append(f"\nBODY PARTS INVOLVED: {', '.join(data['body_parts'])}")

    lines.append("\nSPATIAL DETAILS:")
    for tech in data["techniques"]:
        lines.append(f"  Technique: {tech['name']}")
        lines.append(f"  {tech['description']}")
        if tech.get("body_parts"):
            lines.append(f"  Body segments: {', '.join(tech['body_parts'])}")

    lines.append("\nTHEORETICAL GROUNDING:")
    for concept in data["concepts"]:
        if concept.get("domain") in ("embodied_cognition", "physical_development"):
            lines.append(f"  {concept['name']}: {concept['description']}")

    return "\n".join(lines)


def _format_rules_context(skill_name: str, data: dict) -> str:
    lines = [f"=== SKILL: {skill_name} ==="]

    lines.append("\nPROCEDURAL COMPONENTS:")
    for tech in data["techniques"]:
        lines.append(f"  Technique: {tech['name']}")
        if tech.get("joint_actions"):
            for index, action in enumerate(tech["joint_actions"], 1):
                lines.append(f"    {index}. {action}")

    lines.append("\nTECHNIQUE DETAILS:")
    for tech in data["techniques"]:
        lines.append(f"  {tech['name']}: {tech['description']}")

    lines.append("\nTHEORETICAL GROUNDING:")
    for concept in data["concepts"]:
        if concept.get("domain") in ("motor_learning", "cognitive_load"):
            lines.append(f"  {concept['name']}: {concept['description']}")

    return "\n".join(lines)


def _format_analogies_context(skill_name: str, data: dict) -> str:
    lines = [f"=== SKILL: {skill_name} ==="]

    lines.append("\nAVAILABLE ANALOGIES:")
    for analogy in data["analogies"]:
        lines.append(
            f"  {analogy['source_domain']} -> {analogy['target_domain']}: "
            f"{analogy['mapping_description']}"
        )

    lines.append("\nTECHNIQUE CONTEXT:")
    for tech in data["techniques"]:
        lines.append(f"  {tech['name']}: {tech['description'][:200]}...")

    lines.append("\nTHEORETICAL GROUNDING:")
    for concept in data["concepts"]:
        lines.append(f"  {concept['name']}: {concept['description']}")

    return "\n".join(lines)
