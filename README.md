# CRUM-RAG

Cognitive Representational Utility Model Retrieval-Augmented Generation for robotic dance instruction.

CRUM-RAG generates dance teaching responses in three distinct cognitive formats:

- `images`: mental imagery and spatial simulation
- `rules`: procedural, if-then step-based instruction
- `analogies`: structural mappings to familiar mechanical systems


## Why This Project Exists

Traditional instruction often gives the same explanation to every learner. CRUM-RAG explores a different idea: the same motor skill can be taught through different representational styles depending on the learner's cognitive needs.

This repository applies that idea to robotic dance skills such as:

- Dimestop
- Body Isolation
- Pop / Hit
- Waving
- Beat Synchronization

## Key Features

- Three mode-aware prompting strategies grounded in CRUM-style representations
- Hybrid retrieval over a local knowledge graph plus vector similarity
- Offline-capable local fallback for embeddings and generation
- Automatic upgrade to OpenAI embeddings and generation when `OPENAI_API_KEY` is set
- Streamlit interface for interactive querying
- Batch experiment runner for cross-mode comparison
- Evaluation utilities for structural distinctiveness, retrieval behavior, and LLM judging

## Architecture

```mermaid
graph TD
    A[User Query] --> B[Retriever]
    B --> C1[Vector Search Over Nodes]
    B --> C2[Graph Traversal From Top Skills]
    C1 --> D[Mode-Aware Context Builder]
    C2 --> D
    D --> E[Instruction Generator]
    E --> F[Structured JSON Output]
    F --> G[Evaluation Pipeline]
```

### Knowledge Graph Entities

- `Skill`
- `Technique`
- `Concept`
- `Analogy`
- `BodyPart`

### Relationship Types

- `REQUIRES_TECHNIQUE`
- `BUILDS_ON`
- `GROUNDED_IN`
- `HAS_ANALOGY`
- `INVOLVES_BODY_PART`
- `RELATED_TO`

## Quick Start

### 1. Install dependencies

Core local runtime:

```bash
pip install -r requirements.txt
```

Optional OpenAI runtime:

```bash
pip install -r requirements-openai.txt
```

### 2. Configure environment

Copy the example file and optionally add your OpenAI key:

```bash
cp .env.example .env
```

If no key is provided, the app still runs with local fallback components.

### 3. Build the graph store

```bash
python ingestion/build_graph.py
```

This generates [data/graph_store.json](./data/graph_store.json) from the curated seed knowledge base.

### 4. Run the app

```bash
streamlit run app.py
```

Then open the local URL printed by Streamlit, typically `http://localhost:8501`.

## Running the Main Workflows

### Single pipeline query

```bash
python rag/pipeline.py
```

### Batch experiment

```bash
python evaluation/run_experiment.py
```

### Tests

```bash
python -m pytest tests -v
```

## Runtime Behavior

The system supports two practical operating modes:

### Local mode

Used when `OPENAI_API_KEY` is not available.

- hashed local embeddings
- template-based generation
- fully offline execution for the main app flow

### Hosted mode

Used when `OPENAI_API_KEY` is available.

- `text-embedding-3-small` embeddings
- `gpt-4o` generation
- higher-quality retrieval and generation behavior

## Repository Structure

```text
crum-rag/
|-- app.py
|-- config.py
|-- graph_store.py
|-- requirements.txt
|-- requirements-openai.txt
|-- README.md
|-- TECHNOLOGY_HANDBOOK.md
|-- data/
|   |-- graph_store.json
|   `-- knowledge_base/
|       |-- analogies.json
|       |-- body_parts.json
|       |-- concepts.json
|       |-- relationships.json
|       |-- skills.json
|       `-- techniques.json
|-- ingestion/
|   |-- build_graph.py
|   |-- schema.py
|   `-- seed_data.py
|-- rag/
|   |-- embeddings.py
|   |-- generator.py
|   |-- pipeline.py
|   |-- prompts.py
|   `-- retriever.py
|-- evaluation/
|   |-- analysis.ipynb
|   |-- llm_judge.py
|   |-- metrics.py
|   `-- run_experiment.py
`-- tests/
    `-- test_pipeline.py
```

## Outputs

The system writes artifacts into [results](./results):

- experiment JSON outputs
- flattened CSV exports
- judged result files when LLM-based scoring is run

## Documentation

For a detailed technical handbook covering the architecture, dataset design, experiment setup, and evaluation logic, see [TECHNOLOGY_HANDBOOK.md](./TECHNOLOGY_HANDBOOK.md).

## Current Notes and Future Directions

- The project was originally designed around a graph-based RAG workflow using Neo4j which needs Docker, and now runs without Docker by default. Instead of requiring Neo4j, the ingestion step builds a local graph store from curated JSON knowledge files, and the runtime retrieves from that local store. 
- The evaluation is currently simple, need to develop evaluation framework across evaluation dimensions.
- Future will include injury prevention knowledge and personalized generations.
- Dynamic Retrieval Allocation. The current retriever uses fixed per-node-type slot allocations determined solely by the selected mode — every query within a mode retrieves the same number of Skill, Technique, Analogy, and Concept nodes regardless of query content. A future improvement would replace fixed slots with a unified ranked retrieval approach: score all candidate nodes in a single list, apply mode-specific score multipliers (e.g., boost Analogy node scores by 1.5× in Analogies mode), and take the top-K overall. This would allow query semantics and mode preference to interact dynamically, producing retrieval sets that are both mode-aware and query-sensitive
