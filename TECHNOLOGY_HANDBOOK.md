# CRUM-RAG Technology Handbook

## 1. Project Overview

CRUM-RAG is a graph-grounded retrieval-augmented generation system for robotic dance instruction. Its core idea is that the same movement skill can be represented and taught in multiple cognitive formats rather than through a single generic explanation.

The system currently supports three instructional modes:

- `images`: spatial imagery, body-space visualization, mental simulation
- `rules`: explicit procedural decomposition, sequencing, and conditional logic
- `analogies`: structural mapping between dance mechanics and familiar external systems

The repository combines:

- a curated domain knowledge base
- a local graph storage layer
- a retriever that mixes vector search and graph traversal
- a generator that can operate either with OpenAI or offline templates
- experiment and evaluation pipelines for cross-mode comparison

## 2. Detailed Project Description

### 2.1 Problem Framing

Motor-skill instruction is often format-sensitive. Some learners respond best to mental imagery, others to step-by-step procedures, and others to analogical structures that help them transfer an idea into movement.

CRUM-RAG operationalizes that hypothesis by:

1. storing robotic dance knowledge in a structured graph
2. retrieving graph-grounded evidence for a user query
3. reformatting the answer according to one of three cognitive modes
4. measuring whether those outputs are actually distinct and useful

### 2.2 Domain Focus

The current knowledge base focuses on robotic dance and adjacent movement-learning concepts, including:

- foundational movement skills
- movement techniques and biomechanics
- learning and cognition concepts
- body-part references
- analogical mappings to mechanical systems

### 2.3 Runtime Flow

At runtime, the system:

1. receives a dance-learning query
2. embeds the query
3. searches across graph nodes by similarity
4. expands context through graph relationships from top-ranked skills
5. assembles mode-specific context
6. generates a structured instruction
7. records output for UI use, batch experiments, or evaluation

## 3. Detailed Project Structure

```text
crum-rag/
|-- app.py
|-- config.py
|-- graph_store.py
|-- README.md
|-- TECHNOLOGY_HANDBOOK.md
|-- requirements.txt
|-- requirements-openai.txt
|-- data/
|   |-- graph_store.json
|   `-- knowledge_base/
|       |-- skills.json
|       |-- techniques.json
|       |-- concepts.json
|       |-- analogies.json
|       |-- body_parts.json
|       `-- relationships.json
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

### 3.1 Root Files

#### `app.py`

Streamlit user interface for entering a query, selecting a mode, and rendering the generated instruction plus retrieved evidence.

#### `config.py`

Central configuration for:

- backend selection
- OpenAI usage
- graph store path
- embedding dimensions

#### `graph_store.py`

Implements the local graph backend. Responsibilities include:

- building the graph store from seed files
- saving and loading graph artifacts
- similarity search over embedded nodes
- graph-context expansion from relationships
- store verification

## 3.2 Data Layer

### `data/knowledge_base`

Curated source-of-truth JSON files.

#### `skills.json`

Contains high-level movement skills such as Dimestop, Waving, and Beat Synchronization.

#### `techniques.json`

Contains biomechanical or instructional mechanisms such as Joint Locking and Controlled Deceleration.

#### `concepts.json`

Contains theoretical concepts from embodied cognition, motor learning, cognitive load, and physical development.

#### `analogies.json`

Contains explicit mappings between dance mechanics and source domains such as:

- door hinge
- hydraulic brake system
- piston
- stop-motion animation
- metronome

#### `body_parts.json`

Contains referenced body segments for grounding and traversal.

#### `relationships.json`

Defines graph connectivity across the entire knowledge base.

### `data/graph_store.json`

Generated artifact used at runtime. It stores:

- node payloads
- embeddings
- relationship lists
- graph metadata such as build time and embedding backend

## 3.3 Ingestion Layer

### `ingestion/build_graph.py`

Builds the local graph store from the JSON seed files and verifies the final structure.

### `ingestion/seed_data.py`

Validates seed data presence and expected counts.

### `ingestion/schema.py`

Legacy Neo4j schema setup logic from the original graph-database version. It remains useful as historical reference, but the default runtime no longer depends on Docker or Neo4j.

## 3.4 Retrieval and Generation Layer

### `rag/embeddings.py`

Provides two embedding paths:

- OpenAI embeddings
- deterministic hashed local embeddings for offline use

### `rag/retriever.py`

Performs hybrid retrieval:

- vector similarity over `Skill`, `Technique`, `Concept`, and `Analogy` nodes
- graph traversal from top-ranked skills to techniques, concepts, analogies, body parts, and prerequisites

### `rag/prompts.py`

Contains the three system prompts that enforce mode-specific constraints.

### `rag/generator.py`

Provides two generation paths:

- OpenAI JSON generation
- template-based fallback generation

### `rag/pipeline.py`

End-to-end orchestration:

- retrieve
- generate
- package structured output

## 3.5 Evaluation Layer

### `evaluation/run_experiment.py`

Runs a batch of preset queries across all modes and exports:

- JSON results
- flattened CSV summaries

### `evaluation/metrics.py`

Computes analytics for:

- cross-mode statistics
- retrieval overlap
- structural distinctiveness
- retrieval score summaries

### `evaluation/llm_judge.py`

Requests LLM-based evaluation on each generated output and scores:

- representational fidelity
- clarity
- embodied grounding
- completeness

### `evaluation/analysis.ipynb`

Notebook-based exploratory analysis for comparing experiment outputs.

## 4. Technology Stack

## 4.1 Core Language and Runtime

- Python 3.11+

## 4.2 Application and Interface

- Streamlit for the interactive UI

## 4.3 Retrieval and Data Representation

- local JSON-backed graph representation
- vector similarity over embedded text-bearing nodes
- graph expansion through explicit relationship traversal

## 4.4 Model and LLM Layer

Optional hosted stack:

- OpenAI API
- `text-embedding-3-small` for embeddings
- `gpt-4o` for instruction generation and LLM judging

Offline fallback stack:

- deterministic hashed-token embeddings
- template-based instruction generator

## 4.5 Analysis and Evaluation

- pandas
- numpy
- matplotlib
- seaborn
- Jupyter

## 4.6 Testing

- pytest

## 5. Dataset Design

The dataset is small, curated, and schema-driven rather than scraped or weakly labeled. It is designed to support interpretable retrieval and explainable instruction generation.

### 5.1 Node Counts

- `Skill`: 8
- `Technique`: 6
- `Concept`: 8
- `Analogy`: 8
- `BodyPart`: 14

### 5.2 Relationship Counts

- `REQUIRES_TECHNIQUE`: 7
- `BUILDS_ON`: 6
- `GROUNDED_IN`: 7
- `HAS_ANALOGY`: 9
- `INVOLVES_BODY_PART`: 42 body-part edges
- `RELATED_TO`: 6

### 5.3 Knowledge Design Intent

The dataset aims to cover:

- movement execution
- biomechanical control
- learning theory grounding
- embodied/body-part references
- analogy-driven teaching material

This design lets the same skill be expressed procedurally, spatially, or analogically while still sharing a common retrieval base.

## 6. Experiment Design

## 6.1 Objective

The experiment design tests whether the system can produce distinct, grounded, and relevant instructional outputs for the same query when the representational mode changes.

## 6.2 Query Set

The default experiment runner uses 10 fixed queries:

- rhythm-focused queries
- creativity-focused queries
- foundational movement queries
- mixed skill/technique queries

Examples include:

- `How do I perform a Dimestop?`
- `Explain Body Isolation for beginners`
- `What techniques help with waving in robotic dance?`
- `How do I synchronize my movements to the beat?`

## 6.3 Experimental Conditions

Each query is run under 3 output modes:

- `images`
- `rules`
- `analogies`

This produces 30 outputs in the default full-batch setting.

## 6.4 Controlled Variables

Held roughly constant across modes:

- the same underlying query
- the same retrieval pipeline
- the same knowledge base
- the same result packaging format

Varied intentionally:

- system prompt
- mode-aware context formatting
- output structure and rhetorical style

## 6.5 Output Artifact Design

Each experimental record contains:

- query
- mode
- learner level
- retrieved chunks
- generated instruction
- cognitive markers
- complexity estimates
- model name
- timestamp

## 7. Evaluation Design

CRUM-RAG uses multiple evaluation lenses rather than a single score.

## 7.1 Cross-Mode Statistics

Implemented in `cross_mode_statistics(...)`.

Measures include:

- word count
- rule count
- step count
- spatial term count
- visualization cue count
- analogy count
- mapping count
- average retrieval overlap between modes

Purpose:

- verify the system produces meaningfully different formats
- quantify whether retrieval is shared or diverges across modes

## 7.2 Structural Distinctiveness

Implemented in `structural_distinctiveness(...)`.

Uses regex-based pattern detection for:

- `IF ... THEN ...`
- numbered procedural steps
- spatial and visualization vocabulary
- analogy vocabulary

Purpose:

- check whether each mode actually exhibits the structure it is supposed to express

## 7.3 Retrieval Behavior

Implemented in `semantic_relevance_score(...)`.

Current implementation summarizes:

- average retrieval score
- max retrieval score
- min retrieval score
- number of retrieved chunks

Purpose:

- observe whether retrieved evidence remains relevant and stable across query/mode conditions

## 7.4 LLM-as-Judge Evaluation

Implemented in `llm_judge.py`.

The judge rates each instruction from 1 to 5 on:

- representational fidelity
- instructional clarity
- embodied grounding
- completeness

The file now also handles API failures gracefully, recording a rationale per item rather than aborting the full batch.

## 8. Current Operational Modes

## 8.1 Local Fallback Mode

Use case:

- no OpenAI key
- offline demos
- low-cost local validation

Characteristics:

- hashed embeddings
- template generation
- deterministic and robust
- lower semantic quality than the hosted path

## 8.2 OpenAI-Backed Mode

Use case:

- final experiments
- higher-quality retrieval
- realistic instruction generation
- LLM-as-judge scoring

Characteristics:

- stronger semantic retrieval quality
- more fluent, natural outputs
- dependent on API quota and network availability

## 9. Known Constraints and Practical Notes

### 9.1 Notebook Execution

The analysis notebook may require a compatible local scientific stack and a Jupyter runtime configuration that works in the local Windows environment.

### 9.2 LLM Judge Availability

The judge depends on OpenAI quota. If quota is exhausted, judged outputs will record request failure rationales instead of real scores.

### 9.3 Legacy Neo4j Components

The repository still contains legacy Neo4j-oriented files, but the default supported path is the local graph store. This keeps the project runnable on machines where Docker is unavailable.

## 10. Recommended Repository Narrative

For external readers, the project is best framed as:

- a cognitive-representation-aware RAG system
- a graph-grounded educational AI prototype
- a small but interpretable domain-specific GenAI system
- an experiment platform for comparing instructional formats on the same task

## 11. Recommended Next Improvements

- add a fully scripted notebook-to-report export path
- add automatic experiment summary reports by mode
- add judge retry/backoff and cached scoring
- add more robotic dance skills and richer prerequisite chains
- add explicit train/validation benchmark prompts for reproducible comparisons
