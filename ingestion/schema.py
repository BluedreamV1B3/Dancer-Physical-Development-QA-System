"""
Neo4j graph schema setup for CRUM-RAG.

Defines 5 node types (Skill, Technique, Concept, Analogy, BodyPart)
and 6 relationship types. Creates uniqueness constraints and vector indexes.
"""

import time
from neo4j import GraphDatabase

import sys
sys.path.insert(0, ".")
from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, EMBEDDING_DIMENSIONS


CONSTRAINTS = [
    "CREATE CONSTRAINT skill_name IF NOT EXISTS FOR (s:Skill) REQUIRE s.name IS UNIQUE",
    "CREATE CONSTRAINT technique_name IF NOT EXISTS FOR (t:Technique) REQUIRE t.name IS UNIQUE",
    "CREATE CONSTRAINT concept_name IF NOT EXISTS FOR (c:Concept) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT bodypart_name IF NOT EXISTS FOR (b:BodyPart) REQUIRE b.name IS UNIQUE",
]

VECTOR_INDEXES = [
    f"""CREATE VECTOR INDEX skill_embedding IF NOT EXISTS
FOR (s:Skill) ON (s.embedding)
OPTIONS {{indexConfig: {{`vector.dimensions`: {EMBEDDING_DIMENSIONS}, `vector.similarity_function`: 'cosine'}}}}""",

    f"""CREATE VECTOR INDEX technique_embedding IF NOT EXISTS
FOR (t:Technique) ON (t.embedding)
OPTIONS {{indexConfig: {{`vector.dimensions`: {EMBEDDING_DIMENSIONS}, `vector.similarity_function`: 'cosine'}}}}""",

    f"""CREATE VECTOR INDEX concept_embedding IF NOT EXISTS
FOR (c:Concept) ON (c.embedding)
OPTIONS {{indexConfig: {{`vector.dimensions`: {EMBEDDING_DIMENSIONS}, `vector.similarity_function`: 'cosine'}}}}""",

    f"""CREATE VECTOR INDEX analogy_embedding IF NOT EXISTS
FOR (a:Analogy) ON (a.embedding)
OPTIONS {{indexConfig: {{`vector.dimensions`: {EMBEDDING_DIMENSIONS}, `vector.similarity_function`: 'cosine'}}}}""",
]

EXPECTED_VECTOR_INDEXES = {
    "skill_embedding",
    "technique_embedding",
    "concept_embedding",
    "analogy_embedding",
}


def setup_schema(driver: GraphDatabase.driver = None) -> None:
    """Create constraints and vector indexes, then wait for indexes to come online."""
    close_driver = False
    if driver is None:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        close_driver = True

    try:
        with driver.session() as session:
            # Create uniqueness constraints
            for cypher in CONSTRAINTS:
                session.run(cypher)
                print(f"  [OK] Constraint: {cypher.split('FOR')[0].strip()}")

            # Create vector indexes
            for cypher in VECTOR_INDEXES:
                session.run(cypher)
                index_name = cypher.split("INDEX")[1].split("IF")[0].strip()
                print(f"  [OK] Vector index: {index_name}")

        # Poll until all vector indexes are ONLINE
        print("\nWaiting for vector indexes to come online...")
        _wait_for_indexes(driver)
        print("All vector indexes are ONLINE.\n")

    finally:
        if close_driver:
            driver.close()


def _wait_for_indexes(driver, timeout_seconds: int = 120) -> None:
    """Poll SHOW INDEXES until all four vector indexes report ONLINE status."""
    start = time.time()
    while time.time() - start < timeout_seconds:
        with driver.session() as session:
            result = session.run("SHOW INDEXES YIELD name, state, type")
            index_states = {}
            for record in result:
                if record["name"] in EXPECTED_VECTOR_INDEXES:
                    index_states[record["name"]] = record["state"]

            if len(index_states) == len(EXPECTED_VECTOR_INDEXES):
                all_online = all(s == "ONLINE" for s in index_states.values())
                if all_online:
                    return

            not_ready = {k: v for k, v in index_states.items() if v != "ONLINE"}
            if not_ready:
                print(f"  Waiting... {not_ready}")

        time.sleep(2)

    raise TimeoutError(
        f"Vector indexes did not come online within {timeout_seconds}s. "
        f"Last states: {index_states}"
    )


if __name__ == "__main__":
    print("Setting up Neo4j schema...")
    setup_schema()
    print("Schema setup complete.")
