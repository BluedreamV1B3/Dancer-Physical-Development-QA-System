"""
LLM-as-Judge: OpenAI scoring when available, with an offline-safe fallback.
"""

from __future__ import annotations

import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import LLM_MODEL, OPENAI_API_KEY

try:  # pragma: no cover - exercised only when optional dependency is installed
    from openai import OpenAI
except ImportError:  # pragma: no cover - offline mode does not require the package
    OpenAI = None


_openai_client = OpenAI(api_key=OPENAI_API_KEY) if OpenAI and OPENAI_API_KEY else None

JUDGE_PROMPT = """Rate this motor skill instruction on a 1-5 scale for each criterion:
1. Representational Fidelity: Does it consistently use the {mode} format?
   (Images=visualization/spatial, Rules=IF-THEN/steps, Analogies=metaphor/mapping)
2. Instructional Clarity: Could a novice follow this to learn the movement?
3. Embodied Grounding: Does it reference specific body parts, joints, physical sensations?
4. Completeness: Does it cover the movement adequately?

Respond as JSON: {{"fidelity": int, "clarity": int, "grounding": int, "completeness": int, "rationale": str}}"""


def judge_instruction(instruction: str, mode: str, query: str) -> dict:
    if _openai_client is None:
        return {
            "fidelity": 0,
            "clarity": 0,
            "grounding": 0,
            "completeness": 0,
            "rationale": "OpenAI judge unavailable in offline mode.",
        }

    system = JUDGE_PROMPT.format(mode=mode)
    user_message = (
        f"Mode: {mode}\n"
        f"Original query: {query}\n\n"
        f"Instruction to evaluate:\n{instruction}"
    )

    try:
        response = _openai_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
        )
    except Exception as error:
        return {
            "fidelity": 0,
            "clarity": 0,
            "grounding": 0,
            "completeness": 0,
            "rationale": f"Judge request failed: {error.__class__.__name__}: {error}",
        }

    raw = response.choices[0].message.content or ""
    raw = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    raw = re.sub(r"\s*```$", "", raw.strip())

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {
            "fidelity": 0,
            "clarity": 0,
            "grounding": 0,
            "completeness": 0,
            "rationale": f"Parse error: {raw[:200]}",
        }


def judge_all(results: list[dict]) -> list[dict]:
    judged = []
    total = len([result for result in results if "error" not in result])
    count = 0

    for result in results:
        if "error" in result:
            judged.append({**result, "judge_scores": None})
            continue

        count += 1
        print(f"  Judging [{count}/{total}] {result['mode']}: {result['query'][:50]}...")

        scores = judge_instruction(
            instruction=result.get("instruction", ""),
            mode=result["mode"],
            query=result["query"],
        )
        judged.append({**result, "judge_scores": scores})

    return judged


if __name__ == "__main__":
    test_instruction = (
        "Picture your entire body as a statue, frozen mid-motion. "
        "Visualize each joint locking into place simultaneously."
    )
    result = judge_instruction(test_instruction, "images", "How do I perform a Dimestop?")
    print(json.dumps(result, indent=2))
