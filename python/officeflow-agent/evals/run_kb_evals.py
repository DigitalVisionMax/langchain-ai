"""Knowledge-base regression evals for agent_v1.py.

Syncs evals/kb_examples.json to a LangSmith dataset (created if missing, replaced if the
local file changed) and runs the agent against it with deterministic evaluators.

Run from anywhere:  python officeflow-agent/evals/run_kb_evals.py
"""
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from langsmith import Client, aevaluate

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR))
sys.path.insert(0, str(AGENT_DIR.parent))

load_dotenv()

import agent_v1 as agent  # noqa: E402

DATASET_NAME = "officeflow-kb-qa"
EXAMPLES_PATH = Path(__file__).parent / "kb_examples.json"


def sync_dataset(client: Client) -> None:
    examples = json.loads(EXAMPLES_PATH.read_text())
    if client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.read_dataset(dataset_name=DATASET_NAME)
        existing = list(client.list_examples(dataset_id=dataset.id))
        remote = sorted(json.dumps([e.inputs, e.outputs], sort_keys=True) for e in existing)
        local = sorted(json.dumps([e["inputs"], e["outputs"]], sort_keys=True) for e in examples)
        if remote == local:
            return
        client.delete_examples(example_ids=[e.id for e in existing])
    else:
        dataset = client.create_dataset(
            DATASET_NAME,
            description="Questions answerable from the OfficeFlow knowledge base, with facts the answer must contain.",
        )
    client.create_examples(
        dataset_id=dataset.id,
        inputs=[e["inputs"] for e in examples],
        outputs=[e["outputs"] for e in examples],
    )


def _norm(text: str) -> str:
    return (text or "").replace("’", "'").lower()


async def target(inputs: dict) -> dict:
    agent.thread_store.clear()  # no conversation history leaking between examples
    result = await agent.chat(inputs["question"])
    tool_context = "\n".join(
        m["content"] for m in result["messages"] if m.get("role") == "tool"
    )
    return {"output": result["output"], "retrieved_context": tool_context}


def retrieval_has_facts(outputs: dict, reference_outputs: dict) -> dict:
    """Did the tool results the model saw contain the expected facts?"""
    context = _norm(outputs["retrieved_context"])
    missing = [f for f in reference_outputs["facts"] if _norm(f) not in context]
    return {"key": "retrieval_has_facts", "score": int(not missing), "comment": f"missing: {missing}"}


def answer_has_facts(outputs: dict, reference_outputs: dict) -> dict:
    """Does the final answer state the expected facts?"""
    answer = _norm(outputs["output"])
    missing = [f for f in reference_outputs["facts"] if _norm(f) not in answer]
    return {"key": "answer_has_facts", "score": int(not missing), "comment": f"missing: {missing}"}


def no_false_denial(outputs: dict, reference_outputs: dict) -> dict:
    """The answer must not contain phrases that wrongly deny something that exists."""
    answer = _norm(outputs["output"])
    hits = [p for p in reference_outputs["forbidden"] if _norm(p) in answer]
    return {"key": "no_false_denial", "score": int(not hits), "comment": f"found: {hits}"}


async def main() -> None:
    client = Client()
    sync_dataset(client)
    await agent.load_knowledge_base(str(AGENT_DIR / "knowledge_base"))
    results = await aevaluate(
        target,
        data=DATASET_NAME,
        evaluators=[retrieval_has_facts, answer_has_facts, no_false_denial],
        experiment_prefix="kb-qa",
        max_concurrency=1,  # agent_v1 keeps conversation state in a module-level store
        client=client,
    )
    scores: dict[str, list[int]] = {}
    async for row in results:
        for r in row["evaluation_results"]["results"]:
            scores.setdefault(r.key, []).append(r.score)
            if not r.score:
                print(f"FAIL {r.key}: {row['example'].inputs['question']!r} -> {r.comment}")
    print()
    for key, vals in scores.items():
        print(f"{key}: {sum(vals)}/{len(vals)}")
    if any(not v for vals in scores.values() for v in vals):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
