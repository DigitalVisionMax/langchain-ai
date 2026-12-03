"""
Run the schema-before-query evaluator against the officeflow-dataset.

Usage:
    uv run --env-file ../../.env python run_eval.py

    # OpenAICostReduction: run only the first N examples while iterating
    EVAL_LIMIT=5 uv run --env-file ../../.env python run_eval.py
"""
import asyncio
import os
import sys
from pathlib import Path

from langsmith import Client, evaluate
from langsmith import uuid7

DATASET_NAME = "officeflow-dataset"
# OpenAICostReduction: EVAL_LIMIT unset/empty = full dataset
EVAL_LIMIT = int(os.getenv("EVAL_LIMIT") or 0) or None

# Add the agent directory to path
agent_dir = str(Path(__file__).resolve().parent.parent.parent / "officeflow-agent")
sys.path.insert(0, agent_dir)

import agent_v5
from agent_v5 import chat, load_knowledge_base
from eval_schema_check import schema_before_query


async def setup():
    """Load knowledge base before running evals."""
    kb_dir = str(Path(agent_dir) / "knowledge_base")
    await load_knowledge_base(kb_dir)


def run_agent(inputs: dict) -> dict:
    """Invoke the agent with a fresh thread_id each time."""
    agent_v5.thread_id = str(uuid7())
    return asyncio.run(chat(inputs["question"]))


if __name__ == "__main__":
    asyncio.run(setup())

    # OpenAICostReduction: subset of examples when EVAL_LIMIT is set
    data = (
        list(Client().list_examples(dataset_name=DATASET_NAME, limit=EVAL_LIMIT))
        if EVAL_LIMIT
        else DATASET_NAME
    )

    results = evaluate(
        run_agent,
        data=data,
        evaluators=[schema_before_query],
        experiment_prefix="schema-check-v5",
    )
