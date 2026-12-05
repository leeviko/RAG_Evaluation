import argparse
import json
import math
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from ragas.cache import DiskCacheBackend
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    Faithfulness,
    ContextPrecision,
    ContextRecall,
    FactualCorrectness,
)

load_dotenv()

INPUT = Path("evals/experiments/raw_responses.jsonl")
OUTPUT = Path("evals/experiments/scores.jsonl")
MODEL = "gpt-6-luna" 

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    timeout=120,
)

llm = llm_factory(
    MODEL,
    client=client,
    max_tokens=8192,
    reasoning_effort="none",
    cache=DiskCacheBackend(f".cache/ragas/{MODEL}"),
)

faithfulness = Faithfulness(llm=llm)
precision = ContextPrecision(llm=llm)
recall = ContextRecall(llm=llm)
correctness = FactualCorrectness(llm=llm, mode="recall")

def evaluate(sample):
    body = sample["generation"]["body"]

    question = sample["question"]
    reference = sample["reference_answer"]
    answer = body["choices"][0]["message"]["content"]
    contexts = [
        chunk["text"] for chunk in body["contexts"]
    ]

    scores = {
        "faithfulness": faithfulness.score(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
        ).value,

        "context_precision": precision.score(
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts,
        ).value,

        "context_recall": recall.score(
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts,
        ).value,

        "factual_correctness": correctness.score(
            response=answer,
            reference=reference,
        ).value,
    }

    return {
        "question": question,
        "reference_answer": reference,
        "response": answer,
        "source_document": sample["source_document"],
        "category": sample["category"],
        "question_type": sample["question_type"],
        "judge_model": MODEL,
        **{
            name: float(value) if math.isfinite(value) else None
            for name, value in scores.items()
        },
    }


def main(limit=None, *, input_path=INPUT, output_path=OUTPUT):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open(encoding="utf-8") as f:
        samples = [
            json.loads(line) for line in f if line.strip()
        ]

    samples = samples[:limit]
    completed = set()

    if output_path.exists():
        with output_path.open(encoding="utf-8") as f:
            completed = {
                json.loads(line)["question"]
                for line in f if line.strip()
            }

    with output_path.open("a", encoding="utf-8") as f:
        for i, sample in enumerate(samples, start=1):
            question = sample["question"]

            if question in completed:
                continue

            if sample["generation"]["error"] is not None:
                print(f"Skipping failed API response: {question}")
                continue

            print(f"[{i}/{len(samples)}] EVALUATING: {question}")

            result = evaluate(sample)

            f.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    allow_nan=False,
                ) + "\n"
            )
            f.flush()
            completed.add(question)

            print("->", {
                key: round(result[key], 2) if result[key] is not None else None
                for key in (
                    "faithfulness",
                    "context_precision",
                    "context_recall",
                    "factual_correctness",
                )
            }, "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=INPUT, help="Input JSONL path (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Output JSONL path (default: %(default)s)")
    parser.add_argument(
        "--limit", type=int, default=None, metavar="N",
        help="Limit collection to the first N questions (default: all)",
    )
    args = parser.parse_args()

    main(args.limit, input_path=args.input, output_path=args.output)
