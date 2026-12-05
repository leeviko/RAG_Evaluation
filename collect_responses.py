import argparse
import json
from pathlib import Path

from rag_client import RAGClient

DATASET = Path("evals/datasets/generated_v2.jsonl")
OUTPUT = Path("evals/experiments/raw_responses_v2.jsonl")

def main(limit=None):
    with DATASET.open(encoding="utf-8") as f:
        dataset = [
            json.loads(line) for line in f if line.strip()
        ]

    dataset = dataset[:limit]

    completed = set()

    if OUTPUT.exists():
        with OUTPUT.open(encoding="utf-8") as f:
            completed = {
                json.loads(line)["question"]
                for line in f if line.strip()
            }

    with RAGClient() as client:
        with OUTPUT.open("a", encoding="utf-8") as f:
            for i, sample in enumerate(dataset, start=1):
                question = sample["question"]

                if question in completed:
                    continue

                result = client.query(question)

                record = {
                    **sample,
                    "generation": result["generation"],
                }

                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                completed.add(question)

                cut_question = question[:100] + "..." if len(question) > 100 else question

                print(
                    f"[{i}/{len(dataset)}] "
                    f"{cut_question} "
                    f"({result['generation']['status_code']})"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    main(args.limit)