import argparse
import json
from pathlib import Path

from rag_client import RAGClient

DATASET = Path("evals/datasets/generated.jsonl")
OUTPUT = Path("evals/experiments/raw_responses.jsonl")

def main(limit=None, *, input_path=DATASET, output_path=OUTPUT):
    with input_path.open(encoding="utf-8") as f:
        dataset = [
            json.loads(line) for line in f if line.strip()
        ]

    dataset = dataset[:limit]

    completed = set()

    if output_path.exists():
        with output_path.open(encoding="utf-8") as f:
            completed = {
                json.loads(line)["question"]
                for line in f if line.strip()
            }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with RAGClient() as client:
        with output_path.open("a", encoding="utf-8") as f:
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
    parser.add_argument("--input", type=Path, default=DATASET, help="Input JSONL path (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Output JSONL path (default: %(default)s)")
    parser.add_argument(
        "--limit", type=int, default=None, metavar="N",
        help="Limit collection to the first N questions (default: all)",
    )
    args = parser.parse_args()

    main(args.limit, input_path=args.input, output_path=args.output)
