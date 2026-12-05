import pandas as pd

df = pd.read_json("evals/experiments/scores.jsonl", lines=True)

metrics = [
    "faithfulness",
    "context_precision",
    "context_recall",
    "factual_correctness"
]

summary = df.groupby("question_type")[metrics].mean()
summary.insert(0, "N", df.groupby("question_type").size())

summary = summary.reindex(["direct", "applied", "multi_passage"])

summary.loc["overall"] = [len(df), *df[metrics].mean()]

summary.index = summary.index.str.replace("_", "-").str.capitalize()
summary.index.name = "Question type"

summary.columns = summary.columns.str.replace("_", " ").str.capitalize()
summary = summary.rename(columns={"N": "N"})

summary["N"] = summary["N"].astype(int)
summary = summary.round(3)

print(summary)
