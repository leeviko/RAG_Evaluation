import csv
from math import floor

# Generate questions from the pdfs.
# - Need to calculate how many docs per category
# - Need to then put a quota of how many questions to generate per category
# - Need to parse pdfs.
# - LLM generates questions.
#   - "question", ""


def load_documents_by_category() -> tuple[dict[str, list[str]], int]:
  docs: dict[str, list[str]] = {}
  total = 0
  with open("docs.csv", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
      total += 1
      docs.setdefault(row["Category"], []).append(row["Num"])

  return docs, total

def questions_per_category(
  docs: dict[str, list[str]], total_docs: int, total_questions: int
) -> dict[str, int]:
  category_count = len(docs)

  if total_questions < category_count:
    raise ValueError(
      f"Need at least {category_count} questions to cover every category"
    )
  if total_docs <= 0:
    raise ValueError("Cannot allocate questions without documents")

  quotas = {category: 1 for category in docs}

  remaining_questions = total_questions - category_count

  exact = {
    category: len(items) / total_docs * remaining_questions
    for category, items in docs.items()
  }

  for category, value in exact.items():
    quotas[category] += floor(value)

  unallocated = total_questions - sum(quotas.values())

  by_largest_remainder = sorted(
    docs,
    key=lambda category: exact[category] - floor(exact[category]),
    reverse=True,
  )

  for category in by_largest_remainder[:unallocated]:
    quotas[category] += 1

  return quotas


def main():
  docs, total = load_documents_by_category()
  quotas = questions_per_category(docs, total_docs=total, total_questions=80)

  for category, count in quotas.items():
    print(f"{category}: {count}")

if __name__ == "__main__":
  main()
