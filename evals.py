import asyncio
from datetime import datetime
from typing import Any, Dict, Optional

from ragas import experiment, Dataset
from ragas.cache import DiskCacheBackend
from ragas.llms import llm_factory
from ragas.metrics import DiscreteMetric

import logging
import os
from openai import AsyncOpenAI

from dotenv import load_dotenv

from api_client import RAGClient

load_dotenv()

logging.basicConfig(
  level=logging.INFO,
  format='%(asctime)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_dataset():
  dataset = Dataset.load(name="generated", backend="local/jsonl", root_dir="./evals")

  return dataset

# Define correctness metric
correctness_metric = DiscreteMetric(
  name="correctness",
  prompt="""Compare the model response to the expected answer and determine if it's correct.

  Consider the response correct if it:
  1. Contains the key information from the expected answer
  2. Is factually accurate based on the provided context
  3. Adequately addresses the question asked

  Return 'pass' if the response is correct, 'fail' if it's incorrect.

  Question: {question}
  Expected Answer: {reference_answer}
  Model Response: {response}

  Evaluation:""",
    
  allowed_values=["pass", "fail"],
)

@experiment()
async def evaluate_rag(row: Dict[str, Any], rag: RAGClient, llm) -> Dict[str, Any]:
  question = row["question"]

  rag_response = await rag.query(question)
      
  model_response = rag_response["generation"]["choices"][0]["message"]["content"]

  score = await correctness_metric.ascore(
    question=question,
    reference_answer=row["reference_answer"],
    response=model_response,
    llm=llm
  )

  result = {
          
    **row,
            
    "model_response": model_response,
            
    "correctness_score": score.value,
            
    "correctness_reason": score.reason,
            
    # "retrieved_documents": [
                  
    #   doc.get("content", "")[:200] + "..."
                  
    #   if len(doc.get("content", "")) > 200
                  
    #   else doc.get("content", "")
                  
    #   for doc in rag_response.get("retrieved_documents", [])
            
    # ],
      
  }

      
  return result

async def run_experiment(model: str = "gpt-6-luna", name: Optional[str] = None):
  api_key = os.environ.get("OPENAI_API_KEY")
  if not api_key:
    raise ValueError(
      "OPENAI_API_KEY environment variable is not set. "
      "Please set your OpenAI API key: export OPENAI_API_KEY='your_key'"
    )
  
  dataset = load_dataset()
  
  openai_client = AsyncOpenAI(api_key=api_key)
  async with RAGClient() as rag:
    # Run evaluation experiment
    experiment_results = await evaluate_rag.arun(
      dataset,
      name=name or f"{datetime.now().strftime('%Y%m%d-%H%M%S')}",
      rag=rag,
      llm=llm_factory(model, client=openai_client)
    )
  
  if experiment_results:
    pass_count = sum(1 for result in experiment_results if result.get("correctness_score") == "pass")
    total_count = len(experiment_results)
    pass_rate = (pass_count / total_count) * 100 if total_count > 0 else 0
    
    logger.info(f"Results: {pass_count}/{total_count} passed ({pass_rate:.1f}%)")
  
  return experiment_results




if __name__ == "__main__":
  asyncio.run(run_experiment())

# from openai import OpenAI1

# client = OpenAI(
#   api_key=openai_api_key
# )

# response = client.responses.create(
#   model="gpt-6-luna",
#   input="write a haiku about ai",
#   store=True,
# )
