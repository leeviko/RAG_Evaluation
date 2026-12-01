import asyncio
import hashlib
import os

import httpx
from diskcache import Cache
from dotenv import load_dotenv

load_dotenv()

class RAGClient:
  def __init__(self, cache_dir: str | None = ".cache/rag-api"):
    self.base_url = os.environ["RAG_API_URL"].rstrip("/")
    api_key = os.environ["RAG_API_KEY"]
    self.headers = {
      "Authorization": f"Bearer {api_key}",
      "Content-Type": "application/json",
    }
    self.cache_namespace = hashlib.sha256(api_key.encode()).hexdigest()
    self.cache = Cache(cache_dir) if cache_dir else None

    self.client = httpx.AsyncClient(
      base_url=self.base_url,
      headers=self.headers,
      timeout=120,
    )

  async def __aenter__(self):
    return self

  async def __aexit__(self, exc_type, exc_value, traceback):
    await self.aclose()

  async def aclose(self):
    try:
      await self.client.aclose()
    finally:
      if self.cache is not None:
        self.cache.close()

  async def _request(self, route: str, payload: dict) -> dict:
    for attempt in range(3):
      response = await self.client.post(
        route,
        json=payload,
      )

      if response.status_code in (429, 502) and attempt < 2:
        await asyncio.sleep(5 * (2 ** attempt))
        continue

      response.raise_for_status()
      return response.json()

  async def retrieve(self, question: str) -> dict:
    return await self._request(
      "/v1/context",
      {"query": question},
    )

  async def generate(self, question: str) -> dict:
    return await self._request(
      "/v1/chat/completions",
      {
        "messages": [
          {"role": "user", "content": question}
        ]
      },
    )

  async def query(self, question: str) -> dict:
    cache_key = (
      "query-v1",
      self.base_url,
      self.cache_namespace,
      question,
    )

    if self.cache is not None:
      cached_response = self.cache.get(cache_key)
      if cached_response is not None:
        return cached_response

    response = {
      "user_input": question,
      "retrieval": await self.retrieve(question),
      "generation": await self.generate(question),
    }

    if self.cache is not None:
      self.cache.set(cache_key, response)

    return response
