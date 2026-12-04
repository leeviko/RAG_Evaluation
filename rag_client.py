import json
import os
import time

import httpx
from diskcache import Cache
from dotenv import load_dotenv

load_dotenv()

RETRIEVAL_ROUTE = "/v1/context"
GENERATION_ROUTE = "/v1/chat/completions"

class RAGClient:
    def __init__(self, cache_dir=".cache/rag-api-v2"):
        self.client = httpx.Client(
            base_url=os.environ["RAG_API_URL"],
            headers={
                "Authorization": f"Bearer {os.environ['RAG_API_KEY']}"
            },
            timeout=120,
        )
        self.cache = Cache(cache_dir)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.client.close()
        finally:
            self.cache.close()

    def request(self, route: str, payload: dict, *, refresh=False) -> dict:
        if route not in (RETRIEVAL_ROUTE, GENERATION_ROUTE):
            raise ValueError(f"Unknown route: {route}")

        cache_key = (route, json.dumps(payload, sort_keys=True))
        if not refresh:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return {**cached, "cached": True}

        started = time.perf_counter()
        body = status = error = None
        retry_statuses = []

        try:
            for attempt in range(1, 4):
                self.cache.incr("request_count", default=0)
                print(f"Request {self.cache.get("request_count")}")
                response = self.client.post(route, json=payload)

                if response.status_code not in (429, 502) or attempt == 3:
                    break

                retry_statuses.append(response.status_code)
                time.sleep(5 * attempt)
        except httpx.RequestError as exc:
            error = type(exc).__name__
        else:
            status = response.status_code
            try:
                body = response.json()
            except ValueError:
                body = response.text

            if not response.is_success:
                error = f"HTTP {status}"
            elif not isinstance(body, dict):
                error = "Expected a JSON object"

        result = {
            "body": body,
            "status_code": status,
            "elapsed_ms": (time.perf_counter() - started) * 1000,
            "attempts": attempt,
            "retry_statuses": retry_statuses,
            "cached": False,
            "error": error,
        }

        if error is None or status in (400, 404, 405, 422):
            self.cache.set(cache_key, result)

        return result

    def query(self, question: str, *, include_retrieval=False) -> dict:
        result = {
            "user_input": question,
            "generation": self.request(
                GENERATION_ROUTE,
                {"messages": [{"role": "user", "content": question}]},
            ),
        }

        if include_retrieval:
            result["retrieval"] = self.request(
                RETRIEVAL_ROUTE, {"query": question}
            )

        return result