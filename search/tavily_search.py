from __future__ import annotations

from typing import Any

from tavily import TavilyClient


class TavilyWebSearch:
    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("TAVILY_API_KEY is not configured.")
        self.client = TavilyClient(api_key=api_key)

    def search(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        response = self.client.search(
            query=query,
            search_depth="basic",
            max_results=max(1, min(max_results, 5)),
            include_raw_content=False,
            include_answer=False,
        )
        results: list[dict[str, Any]] = []
        for item in response.get("results", []):
            url = str(item.get("url", "")).strip()
            content = str(item.get("content", "")).strip()
            if not url or not content:
                continue
            results.append(
                {
                    "title": str(item.get("title", url))[:300],
                    "url": url,
                    "content": content[:2500],
                    "score": item.get("score"),
                    "published_date": item.get("published_date"),
                }
            )
        return results
