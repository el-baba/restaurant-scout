"""
tools/web_search.py — Tavily web search tool.

LEARNING NOTE:
  Tavily is LangChain-native — it returns clean, pre-parsed snippets instead
  of raw HTML. Perfect for finding food blog posts, "best of 2025" lists, and
  new-opening announcements that APIs don't surface.

Sign up at: https://tavily.com — free tier: 1,000 searches/month.
"""

import os
from langchain_core.tools import tool
from tavily import TavilyClient
from dotenv import load_dotenv

load_dotenv()


@tool
def web_search(query: str, max_results: int = 5) -> list[dict]:
    """
    Search the web for restaurant recommendations, new openings, and food blog reviews.

    Args:
        query: Search query, e.g. "best new ramen London Shoreditch 2025"
        max_results: Number of results to return (default 5)

    Returns:
        List of dicts with keys: title, url, content (snippet text)
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return [{"error": "TAVILY_API_KEY not set in .env"}]

    client = TavilyClient(api_key=api_key)
    response = client.search(
        query=query,
        search_depth="basic",
        max_results=max_results,
        include_answer=False,
    )

    results = []
    for r in response.get("results", []):
        results.append({
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "content": r.get("content", ""),
        })

    return results


# ── Quick standalone test ─────────────────────────────────────────────────────
if __name__ == "__main__":
    import json
    print("Testing Tavily search...\n")
    results = web_search.invoke({
        "query": "best new ramen London Shoreditch opening 2025",
        "max_results": 3,
    })
    for r in results:
        print(f"• {r['title']}")
        print(f"  {r['url']}")
        print(f"  {r['content'][:120]}...\n")
