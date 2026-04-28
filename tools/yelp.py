"""
tools/yelp.py — Yelp Fusion API tool.

LEARNING NOTE:
  A LangChain @tool is just a Python function with a docstring.
  The docstring IS the description the LLM reads to decide when to use it.
  Keep it short and clear — it directly affects agent behaviour.

Sign up for a free key at: https://fusion.yelp.com
Free tier: 500 calls/day, no credit card needed.
"""

import os
import httpx
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()

YELP_BASE_URL = "https://api.yelp.com/v3/businesses/search"


@tool
def search_yelp(location: str, term: str, price: str = "1,2,3", open_now: bool = False, radius: int = 1000) -> list[dict]:
    """
    Search Yelp for restaurants matching a term near a location.

    Args:
        location: City or address, e.g. "Shoreditch, London"
        term: What to search for, e.g. "ramen" or "trendy brunch"
        price: Comma-separated price tiers 1–4 (1=cheap, 4=expensive). Default "1,2,3"
        open_now: If True, only return places currently open
        radius: Search radius in metres (max 40000). Default 1000m

    Returns:
        List of restaurant dicts with name, address, rating, etc.
    """
    api_key = os.getenv("YELP_API_KEY")
    if not api_key:
        return [{"error": "YELP_API_KEY not set in .env"}]

    headers = {"Authorization": f"Bearer {api_key}"}
    params = {
        "location": location,
        "term": term,
        "price": price,
        "radius": min(radius, 40000),
        "limit": 10,
        "sort_by": "rating",
        "categories": "restaurants",
    }
    if open_now:
        params["open_now"] = "true"

    response = httpx.get(YELP_BASE_URL, headers=headers, params=params, timeout=10)
    response.raise_for_status()
    businesses = response.json().get("businesses", [])

    results = []
    for b in businesses:
        location_data = b.get("location", {})
        results.append({
            "name": b.get("name", ""),
            "address": ", ".join(filter(None, [
                location_data.get("address1", ""),
                location_data.get("city", ""),
                location_data.get("zip_code", ""),
            ])),
            "rating": b.get("rating", 0.0),
            "review_count": b.get("review_count", 0),
            "price_tier": b.get("price", "N/A"),
            "is_open_now": not b.get("is_closed", True),
            "phone": b.get("display_phone", ""),
            "url": b.get("url", ""),
            "description": ", ".join(
                cat.get("title", "") for cat in b.get("categories", [])
            ),
            "source": "yelp",
            "score": 0.0,
        })

    return results


# ── Quick standalone test ─────────────────────────────────────────────────────
# Run:  python tools/yelp.py
# This lets you verify your API key works before touching any LangGraph code.
if __name__ == "__main__":
    import json
    print("Testing Yelp API...\n")
    results = search_yelp.invoke({
        "location": "Shoreditch, London",
        "term": "ramen",
        "open_now": False,
    })
    print(json.dumps(results[:2], indent=2))
