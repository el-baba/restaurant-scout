"""
tools/maps.py — Google Places API (New) tool.

LEARNING NOTE:
  A tool can make multiple HTTP calls internally — the agent only sees the
  clean output dict. Here we call the Text Search endpoint to get place IDs,
  then optionally call Place Details for richer info (editorial summary, hours).

Sign up at: https://console.cloud.google.com
Enable "Places API (New)". Free tier: 5,000 requests/month.
"""

import os
import httpx
from langchain_core.tools import tool
from dotenv import load_dotenv

load_dotenv()

PLACES_SEARCH_URL = "https://places.googleapis.com/v1/places:searchText"
PLACES_DETAIL_URL = "https://places.googleapis.com/v1/places/{place_id}"


def _get_place_details(place_id: str, api_key: str) -> dict:
    """Fetch rich details for a single place by its place_id."""
    url = PLACES_DETAIL_URL.format(place_id=place_id)
    headers = {
        "X-Goog-Api-Key": api_key,
        "X-Goog-FieldMask": "displayName,formattedAddress,rating,userRatingCount,priceLevel,currentOpeningHours,internationalPhoneNumber,websiteUri,editorialSummary,googleMapsUri",
    }
    response = httpx.get(url, headers=headers, timeout=10)
    if response.status_code != 200:
        return {}
    return response.json()


@tool
def search_places(query: str, location: str, radius_meters: int = 1000) -> list[dict]:
    """
    Search Google Maps for restaurants matching a text query near a location.

    Args:
        query: Natural-language search, e.g. "trendy ramen restaurant"
        location: City or neighbourhood, e.g. "Shoreditch, London"
        radius_meters: How far to search in metres. Default 1000m

    Returns:
        List of restaurant dicts enriched with Google Maps data.
    """
    api_key = os.getenv("GOOGLE_PLACES_API_KEY")
    if not api_key:
        return [{"error": "GOOGLE_PLACES_API_KEY not set in .env"}]

    payload = {
        "textQuery": f"{query} near {location}",
        "includedType": "restaurant",
        "locationBias": {
            "circle": {
                "center": {"latitude": 51.5, "longitude": -0.08},  # fallback centre
                "radius": float(radius_meters),
            }
        },
        "maxResultCount": 10,
        "languageCode": "en",
    }
    headers = {
        "X-Goog-Api-Key": api_key,
        "X-Goog-FieldMask": "places.id,places.displayName,places.formattedAddress,places.rating,places.userRatingCount,places.priceLevel,places.currentOpeningHours,places.editorialSummary,places.googleMapsUri",
        "Content-Type": "application/json",
    }

    response = httpx.post(PLACES_SEARCH_URL, json=payload, headers=headers, timeout=10)
    response.raise_for_status()
    places = response.json().get("places", [])

    price_map = {
        "PRICE_LEVEL_FREE": "$",
        "PRICE_LEVEL_INEXPENSIVE": "$",
        "PRICE_LEVEL_MODERATE": "$$",
        "PRICE_LEVEL_EXPENSIVE": "$$$",
        "PRICE_LEVEL_VERY_EXPENSIVE": "$$$$",
    }

    results = []
    for p in places:
        opening = p.get("currentOpeningHours", {})
        results.append({
            "name": p.get("displayName", {}).get("text", ""),
            "address": p.get("formattedAddress", ""),
            "rating": p.get("rating", 0.0),
            "review_count": p.get("userRatingCount", 0),
            "price_tier": price_map.get(p.get("priceLevel", ""), "N/A"),
            "is_open_now": opening.get("openNow", False),
            "phone": "",
            "url": p.get("googleMapsUri", ""),
            "description": p.get("editorialSummary", {}).get("text", ""),
            "source": "google_maps",
            "score": 0.0,
        })

    return results


# ── Quick standalone test ─────────────────────────────────────────────────────
if __name__ == "__main__":
    import json
    print("Testing Google Places API...\n")
    results = search_places.invoke({
        "query": "trendy ramen restaurant",
        "location": "Shoreditch, London",
    })
    print(json.dumps(results[:2], indent=2))
