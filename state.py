"""
state.py — Shared state for the RestaurantScout graph.

Every agent reads from and writes to this single TypedDict.
LangGraph threads this state through each node automatically.

LEARNING NOTE:
  TypedDict is just a Python dict with type hints.
  Agents receive the full state, modify their slice, and return the update.
  LangGraph merges the update back — you never overwrite the whole state.
"""

from typing import TypedDict, Optional


class SearchParams(TypedDict):
    """Structured search parameters extracted from the user's natural-language prompt."""
    location: str          # e.g. "Shoreditch, London"
    term: str              # e.g. "ramen"
    price: str             # Yelp price filter: "1", "1,2", "1,2,3", "1,2,3,4"
    open_now: bool         # only show places currently open
    radius_meters: int     # search radius (default 1000m = ~10 min walk)
    retry_count: int       # how many times the Supervisor has relaxed criteria


class Restaurant(TypedDict):
    """A single restaurant record, merged from all data sources."""
    name: str
    address: str
    rating: float          # 0–5
    review_count: int
    price_tier: str        # "$", "$$", "$$$", "$$$$"
    is_open_now: bool
    phone: str
    url: str               # Yelp or Google Maps URL
    description: str       # editorial summary or web snippet
    source: str            # "yelp", "google_maps", "web_search", or "merged"
    score: float           # computed by Ranker; higher = better match


class GraphState(TypedDict):
    """
    The full state of the RestaurantScout graph.

    Each field is owned by one agent but readable by all:
      - user_query       → set by main.py on startup
      - search_params    → set by Supervisor
      - yelp_results     → set by YelpAgent
      - maps_results     → set by MapsAgent
      - web_snippets     → set by WebSearchAgent
      - ranked_results   → set by Ranker
      - final_output     → set by Writer
      - error            → set by any agent on failure
    """
    user_query: str
    search_params: Optional[SearchParams]
    yelp_results: list[Restaurant]
    maps_results: list[Restaurant]
    web_snippets: list[dict]           # raw Tavily results: {title, url, content}
    ranked_results: list[Restaurant]
    final_output: str
    error: Optional[str]
