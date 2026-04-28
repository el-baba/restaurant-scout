"""
agents/ranker.py — Ranker agent.

LEARNING NOTE: CONDITIONAL ROUTING / LOOPS
  The Ranker doesn't just produce output — it makes a decision that affects
  the graph's next step. It returns a special "needs_retry" flag that the
  graph's conditional edge reads to decide:
    - enough results → go to Writer
    - too few results → loop back to Supervisor with relaxed criteria

  This is how you implement retry loops in LangGraph. The graph itself
  handles the routing; the agent just sets a flag.
"""

import re
from state import GraphState, Restaurant


def _normalize_name(name: str) -> str:
    """Lowercase, strip punctuation — used for deduplication."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _score(restaurant: dict, term: str, web_snippets: list[dict]) -> float:
    """
    Simple scoring function. Returns a float 0–10.
    Higher = better match for the user's request.
    """
    score = 0.0

    # Rating (0–5 scale → up to 5 points)
    score += float(restaurant.get("rating", 0))

    # Review volume (log-scaled, up to 2 points)
    review_count = restaurant.get("review_count", 0)
    if review_count > 0:
        import math
        score += min(2.0, math.log10(review_count + 1))

    # Web buzz: +1 if the restaurant name appears in any web snippet
    name_lower = restaurant.get("name", "").lower()
    for snippet in web_snippets:
        if name_lower in snippet.get("content", "").lower():
            score += 1.0
            break

    # Term relevance: +0.5 if the search term appears in description
    if term.lower() in restaurant.get("description", "").lower():
        score += 0.5

    return round(score, 2)


def ranker_agent(state: GraphState) -> dict:
    """
    Merges results from all three sources, deduplicates, scores, and sorts.

    Returns updated state with:
      - ranked_results: sorted list of Restaurant dicts
      - search_params.retry_count incremented if we need to retry
    """
    yelp = state.get("yelp_results", [])
    maps = state.get("maps_results", [])
    term = state["search_params"]["term"]
    snippets = state.get("web_snippets", [])

    # Merge all results, deduplicating by normalised name
    seen: set[str] = set()
    merged: list[dict] = []

    for restaurant in yelp + maps:
        key = _normalize_name(restaurant.get("name", ""))
        if key and key not in seen:
            seen.add(key)
            merged.append(restaurant)

    # Score every restaurant
    for r in merged:
        r["score"] = _score(r, term, snippets)

    # Sort descending by score
    ranked = sorted(merged, key=lambda r: r["score"], reverse=True)

    print(f"[Ranker] {len(ranked)} unique results after deduplication")

    # Signal a retry if we have fewer than 3 solid results (score > 4)
    good_results = [r for r in ranked if r["score"] >= 4.0]
    needs_retry = len(good_results) < 3

    if needs_retry:
        current_retry = state["search_params"].get("retry_count", 0)
        # Cap retries at 2 to avoid infinite loops
        if current_retry < 2:
            updated_params = {**state["search_params"], "retry_count": current_retry + 1}
            print(f"[Ranker] Only {len(good_results)} good results — will retry (attempt {current_retry + 1})")
            return {"ranked_results": ranked, "search_params": updated_params}
        else:
            print("[Ranker] Max retries reached — proceeding with what we have")

    return {"ranked_results": ranked}


def should_retry(state: GraphState) -> str:
    """
    LEARNING NOTE: CONDITIONAL EDGE FUNCTIONS
      This function is used as a conditional edge in the graph.
      It receives the state and returns a string that LangGraph uses
      to decide which node to go to next.

      Return "supervisor" → loop back and try again with relaxed params
      Return "writer"     → we have enough results, proceed
    """
    params = state.get("search_params", {})
    retry_count = params.get("retry_count", 0) if params else 0
    ranked = state.get("ranked_results", [])
    good = [r for r in ranked if r.get("score", 0) >= 4.0]

    # If retry_count was incremented by ranker AND we're still under max, retry
    if len(good) < 3 and retry_count > 0 and retry_count <= 2:
        return "supervisor"
    return "writer"
