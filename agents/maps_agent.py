"""
agents/maps_agent.py — Google Maps specialist agent.

LEARNING NOTE: DIRECT TOOL CALLS VS REACT AGENTS
  Here we call the tool directly instead of spinning up a ReAct loop.
  This is faster and cheaper — use a ReAct agent only when the LLM needs
  to *reason* about which tool to call or how many times to call it.
  For a single deterministic call, call the tool yourself.
"""

from dotenv import load_dotenv
from tools.maps import search_places
from state import GraphState

load_dotenv()


def maps_agent(state: GraphState) -> dict:
    """Calls the Google Places API and stores results in state."""
    params = state["search_params"]

    results = search_places.invoke({
        "query": params["term"],
        "location": params["location"],
        "radius_meters": params["radius_meters"],
    })

    print(f"[MapsAgent] Found {len(results)} results")
    return {"maps_results": results}
