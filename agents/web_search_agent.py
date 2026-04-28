"""
agents/web_search_agent.py — Web search specialist agent.

Searches for food blog posts and "best of" lists to find hype and new openings
that the structured APIs don't surface.
"""

from dotenv import load_dotenv
from tools.web_search import web_search
from state import GraphState

load_dotenv()


def web_search_agent(state: GraphState) -> dict:
    """Searches the web for restaurant buzz and stores snippets in state."""
    params = state["search_params"]

    # Build a search query that finds recent, opinionated content
    query = f"best new {params['term']} restaurant {params['location']} 2024 2025 opening review"

    snippets = web_search.invoke({"query": query, "max_results": 5})

    print(f"[WebSearchAgent] Found {len(snippets)} web snippets")
    return {"web_snippets": snippets}
