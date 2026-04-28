"""
main.py — RestaurantScout graph entry point.

LEARNING NOTE: BUILDING A LANGGRAPH GRAPH
  A graph has three building blocks:
    1. Nodes   — functions that read/write state (our agents)
    2. Edges   — connections between nodes (always run next)
    3. Conditional edges — connections decided at runtime by a function

  The flow we're building:

    START
      │
      ▼
    supervisor ──────────────────────────────────────────────────────┐
      │                                                              │ (retry)
      ├─── yelp_agent ───┐                                           │
      ├─── maps_agent ───┼──► ranker ──[should_retry?]──► writer ──► END
      └─── web_search ───┘             └────────────────────────────┘

LEARNING NOTE: PARALLEL FAN-OUT
  When you add edges from one node to MULTIPLE nodes, LangGraph runs them
  in parallel automatically. No extra setup needed — just add the edges.
  The graph waits for ALL parallel branches to complete before moving on.

Usage:
    python main.py "find me a cool ramen spot near Shoreditch"
    python main.py   (interactive mode — prompts you)
"""

import sys
from langgraph.graph import StateGraph, START, END
from state import GraphState
from agents.supervisor import supervisor_agent
from agents.yelp_agent import yelp_agent
from agents.maps_agent import maps_agent
from agents.web_search_agent import web_search_agent
from agents.ranker import ranker_agent, should_retry
from agents.writer import writer_agent


def build_graph() -> StateGraph:
    """
    Construct and compile the RestaurantScout graph.

    LEARNING NOTE:
      We build the graph once and reuse it for all queries.
      `.compile()` validates the graph (checks for unreachable nodes,
      missing edges, etc.) and returns a runnable object.
    """
    graph = StateGraph(GraphState)

    # ── Add nodes (agents) ────────────────────────────────────────────────────
    graph.add_node("supervisor", supervisor_agent)
    graph.add_node("yelp_agent", yelp_agent)
    graph.add_node("maps_agent", maps_agent)
    graph.add_node("web_search_agent", web_search_agent)
    graph.add_node("ranker", ranker_agent)
    graph.add_node("writer", writer_agent)

    # ── Add edges ─────────────────────────────────────────────────────────────

    # Entry point
    graph.add_edge(START, "supervisor")

    # Supervisor → parallel fan-out to all three specialists
    # LEARNING NOTE: Adding edges from one node to many = parallel execution
    graph.add_edge("supervisor", "yelp_agent")
    graph.add_edge("supervisor", "maps_agent")
    graph.add_edge("supervisor", "web_search_agent")

    # All three specialists → ranker (LangGraph waits for all to finish)
    graph.add_edge("yelp_agent", "ranker")
    graph.add_edge("maps_agent", "ranker")
    graph.add_edge("web_search_agent", "ranker")

    # LEARNING NOTE: CONDITIONAL EDGES
    # `add_conditional_edges` calls `should_retry(state)` after ranker runs.
    # The return value ("supervisor" or "writer") determines the next node.
    # The dict maps return values → node names.
    graph.add_conditional_edges(
        "ranker",
        should_retry,
        {"supervisor": "supervisor", "writer": "writer"},
    )

    # Terminal edge
    graph.add_edge("writer", END)

    return graph.compile()


def run(query: str) -> str:
    """Run the full graph for a single query and return the final output."""
    app = build_graph()

    # LEARNING NOTE: VISUALISE THE GRAPH
    # Uncomment to print a Mermaid diagram of the graph structure:
    # print(app.get_graph().draw_mermaid())

    initial_state: GraphState = {
        "user_query": query,
        "search_params": None,
        "yelp_results": [],
        "maps_results": [],
        "web_snippets": [],
        "ranked_results": [],
        "final_output": "",
        "error": None,
    }

    print(f"\n🔍 Searching: {query}\n")
    final_state = app.invoke(initial_state)
    return final_state["final_output"]


if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("What are you looking for? > ").strip()
        if not query:
            query = "Find me a cool ramen spot near Shoreditch, London"

    result = run(query)
    print("\n" + "=" * 60)
    print(result)
    print("=" * 60)
