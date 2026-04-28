"""
agents/yelp_agent.py — Yelp specialist agent.

LEARNING NOTE: TOOL-CALLING AGENTS
  This agent is an "agentic" node: it has access to a tool and can decide
  to call it. We use `create_react_agent` from langgraph-prebuilt which
  implements the ReAct loop (Reason → Act → Observe → Reason → ...).

  For a simple, deterministic tool call like this, it's fine to also call
  the tool directly (without an LLM deciding). We use the LLM here so you
  can see how tool-calling works — it's the same pattern used in complex agents.
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv
from tools.yelp import search_yelp
from state import GraphState

load_dotenv()


def yelp_agent(state: GraphState) -> dict:
    """Calls the Yelp API and stores results in state."""
    params = state["search_params"]

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    agent = create_react_agent(llm, tools=[search_yelp])

    message = (
        f"Search Yelp for '{params['term']}' restaurants near '{params['location']}'. "
        f"Use price filter '{params['price']}', radius {params['radius_meters']} metres"
        + (", open now" if params["open_now"] else "") + "."
    )

    result = agent.invoke({"messages": [HumanMessage(content=message)]})

    # The last message from the agent contains the tool's output
    # extract the actual list from the tool result
    tool_messages = [m for m in result["messages"] if hasattr(m, "name") and m.name == "search_yelp"]
    if tool_messages:
        import json, ast
        raw = tool_messages[-1].content
        try:
            restaurants = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            try:
                restaurants = ast.literal_eval(raw)
            except Exception:
                restaurants = []
    else:
        restaurants = []

    print(f"[YelpAgent] Found {len(restaurants)} results")
    return {"yelp_results": restaurants}
