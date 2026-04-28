"""
agents/supervisor.py — Supervisor agent.

LEARNING NOTE: THE SUPERVISOR PATTERN
  The Supervisor is the entry point of the graph. Its job is to:
    1. Parse the user's natural-language query into structured search params
    2. Decide whether to run all agents or relax criteria on a retry

  It does NOT search for restaurants — it only plans.
  This separation of concerns is core to multi-agent design.

LEARNING NOTE: STRUCTURED OUTPUT
  Instead of parsing free-form LLM text, we use `with_structured_output()`
  to force the LLM to return a typed Pydantic model. This is much more
  reliable than string parsing and gives us type safety.
"""

import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from state import GraphState, SearchParams

load_dotenv()


# ── Pydantic model for structured LLM output ─────────────────────────────────
# The LLM must return JSON that matches this schema exactly.
class ParsedIntent(BaseModel):
    location: str = Field(description="The location/neighbourhood to search in")
    term: str = Field(description="What type of food or restaurant vibe to search for")
    price: str = Field(description="Yelp price filter: '1', '1,2', '1,2,3', or '1,2,3,4'")
    open_now: bool = Field(description="True if the user wants places open right now")
    radius_meters: int = Field(description="Search radius in metres, e.g. 1000 for a 10-min walk")


# ── Prompt ────────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are the Supervisor for a restaurant discovery system.
Your job is to parse the user's request into structured search parameters.

Rules:
- If no location is mentioned, use "London, UK" as a safe default
- If no price preference is mentioned, use "1,2,3" (exclude very expensive)
- "open now" / "open tonight" / "open today" → open_now = true
- Radius: 500m for "nearby"/"walking distance", 2000m for "around", 5000m for "in the area"
- Default radius: 1000m
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "User request: {user_query}\n\nThis is retry #{retry_count}. If retry > 0, relax criteria: expand radius by 50%, set price to '1,2,3,4', set open_now to false."),
])


# ── Agent function ────────────────────────────────────────────────────────────
def supervisor_agent(state: GraphState) -> dict:
    """
    LangGraph node function.

    LEARNING NOTE: NODE FUNCTIONS
      Every node in a LangGraph graph is just a Python function that:
        - receives the current GraphState as input
        - returns a dict with the fields it wants to UPDATE
      LangGraph merges your returned dict into the existing state.
      You never replace the whole state — only your slice.
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    structured_llm = llm.with_structured_output(ParsedIntent)
    chain = prompt | structured_llm

    parsed: ParsedIntent = chain.invoke({
        "user_query": state["user_query"],
        "retry_count": state.get("search_params", {}).get("retry_count", 0) if state.get("search_params") else 0,
    })

    retry_count = 0
    if state.get("search_params"):
        retry_count = state["search_params"].get("retry_count", 0)

    search_params: SearchParams = {
        "location": parsed.location,
        "term": parsed.term,
        "price": parsed.price,
        "open_now": parsed.open_now,
        "radius_meters": parsed.radius_meters,
        "retry_count": retry_count,
    }

    print(f"\n[Supervisor] Parsed intent: {search_params}")
    return {"search_params": search_params}
