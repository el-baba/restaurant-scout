"""
agents/writer.py — Writer agent.

Takes the ranked restaurant list and produces a friendly, opinionated
recommendation the user would actually enjoy reading.

LEARNING NOTE: END NODES
  The Writer is the terminal node of the graph — it sets "final_output"
  and there are no outgoing edges. LangGraph detects the END and stops.
  The caller (main.py) reads state["final_output"] after the graph finishes.
"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from state import GraphState

load_dotenv()


WRITER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an enthusiastic food writer who gives opinionated,
concise restaurant recommendations. Be specific and vivid — mention the vibe,
what to order, and why it's worth visiting. Keep each recommendation to 3–4 sentences.
Don't use bullet points — write flowing prose for each restaurant."""),
    ("human", """The user asked: "{user_query}"

Here are the top restaurants found (already ranked by score):
{restaurants}

Web snippets about the area (use for colour/context if relevant):
{web_context}

Write friendly recommendations for the top 3–5 restaurants.
Start with a one-sentence intro, then give each restaurant its own short paragraph.
End with a quick "Pro tip" based on the web snippets if you spotted something useful."""),
])


def writer_agent(state: GraphState) -> dict:
    """Produces the final human-readable recommendation output."""
    ranked = state.get("ranked_results", [])[:5]  # top 5 max
    snippets = state.get("web_snippets", [])

    if not ranked:
        return {"final_output": "Sorry, I couldn't find any matching restaurants. Try a broader search!"}

    # Format restaurant data for the prompt
    restaurant_lines = []
    for i, r in enumerate(ranked, 1):
        line = (
            f"{i}. {r['name']} — {r.get('price_tier', 'N/A')} — "
            f"Rating: {r.get('rating', 'N/A')}/5 ({r.get('review_count', 0)} reviews) — "
            f"{r.get('address', '')} — {r.get('description', '')} — "
            f"{'Open now' if r.get('is_open_now') else 'Check hours'} — {r.get('url', '')}"
        )
        restaurant_lines.append(line)

    web_context = "\n".join(
        f"• {s['title']}: {s['content'][:200]}" for s in snippets[:3]
    )

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    chain = WRITER_PROMPT | llm

    response = chain.invoke({
        "user_query": state["user_query"],
        "restaurants": "\n".join(restaurant_lines),
        "web_context": web_context or "No web snippets available.",
    })

    print("[Writer] Final output generated")
    return {"final_output": response.content}
