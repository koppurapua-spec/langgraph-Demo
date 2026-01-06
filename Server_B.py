import os
import time
from dotenv import load_dotenv

from mcp.server.fastmcp import FastMCP
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

load_dotenv()

def build_graph():
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0.2,
    )

    async def llm_node(state: dict) -> dict:
        question = state["question"]
        msg = await llm.ainvoke(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a business assistant.\n"
                        "Answer clearly and professionally.\n"
                        "Keep the response SHORT: maximum 4–5 concise lines.\n"
                        "No long paragraphs, no fluff."
                    ),
                },
                {"role": "user", "content": question},
            ]
        )
        return {"answer": msg.content}

    g = StateGraph(dict)
    g.add_node("llm", llm_node)
    g.set_entry_point("llm")
    g.add_edge("llm", END)
    return g.compile()

graph = build_graph()

mcp = FastMCP("Business-Agent-Server-B", json_response=True)

@mcp.tool()
async def ask_agent(question: str) -> str:
    result = await graph.ainvoke({"question": question})
    return result["answer"]

@mcp.tool()
def ping() -> dict:
    return {"ok": True, "server": "B", "type": "business", "ts": int(time.time())}

if __name__ == "__main__":
    mcp.run(transport="streamable-http")
