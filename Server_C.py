import os
import time
from dotenv import load_dotenv

from mcp.server.fastmcp import FastMCP
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

load_dotenv()

def build_graph():
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL_C", os.getenv("OPENAI_MODEL", "gpt-4o-mini")),
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=float(os.getenv("TEMP_C", "0.2")),
    )

    async def llm_node(state: dict) -> dict:
        user_input = state["input"]
        msg = await llm.ainvoke(
            [
                {
                    "role": "system",
                    "content": (
                        "You are a helpful general assistant.\n"
                        "Answer briefly and clearly.\n"
                        "Limit the response to 4–5 short lines.\n"
                        "Avoid unnecessary details."
                    ),
                },
                {"role": "user", "content": user_input},
            ]
        )
        return {"output": msg.content}

    g = StateGraph(dict)
    g.add_node("llm", llm_node)
    g.set_entry_point("llm")
    g.add_edge("llm", END)
    return g.compile()

graph = build_graph()

mcp = FastMCP("General-Agent-Server-C", json_response=True)

@mcp.tool()
async def ask_agent_c(user_input: str) -> str:
    result = await graph.ainvoke({"input": user_input})
    return result["output"]

@mcp.tool()
def ping_c() -> dict:
    return {"ok": True, "server": "C", "type": "general", "ts": int(time.time())}

if __name__ == "__main__":
    mcp.run(transport="stdio")
