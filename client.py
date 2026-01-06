import os
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient

SERVER_C_SCRIPT = os.path.abspath("Server_C.py")  
async def main():
    client = MultiServerMCPClient(
        {
            # Server B is HTTP 
            "server_b": {
                "transport": "streamable_http", 
                "url": "http://127.0.0.1:8000/mcp",
            },
            "server_c": {
                "transport": "stdio",
                "command": "python",
                "args": [SERVER_C_SCRIPT],
            },
        }
    )

    tools = await client.get_tools()
    tool_map = {t.name: t for t in tools}

    ask_b = tool_map["ask_agent"]        
    ask_c = tool_map["ask_agent_c"]    

    print("\n Auto-router client ready. Type a question. 'exit' to quit.\n")

    while True:
        q = input("You > ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            print("Bye!")
            break
        t = q.lower()
        business_keywords = [
            "resume", "cover letter", "interview", "meeting", "deadline", "team", "manager",
            "startup", "product", "pricing", "revenue", "profit", "sales", "marketing",
            "finance", "budget", "invoice", "proposal", "roadmap", "strategy", "stakeholder",
            "client", "kpi", "okr", "business", "company"
        ]
        is_business = any(k in t for k in business_keywords)

        if is_business:
            ans = await ask_b.ainvoke({"question": q})
            print("\n[Business Agent - Server B]\n", ans, "\n")
        else:
            ans = await ask_c.ainvoke({"user_input": q})
            print("\n[General Agent - Server C]\n", ans, "\n")

if __name__ == "__main__":
    asyncio.run(main())
