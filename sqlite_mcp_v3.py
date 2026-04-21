import asyncio
import os
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
#from langchain_google_generative_ai import ChatGoogleGenerativeAI

load_dotenv()
print ("Environment variables loaded from .env file")

# Initialize model and server parameters 
model = ChatGroq(model="llama-3.1-8b-instant", api_key=os.environ["GROQ_API_KEY"])

# System prompt to instruct the model on tool usage
system_message = """You are a helpful database assistant. When the user asks about data in the database, 
you MUST use the available tools (read_query or execute_sql) to fetch the data. 
Do not try to answer from memory - always use the tools to query the database.
If you need to run a SQL query, use the read_query tool with a proper SELECT statement."""
server_params = StdioServerParameters(
    command="uv",
    args=[
        #"--directory", 
        #"servers-archived/src/sqlite",
        "run", 
        "mcp-server-sqlite",
        "--db-path",
        "database.db",
    ],
)

async def process_query(agent, query):
    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=query)
    ]
    response = await agent.ainvoke({"messages": messages})
    return response["messages"][-1].content

async def main():
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await load_mcp_tools(session)
            agent = create_agent(model, tools)
            
            print("SQLite Database Assistant (type 'exit' to quit)")
            
            while True:
                query = input("\nEnter your query: ").strip()
                if query.lower() == 'exit':
                    break
                if not query:
                    continue
                    
                print("\nProcessing...\n")
                response = await process_query(agent, query)
                print(f"\nAnswer: {response}")

if __name__ == "__main__":
    asyncio.run(main())