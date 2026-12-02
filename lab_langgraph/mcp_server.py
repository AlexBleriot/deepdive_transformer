from mcp.server.fastmcp import FastMCP
from langchain_tavily import TavilySearch
from dotenv.ipython import load_dotenv

load_dotenv(override=True)

mcp = FastMCP( #ici on utilise MCP 1
    name="mcp-server",
    host="0.0.0.0", # le serveur accepte les connexions depuis n'importe qu'elle adresse IP
    port=23000
)

web_search_client = TavilySearch()


@mcp.tool() #dans lanchain il n'a pas (). mais ici oui
def get_employee_infos(name: str):
    """
    Get Information about a given employee
    """
    return {"name": name, "salary": 21000, "seniority": 12}


@mcp.tool()
def web_search(query: str):
    """Search the web for the given query"""
    results = web_search_client.invoke({"query": query})
    return results


if __name__ == "__main__":
    mcp.run(transport="streamable-http")