from dotenv import load_dotenv
from langchain_tavily import TavilySearch
import os

load_dotenv()

api_key = os.getenv("TAVILY_API_KEY")

if not api_key:
    print("ERROR: Tavily API key not found!")

else:
    print("Tavily API key loaded successfully!")

    search_tool = TavilySearch(max_results=5)

    try:
        results = search_tool.invoke({
            "query": "Latest developments in Artificial Intelligence in Healthcare"
        })

        print("\nRAW SEARCH RESPONSE:")
        print(results)

        if isinstance(results, dict):
            print("\nNumber of results:",
                  len(results.get("results", [])))

    except Exception as e:
        print("\nTAVILY ERROR:", repr(e))