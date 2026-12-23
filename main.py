
import os
from typing import TypedDict

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, START, END

# Load environment variables
load_dotenv()

print("Loading Research Agent...")

# Connect to Ollama
llm = ChatOllama(
    model=os.getenv("LLM_MODEL", "llama3.2:3b"),
    base_url=os.getenv(
        "OLLAMA_HOST",
        "http://localhost:11434"
    ),
    temperature=0
)

# Create Tavily search tool
search_tool = TavilySearch(
    max_results=5
)


# 1. Define shared state
class ResearchState(TypedDict):
    topic: str
    plan: str
    search_results: str
    report: str
    retry_count: int
    error: str


# 2. Planning node
def plan_node(state: ResearchState):

    print("\nPlanning research...")

    prompt = f"""
    You are a research planning assistant.

    Create a research plan for:
    {state['topic']}

    Include:
    1. Introduction
    2. Important concepts
    3. Recent developments
    4. Advantages and challenges
    5. Conclusion
    """

    response = llm.invoke(prompt)

    return {
        "plan": response.content
    }


# 3. Execution node
def execute_node(state: ResearchState):

    print("\nSearching the web...")

    try:

        query = (
            f"{state['topic']} "
            "recent developments, benefits, challenges and applications"
        )

        print("\nSearch query:", query)

        results = search_tool.invoke({
            "query": query
        })

        # Extract search results
        if isinstance(results, dict):
            search_items = results.get("results", [])
        else:
            search_items = results

        if not search_items:
            raise ValueError("Tavily returned no search results")

        formatted_results = ""

        for item in search_items:

            formatted_results += (
                f"\nTitle: {item.get('title', 'No title')}\n"
                f"URL: {item.get('url', 'No URL')}\n"
                f"Content: {item.get('content', 'No content')}\n"
                + "-" * 50
            )

        print(
            f"\nSuccessfully retrieved {len(search_items)} results!"
        )

        return {
            "search_results": formatted_results,
            "error": ""
        }

    except Exception as e:

        print("\nSearch failed:", repr(e))

        return {
            "search_results": "",
            "error": str(e),
            "retry_count": state["retry_count"] + 1
        }


# 4. Summarisation node
def summarise_node(state: ResearchState):

    print("\nGenerating research report...")

    if not state["search_results"]:

        report = f"""
# Research Report

## Topic: {state['topic']}

Research could not be completed.

Error: {state['error']}
"""

    else:

        prompt = f"""
        You are a professional research report writer.

        Topic:
        {state['topic']}

        Research plan:
        {state['plan']}

        Search results:
        {state['search_results']}

        Create a structured Markdown report containing:

        1. Title
        2. Introduction
        3. Main Findings
        4. Advantages
        5. Challenges
        6. Conclusion
        7. References with source URLs

        Only use information supported by the search results.
        Do not invent facts or references.
        """

        response = llm.invoke(prompt)

        report = response.content

    # Save report
    os.makedirs("reports", exist_ok=True)

    with open(
        "reports/research_report.md",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    print("\nReport saved successfully!")

    return {
        "report": report
    }


# 5. Conditional retry function
def check_search_status(state: ResearchState):

    if not state["error"]:
        return "summarise"

    if state["retry_count"] < 2:

        print("\nRetrying web search...")

        return "execute"

    print("\nMaximum retries reached.")

    return "summarise"


# 6. Create LangGraph workflow
workflow = StateGraph(ResearchState)

workflow.add_node("plan", plan_node)
workflow.add_node("execute", execute_node)
workflow.add_node("summarise", summarise_node)

workflow.add_edge(START, "plan")
workflow.add_edge("plan", "execute")

workflow.add_conditional_edges(
    "execute",
    check_search_status,
    {
        "execute": "execute",
        "summarise": "summarise"
    }
)

workflow.add_edge("summarise", END)

# Compile graph
app = workflow.compile()


# 7. Generate Mermaid workflow diagram
mermaid_code = app.get_graph().draw_mermaid()

with open(
    "workflow.mmd",
    "w",
    encoding="utf-8"
) as file:

    file.write(mermaid_code)


# 8. Main application
def main():

    print("\n===================================")
    print("     LANGGRAPH RESEARCH AGENT")
    print("===================================")

    topic = input("\nEnter your research topic: ").strip()

    if not topic:
        print("\nPlease enter a valid research topic.")
        return

    initial_state = {
        "topic": topic,
        "plan": "",
        "search_results": "",
        "report": "",
        "retry_count": 0,
        "error": ""
    }

    print("\nStarting Research Agent...")

    result = app.invoke(initial_state)

    print("\n========== FINAL REPORT ==========")

    print(result["report"])

    print("\nResearch completed!")
    print("Report location: reports/research_report.md")


# 9. Run application
if __name__ == "__main__":
    main()
