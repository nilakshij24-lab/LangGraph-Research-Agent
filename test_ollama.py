from dotenv import load_dotenv
import os

from langchain_ollama import ChatOllama

load_dotenv()

llm = ChatOllama(
    model=os.getenv("LLM_MODEL", "llama3.2:3b"),
    base_url=os.getenv(
        "OLLAMA_HOST",
        "http://localhost:11434"
    ),
    temperature=0
)

response = llm.invoke(
    "Explain LangGraph in simple words."
)

print(response.content)