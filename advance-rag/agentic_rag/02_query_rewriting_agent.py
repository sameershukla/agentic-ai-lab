import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional CLAUDE_MODEL) from .env
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

llm = ChatAnthropic(model=MODEL)

REWRITE_SYSTEM = SystemMessage(content="""You are a search query specialist.
Rewrite the user's question as a short, precise search query.
Remove conversational filler. Resolve pronouns. Use technical terminology.
Return ONLY the rewritten query, nothing else. Max 10 words.""")


def rewrite_query(original_question: str) -> str:
    """Rewrite a user question into the best possible search query."""
    response = llm.invoke([REWRITE_SYSTEM, HumanMessage(content=original_question)])
    return response.text.strip()


vague_queries = [
    "it keeps crashing when processing big files",
    "how do I fix the connection thing",
    "the job runs forever and never finishes",
]

for q in vague_queries:
    rewritten = rewrite_query(q)
    print(f"\nOriginal : {q}")
    print(f"Rewritten: {rewritten}")
