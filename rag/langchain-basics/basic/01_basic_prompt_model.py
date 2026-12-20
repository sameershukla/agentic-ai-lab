import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional CLAUDE_MODEL) from .env
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

def main():
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise ValueError("Please set ANTHROPIC_API_KEY before running this script.")

    llm = ChatAnthropic(
        model=MODEL,
        max_tokens=1024
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that explains concepts simply"),
        ("user", "Explain {topic} in 3 simple lines")
    ])

    chain = prompt | llm
    response = chain.invoke({"topic": "What LangChain is and put numbering before every topic?"})
    print(response.text)

if __name__ == "__main__":
    main()
