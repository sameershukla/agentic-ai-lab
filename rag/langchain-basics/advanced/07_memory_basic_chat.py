import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.chat_history import InMemoryChatMessageHistory

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional CLAUDE_MODEL) from .env
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")


def main() -> None:
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise ValueError("Please set ANTHROPIC_API_KEY before running this script.")

    llm = ChatAnthropic(model=MODEL)

    # In-memory chat history for the current session.
    # Memory only works if BOTH sides of every turn are stored:
    # the user's message before the call, the model's reply after it.
    chat_history = InMemoryChatMessageHistory()
    print("Basic memory chat started. Type 'exit' to quit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            print("\n Chat ended")
            break

        if not user_input:
            print("Please enter a message:")
            continue

        chat_history.add_user_message(user_input)
        response = llm.invoke(chat_history.messages)
        chat_history.add_ai_message(response)
        print(f"\n AI {response.text}\n")


if __name__ == "__main__":
    main()
