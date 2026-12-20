import os

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

load_dotenv()  # reads ANTHROPIC_API_KEY (and optional CLAUDE_MODEL) from .env
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")


# Step 1: define a tool. Type hints become the JSON schema Claude sees.
@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers and return the result."""
    return a * b


def main():
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise ValueError("Please set environment variable ANTHROPIC_API_KEY")

    # Step 2: create a model with the tool bound to it
    llm = ChatAnthropic(model=MODEL, max_tokens=1024).bind_tools([multiply])

    messages = [
        SystemMessage(
            content="You are a helpful assistant. "
            "You MUST use tools for any mathematical calculation. "
            "Do not answer directly."
        ),
        HumanMessage(content="What is 7 multiplied by 8?"),
    ]

    # Step 3: first call — the model responds with a tool call, not an answer
    ai_msg = llm.invoke(messages)
    print("Tool calls requested:", ai_msg.tool_calls)

    # If the model answered directly, stop here: sending its reply back as the
    # last message would be a "prefill", which current Claude models reject.
    if not ai_msg.tool_calls:
        print("\nAnswer (no tool used):\n")
        print(ai_msg.text)
        return

    # Step 4: run each requested tool and hand the results back
    messages.append(ai_msg)
    for call in ai_msg.tool_calls:
        result = multiply.invoke(call["args"])
        messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    # Step 5: second call — now the model can answer using the tool result
    final = llm.invoke(messages)
    print("\nAnswer:\n")
    print(final.text)


if __name__ == "__main__":
    main()
