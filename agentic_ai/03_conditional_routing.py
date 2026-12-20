from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph


# 1. Define the shared state
class ConditionalChatState(TypedDict):
    user_input: str
    message_type: Literal["greeting", "question"]
    response: str


# 2. Node 1: Classifier
def classifier_node(state: ConditionalChatState) -> dict:
    """
    Classify the user input as either a greeting or a question.
    """
    # Compare whole words: a substring test would see "hi" inside "this".
    words = state["user_input"].lower().replace("!", " ").replace("?", " ").split()
    greeting_words = ["hi", "hello", "hey"]

    if any(word in greeting_words for word in words):
        message_type = "greeting"
    else:
        message_type = "question"

    return {"message_type": message_type}

# 3. Node 2A: Greeting response
def greeting_node(state: ConditionalChatState) -> dict:
    """
    Handle greeting messages.
    """
    return {"response": "Hello! Nice to meet you. How can I help you today?"}

# 4. Node 2B: Question response
def question_node(state: ConditionalChatState) -> dict:
    """
    Handle question-style messages.
    """
    user_text = state["user_input"]

    return {"response": f"That looks like a question. Let me think about: {user_text}"}

# 5. Router function
def route_by_message_type(state: ConditionalChatState) -> str:
    """
    Decide which node to run next based on message_type.
    """
    if state["message_type"] == "greeting":
        return "greeting"
    return "question"

# 6. Build the graph
graph_builder = StateGraph(ConditionalChatState)

graph_builder.add_node("classifier", classifier_node)
graph_builder.add_node("greeting", greeting_node)
graph_builder.add_node("question", question_node)

graph_builder.add_edge(START, "classifier")
# Conditional routing happens here
graph_builder.add_conditional_edges(
    "classifier",
    route_by_message_type,
    {
        "greeting": "greeting",
        "question": "question",
    },
)

graph_builder.add_edge("greeting", END)
graph_builder.add_edge("question", END)

graph = graph_builder.compile()

# 7. Run examples
if __name__ == "__main__":
    print("Example 1: Greeting input")
    result_1 = graph.invoke({"user_input": "Hello LangGraph!"})
    print(result_1)

    print("\nExample 2: Question input")
    result_2 = graph.invoke({"user_input": "What is LangGraph?"})
    print(result_2)
