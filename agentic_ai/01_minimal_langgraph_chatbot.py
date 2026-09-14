from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class ChatState(TypedDict):
    user_input: str
    response: str

def chatbot_node(state: ChatState) -> dict:
    # Return only the keys you changed — LangGraph merges them into the state.
    return {"response": f"You said {state['user_input']}"}

#Build graph
graph_builder = StateGraph(ChatState)

# Add one node
graph_builder.add_node("chatbot", chatbot_node)

# Define flow
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)

#Compile Graph
graph = graph_builder.compile()


#Run graph
result = graph.invoke({"user_input": "Hello LangGraph!"})
print(result)
