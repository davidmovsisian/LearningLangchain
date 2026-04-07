from typing import Annotated, TypedDict
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.checkpoint.memory import MemorySaver
from pathlib import Path

img_path = Path(__file__).resolve().parent / "graph.png"

class State(TypedDict):
    messages: Annotated[list, add_messages]


builder = StateGraph(State)

model = ChatOpenAI()

def chatbot(state: State):
    answer = model.invoke(state["messages"])
    return {"messages": [answer]}


# Add the chatbot node
builder.add_node("chatbot", chatbot)

# Add edges
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

graph = builder.compile()

graph.get_graph().draw_mermaid_png(output_file_path = img_path)

# Run the graph
input_ = {"messages": [HumanMessage("hi!")]}
for chunk in graph.stream(input_):
    print(chunk['chatbot']['messages'][0].content)
