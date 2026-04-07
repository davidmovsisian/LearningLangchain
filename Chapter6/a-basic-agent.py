import ast
from typing import Annotated, TypedDict
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from pathlib import Path

img_path = Path(__file__).resolve().parent / "graph.png"

@tool
def calculator(query: str) -> str:
    """A calculator tool that can solve math problems."""
    try:
        # Only allow math operations, no builtins or variables
        result = eval(query, {"__builtins__": None}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"

search = DuckDuckGoSearchRun()
tools = [calculator, search]
model = ChatOpenAI(temperature=0.1).bind_tools(tools)

class State(TypedDict):
    messages: Annotated[list, add_messages]

def model_node(state: State) -> State:
    answer = model.invoke(state["messages"])
    return {"messages": [answer]}

builder = StateGraph(State)
builder.add_node("model", model_node)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "model")
builder.add_conditional_edges("model", tools_condition)
builder.add_edge("tools", "model")

graph = builder.compile()
graph.get_graph().draw_mermaid_png(output_file_path = img_path)

input = {"messages": [HumanMessage(content="What is 123 * 456?")]}
output = graph.invoke(input)

# Pretty print message type and content
for msg in output['messages']:
    print(f"Type: {type(msg).__name__}")
    print(f"Content: {getattr(msg, 'content', msg)}")
    print("-" * 40)

input = {
    "messages": [
        HumanMessage(
            "How old was the 30th president of the United States when he died?"
        )
    ]
}
output = graph.invoke(input)

# Pretty print message type and content
for msg in output['messages']:
    print(f"Type: {type(msg).__name__}")
    print(f"Content: {getattr(msg, 'content', msg)}")
    print("-" * 40)
