import ast
from typing import Annotated, TypedDict
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.vectorstores.in_memory import InMemoryVectorStore
from langchain_core.documents import Document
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
embeddings = OpenAIEmbeddings()
tools_retriver = InMemoryVectorStore.from_documents([Document(tool.description,
        metadata={"tool_name": tool.name}) for tool in tools], embeddings).as_retriever()


class State(TypedDict):
    messages: Annotated[list, add_messages]
    selected_tools: list[str]


def model_node(state: State) -> State:
    selected_tools = [tool for tool in tools if tool.name in state["selected_tools"]]
    answer = model.bind_tools(selected_tools).invoke(state["messages"])
    return {"messages": [answer]}

def select_tools_node(state: State) -> State:
    query = state["messages"][-1].content
    tool_docs = tools_retriver.invoke(query)
    selected_tools = [doc.metadata["tool_name"] for doc in tool_docs]
    return {
        "selected_tools": selected_tools
    }

builder = StateGraph(State)
builder.add_node("model", model_node)
builder.add_node("select_tools", select_tools_node)
builder.add_node("tools", ToolNode(tools))
builder.add_edge(START, "select_tools")
builder.add_edge("select_tools", "model")
builder.add_conditional_edges("model", tools_condition)
builder.add_edge("tools", "model")

graph = builder.compile()
graph.get_graph().draw_mermaid_png(output_file_path = img_path)

input = {"messages": [HumanMessage(content="What is 123 * 456?")]}
output = graph.invoke(input)
print(output['messages'][-1].content)

# Pretty print message type and content
# for msg in output['messages']:
#     print(f"Type: {type(msg).__name__}")
#     print(f"Content: {getattr(msg, 'content', msg)}")
#     print("-" * 40)

input = {
    "messages": [
        HumanMessage(
            "How old was the 30th president of the United States when he died?"
        )
    ]
}
output = graph.invoke(input)
print(output['messages'][-1].content)

# Pretty print message type and content
# for msg in output['messages']:
#     print(f"Type: {type(msg).__name__}")
#     print(f"Content: {getattr(msg, 'content', msg)}")
#     print("-" * 40)
