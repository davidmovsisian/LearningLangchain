from typing import Annotated, TypedDict
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.checkpoint.memory import MemorySaver

class State(TypedDict):
    messages: Annotated[list, add_messages]

builder = StateGraph(State)
model = ChatOpenAI()

#node function
def chatboat(state:State):
    answer = model.invoke(state['messages'])
    return {"messages": [answer]}

builder.add_node("chatbot", chatboat)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

graph = builder.compile(checkpointer=MemorySaver())

thread1 = {"configurable": {"thread_id": "1"}}
input1 = {"messages": [HumanMessage("hi! my name is bob")]}
result1 = graph.invoke(input1, thread1)
for msg in result1['messages']:
    print(msg.content)
print("\n")

input2 = {"messages": [HumanMessage("What is my name?")]}
result2 = graph.invoke(input2, thread1)
for msg in result2['messages']:
    print(msg.content)

#Get State
print(graph.get_state(thread1))
