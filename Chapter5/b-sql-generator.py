from typing import Annotated, TypedDict
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END, add_messages
from pathlib import Path

img_path = Path(__file__).resolve().parent / "graph.png"

model_low_temp = ChatOpenAI(temperature=0.1)
model_high_temp = ChatOpenAI(temperature=0.7)

# Shared state between nodes
class State(TypedDict):
    # chat history
    messages: Annotated[list, add_messages]
    # input
    user_query: str
    # outpur
    sql_query: str
    sql_explanation: str

class Input(TypedDict):
    user_query: str

class Output(TypedDict):
    sql_query: str
    sql_explanation: str


database_schema = """
Table 'Product':
- product_id (INT, Primary Key)
- product_name (VARCHAR)
- category (VARCHAR)

Table 'Sales':
- sale_id (INT, Primary Key)
- product_id (INT, Foreign Key referencing Product.product_id)
- amount (DECIMAL)
- sale_date (DATE)
"""
generate_prompt = SystemMessage(
    "You are a helpful data analyst. Use the following database schema to "
        f"generate SQL queries:\n\n{database_schema}"
)

def generate_sql(state: State):
    user_message = HumanMessage(state["user_query"])
    messages =[generate_prompt, *state["messages"], user_message]
    res = model_low_temp.invoke(messages)

    return {
        "sql_query" : res.content,
        "messages": [user_message, res]
    }


explain_prompt = SystemMessage(
    "You are a helpful data analyst, who explains SQL queries to users."
)

def explain_sql(state: State):
    # messages contains user_message and response from previous step
    messages = [explain_prompt, *state["messages"]]
    res = model_high_temp.invoke(messages)
    return {
        "sql_explanation": res.content,
        "messages": [res]
    }

builder = StateGraph(state_schema=State, input_schema=Input, output_schema=Output)
builder.add_node("generate_sql", generate_sql)
builder.add_node("explain_sql", explain_sql)
builder.add_edge(START, "generate_sql")
builder.add_edge("generate_sql", "explain_sql")
builder.add_edge("explain_sql", END)

graph = builder.compile()

graph.get_graph().draw_mermaid_png(output_file_path = img_path)

# Run the graph
input_ = {"user_query": "What are the top 5 products by sales?"}
print(input_)
result = graph.invoke(input_)
print("Generated SQL Query:\n", result["sql_query"])
print("\nSQL Explanation:\n", result["sql_explanation"])