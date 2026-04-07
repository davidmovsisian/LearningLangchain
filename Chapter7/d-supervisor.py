from typing import Literal

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START
from pydantic import BaseModel
from langgraph.checkpoint.memory import MemorySaver


class SupervisorDecision(BaseModel):
    next: Literal["researcher", "coder", "FINISH"]

# Initialize model
model = ChatOpenAI(model="gpt-4", temperature=0.2)
# model = model.with_structured_output(SupervisorDecision)

# Define available agents
agents = ["researcher", "coder"]

# Define system prompts
system_prompt_part_1 = f"""You are a supervisor tasked with managing a conversation between the  
following workers: {agents}. Given the following user request,  
respond with the worker to act next. Each worker will perform a  
task and respond with their results and status. If no further work is selected,  
respond with FINISH."""

# system_prompt_part_2 = f"""Given the conversation above, who should act next? Or should we FINISH? Select one of: {", ".join(agents)}, FINISH"""


def supervisor(state):
    messages = [
        ("system", system_prompt_part_1),
        *state["messages"],
        # ("system", system_prompt_part_2),
    ]
    response = model.invoke(messages)
    return {"next": response.content.strip()}

# Define agent state
class AgentState(MessagesState):
    next: Literal["researcher", "coder", "FINISH"]


# Define agent functions
def researcher(state: AgentState):
    # In a real implementation, this would do research tasks
    response = model.invoke(
        [
            {
                "role": "system",
                "content": "You are a research assistant. Analyze the request and provide relevant information.",
            },
            {"role": "user", "content": state["messages"][0].content},
        ]
    )
    # Append the researcher's response to the conversation history
    return {"messages": [response]}


def coder(state: AgentState):
    # In a real implementation, this would write code
    response = model.invoke(
        [
            {
                "role": "system",
                "content": "You are a coding assistant, write code only.",
            },
            {"role": "user", "content": state["messages"][0].content},
        ]
    )
    # Append the coder's response to the conversation history
    return {"messages": [response]}


# Build the graph
builder = StateGraph(AgentState)
builder.add_node("supervisor", supervisor)
builder.add_node("researcher", researcher)
builder.add_node("coder", coder)

builder.add_edge(START, "supervisor")
# Route to one of the agents or exit based on the supervisor's decision
builder.add_conditional_edges("supervisor", lambda state: state["next"])
builder.add_edge("researcher", "supervisor")
builder.add_edge("coder", "supervisor")

graph = builder.compile()

# thread1 = {"configurable": {"thread_id": "1"}}

# Example usage
initial_state = {
    "messages": [
        {
            "role": "user",
            "content": "Describe Python in 1 sentence. Write 'Hello, World!' code for Python",
        }
    ],
    "next": "",
}

for output in graph.stream(initial_state):
    if "supervisor" in output:
        print(f"\nStep decision: {output['supervisor']['next']}")
    if  'researcher' in output or 'coder' in output:  #output.get("messages"):
        role = "researcher" if "researcher" in output else "coder"
        last_msg = output[role]["messages"][-1]
        content = last_msg["content"] if isinstance(last_msg, dict) else getattr(last_msg, "content", str(last_msg))
        print(f"Response: {content}")