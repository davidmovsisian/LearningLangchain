from typing import Literal

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START
from pydantic import BaseModel
from pathlib import Path
from langchain_core.messages import HumanMessage

img_path = Path(__file__).resolve().parent / "graph.png"

class SupervisorDecision(BaseModel):
    next: Literal["researcher", "coder", "FINISH"]

# Supervisor node state
class SupervisorState(MessagesState):
    next: SupervisorDecision

# Initialize model
model = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
model = model.with_structured_output(SupervisorDecision)

# Define available agents
agents = ["researcher", "coder"]

# Define system prompts
system_prompt_part_1 = f"""You are a supervisor tasked with managing a conversation between the  
following workers: {agents}. Given the following user request,  
respond with the worker to act next. Each worker will perform a  
task and respond with their results and status. When finished,  
respond with FINISH."""

system_prompt_part_2 = f"""Given the conversation above, who should act next? Or should we FINISH? Select one of: {", ".join(agents)}, FINISH"""


def supervisor(state):
    messages = [
        ("system", system_prompt_part_1),
        *state["messages"],
        ("system", system_prompt_part_2),
    ]
    decision = model.invoke(messages)
    # AgentState compatible output
    return {
        "messages": state["messages"], 
        "next": decision.next
    }


# Agent node state
class AgentState(BaseModel):
    messages: list


# Define agent functions

# Researcher subgraph
def researcher_agent(state: AgentState):
    response = model.invoke(
        [
            {
                "role": "system",
                "content": "You are a research assistant. Analyze the request and provide relevant information.",
            },
            {"role": "user", "content": state.messages[0]["content"]},
        ]
    )
    # return AgentState(messages=state.messages + [("assistant", response.content)])
    return SupervisorState(messages=state.messages + [("assistant", response.content)], next="supervisor")

def build_researcher_graph():
    g = StateGraph(AgentState)
    g.add_node("researcher_agent", researcher_agent)
    g.add_edge(START, "researcher_agent")
    return g.compile()



# Coder subgraph
def coder_agent(state: AgentState):
    response = model.invoke(
        [
            {
                "role": "system",
                "content": "You are a coding assistant. Implement the requested functionality.",
            },
            {"role": "user", "content": state.messages[0]["content"]},
        ]
    )
    # return AgentState(messages=state.messages + [("assistant", response.content)])
    return SupervisorState(messages=state.messages + [("assistant", response.content)], next="supervisor")

def build_coder_graph():
    g = StateGraph(AgentState)
    g.add_node("coder_agent", coder_agent)
    g.add_edge(START, "coder_agent")
    return g.compile()



# Build the supervisor graph and integrate agent subgraphs
researcher_graph = build_researcher_graph()
coder_graph = build_coder_graph()

builder = StateGraph(SupervisorState)
builder.add_node("supervisor", supervisor)
builder.add_node("researcher", researcher_graph)
builder.add_node("coder", coder_graph)

builder.add_edge(START, "supervisor")

def supervisor_decision(state: SupervisorState):
    return state.next
builder.add_conditional_edges("supervisor", supervisor_decision)

# # Conversion: AgentState -> SupervisorState
# def agent_to_supervisor(agent_state: AgentState):
#     return SupervisorState(messages=agent_state.messages, next="supervisor")

builder.add_edge("researcher", "supervisor")
builder.add_edge("coder", "supervisor")

graph = builder.compile()

graph.get_graph().draw_mermaid_png(output_file_path = img_path)

# Example usage
initial_state = SupervisorState(
    messages=[
        HumanMessage("I need help analyzing some data and creating a visualization.")
    ],
    next="researcher",
)

for output in graph.stream(initial_state):
    print(f"\nStep decision: {getattr(output, 'next', 'N/A')}")
    if hasattr(output, "messages"):
        last_msg = output.messages[-1] if output.messages else None
        if last_msg:
            print(f"Response: {last_msg}")