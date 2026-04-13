import operator
from typing import Annotated, List, TypedDict, Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END, add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field
from pathlib import Path

img_path = Path(__file__).resolve().parent / "wellness.png"

class RouteSchema(BaseModel):
    """Decide which specialist to send the user to based on their request."""
    next_specialist: Literal["fitness", "nutrition", "recovery", "human_review"] = Field(
        description="The next node to visit. Use 'human_review' for safety concerns or if no other specialist is relevant.")
    reasoning: str = Field(description="Brief explanation of why this specialist was chosen.")

class WellnessState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    user_info: Annotated[dict, "User information and preferences"]
    visited_nodes: Annotated[List[str], operator.add]
    next: Annotated[str, "Next node to visit"]
    safety_escalation: bool

#  TOOLS 
@tool
def calculate_bmi(weight_kg: float, height_m: float) -> str:
    """Calculate BMI for fitness assessment."""
    bmi = round(weight_kg / (height_m ** 2), 2)
    return f"Your BMI is {bmi}."

@tool
def get_calorie_count(food_item: str) -> str:
    """Get calories for a food item."""
    db = {"apple": "95 kcal", "salmon": "208 kcal"}
    return db.get(food_item.lower(), "Data not found.")

@tool
def get_recovery_advice(hours_sleep: int) -> str:
    """Provides recovery advice based on sleep."""
    return "Optimal recovery" if hours_sleep >= 7 else "Suggest 20min nap."

fitness_tools = [calculate_bmi]
nutrition_tools = [get_calorie_count]
recovery_tools = [get_recovery_advice]

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

def fitness_coach(state: WellnessState) -> WellnessState:
    llm_with_tools = llm.bind_tools(fitness_tools)
    system_prompt = "You are a Professional Fitness Coach. Design safe workouts."
    f"User Context: {state['user_info']} "
    "Use the tools if BMI calculation is needed. " 
    response = llm_with_tools.invoke([SystemMessage(content=system_prompt)] + state["messages"])

    return {
        **state,
        "messages": [response],
        "visited_nodes": ["fitness"]
    }

def nutrition(state: WellnessState) -> WellnessState:
    llm_with_tools = llm.bind_tools(nutrition_tools)
    system_prompt = "You are a Nutritionist.\n"
    f"User Context: {state['user_info']}.\n"
    "Use the tools to calculate calories.\n" 
    response = llm_with_tools.invoke([SystemMessage(content=system_prompt)] + state["messages"])

    return {
        **state,
        "messages": [response],
        "visited_nodes":  ["nutrition"]
    }

def recovery(state: WellnessState) -> WellnessState:
    llm_with_tools = llm.bind_tools(recovery_tools)
    system_prompt = "You are a Recovery Specialist."
    f"User Context: {state['user_info']}.\n"
    "Use the tools to check if sleep hours are optimal. "
    response = llm_with_tools.invoke([SystemMessage(content=system_prompt)] + state["messages"])

    return {
        **state,
        "messages": [response],
        "visited_nodes":  ["recovery"]
    }

def human_review(state: WellnessState) -> WellnessState:
    # This node acts as a breakpoint
    return {
        "safety_escalation": True,
        "messages": [SystemMessage(content="Human specialist is reviewing this case.")],
        "visited_nodes": ["human_review"]
    }
    
def coordinator(state: WellnessState) -> WellnessState:
    structured_llm = llm.with_structured_output(RouteSchema)
    messages = state["messages"]
    system_prompt = "You are a Wellness Coordinator. Route the user to the appropriate specialist. "
    f"User Context: {state['user_info']} ."
    "Constrains: Do not recommend same visited specialist more then once. " 
    f"Visited specialists: {state['visited_nodes']}. "
    "Safety: If the user mentions pain, emergency, or self-harm, route to 'human_review' immediately."

    response = structured_llm.invoke([SystemMessage(content=system_prompt)] + messages)

    next_node = response.next_specialist
    if next_node in state["visited_nodes"]:
        next_node = "human_review"

    return {
        "messages": [SystemMessage(content=f"Coordinator Routing: {response.reasoning}")],
        "next": next_node
    }

#graph construction
graph = StateGraph(WellnessState)

graph.add_node("coordinator", coordinator)
graph.add_node("fitness", fitness_coach)
graph.add_node("nutrition", nutrition)
graph.add_node("recovery", recovery)
graph.add_node("human_review", human_review)
graph.add_node("fitness_tool", ToolNode(fitness_tools))
graph.add_node("nutrition_tool", ToolNode(nutrition_tools))
graph.add_node("recovery_tool", ToolNode(recovery_tools))

graph.set_entry_point("coordinator")
graph.add_conditional_edges("coordinator", lambda state: state["next"],
    {
        "fitness": "fitness",
        "nutrition": "nutrition",
        "recovery": "recovery",
        "human_review": "human_review"
    })

graph.add_conditional_edges("fitness", tools_condition,
    {
        "tools": "fitness_tool",
        END: "coordinator"
    })
graph.add_conditional_edges("nutrition", tools_condition,
    {
        "tools": "nutrition_tool",
        END: "coordinator"
    })
graph.add_conditional_edges("recovery", tools_condition,
    {
        "tools": "recovery_tool",
        END: "coordinator"
    })

graph.add_edge("fitness_tool", "fitness")
graph.add_edge("nutrition_tool", "nutrition")
graph.add_edge("recovery_tool", "recovery")
graph.add_edge("human_review", END)

memory = InMemorySaver()
app = graph.compile(
    checkpointer=memory,
    interrupt_before=["human_review"]
)

app.get_graph().draw_mermaid_png(output_file_path = img_path)

# config = {"configurable": {"thread_id": "wellness_session_1"}}
# initial_input = WellnessState(
#     {
#         "messages": [HumanMessage(content="I want to improve my fitness.I'm 70kg and 1.75m tall. " \
#         "Also need advice on recovery. I only sleep 5 hours a night.")],
#         "user_info": {"age": 30, "activity_level": "low", "goal": "gain strength"},
#         "visited_nodes": [],
#     }
# )

# inputs = initial_input 

# while True:
#     # Run the graph until it finishes or hits an interrupt
#     for event in app.stream(inputs, config):
#         for node, values in event.items():
#             print(f"\n--- Finished Node: {node} ---")
    
#     # 2. Check the state after the stream finishes
#     snapshot = app.get_state(config)
    
#     # If snapshot.next is not empty, the graph is paused at a node
#     if snapshot.next:
#         current_node = snapshot.next[0]
#         print(f"\n[INTERRUPT] The graph is paused at: {current_node}")
        
#         if current_node == "human_review":
#             print("Action Required: A human specialist must review the safety of this plan.")
#             user_approval = input("Type 'proceed' to clear this user for advice, or 'stop': ")
            
#             if user_approval.lower() == "proceed":
#                 # 3. To resume, we update the state to show a human has looked at it
#                 app.update_state(
#                     config, 
#                     {"messages": [HumanMessage(content="Human Review: Safety check passed.")]}, 
#                     as_node="human_review"
#                 )
#                 # Set inputs to None so the graph continues from where it left off
#                 inputs = None 
#                 continue 
#             else:
#                 print("Session terminated by human.")
#                 break
#     else:
#         # If snapshot.next is empty, the graph reached END
#         print("\n--- Graph reached END ---")
#         break