from typing import TypedDict, Annotated, List, Literal, Dict, Union
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
import json
from pathlib import Path

img_path = Path(__file__).resolve().parent / "multi_agent_conditional_logic2.png"

# 1. Fixed State Definition: Added missing keys used in the logic
class TravelState(TypedDict):
    messages: Annotated[List[BaseMessage], "Conversation messages"]
    user_preferences: Annotated[Dict, "User travel preferences"]
    booking_stage: Annotated[str, "Current booking stage"]
    extracted_info: Annotated[Dict, "Extracted booking information"]
    agent_type: Annotated[str, "Type of agent handling the booking"]
    intent: Annotated[str, "Detected user intent"]
    confidence: Annotated[float, "Intent detection confidence"]
    next: Annotated[str, "Next action"]

class FlightAgent:
    def __init__(self):
        # Note: Ensure "gemini-1.5-flash" is used unless "2.5" is released in your environment
        self.llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.7) 
    
    def process(self, state: TravelState) -> TravelState:
        system_prompt = "You are a flight booking specialist. Extract details: origin, destination, dates."
        # Improved message passing: sending the full history is better than a joined string for context
        response = self.llm.invoke([SystemMessage(content=system_prompt)] + state["messages"])
        return {**state, "messages": state["messages"] + [response], "agent_type": "flight_agent"}

class HotelAgent:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.7)
    
    def process(self, state: TravelState) -> TravelState:
        system_prompt = "You are a hotel booking specialist."
        response = self.llm.invoke([SystemMessage(content=system_prompt)] + state["messages"])
        return {**state, "messages": state["messages"] + [response], "agent_type": "hotel_agent"}

class CarRentalAgent:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.7) 
    
    def process(self, state: TravelState) -> TravelState:
        system_prompt = "You are a car rental specialist."
        response = self.llm.invoke([SystemMessage(content=system_prompt)] + state["messages"])
        return {**state, "messages": state["messages"] + [response], "agent_type": "car_rental_agent"}

class GeneralTravelAgent:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.7)
    
    def process(self, state: TravelState) -> TravelState:
        system_prompt = "You are a general travel assistant."
        response = self.llm.invoke([SystemMessage(content=system_prompt)] + state["messages"])
        return {**state, "messages": state["messages"] + [response], "agent_type": "general_assistant"}

# --- Logic Nodes ---

def detect_travel_intent(state: TravelState) -> TravelState:
    last_message = state["messages"][-1].content.lower()
    
    flight_patterns = ["flight", "fly", "airline", "airport"]
    hotel_patterns = ["hotel", "room", "stay"]
    car_patterns = ["car", "rental", "drive"]
    
    if any(p in last_message for p in flight_patterns):
        intent, confidence = "flight_booking", 0.9
    elif any(p in last_message for p in hotel_patterns):
        intent, confidence = "hotel_booking", 0.9
    elif any(p in last_message for p in car_patterns):
        intent, confidence = "car_rental", 0.9
    else:
        intent, confidence = "general_travel", 0.6
    
    return {**state, "intent": intent, "confidence": confidence}

def route_to_agent(state: TravelState) -> str:
    routing_map = {
        "flight_booking": "flight_agent",
        "hotel_booking": "hotel_agent",
        "car_rental": "car_rental_agent",
        "general_travel": "general_agent"
    }
    return routing_map.get(state["intent"], "general_agent")

def check_escalation_needed(state: TravelState) -> str:
    last_message = state["messages"][-1].content.lower()
    escalation_triggers = ["manager", "human", "real person", "complaint"]
    
    if any(trigger in last_message for trigger in escalation_triggers) or state.get("confidence", 1.0) < 0.3:
        return "human_escalation"
    return "continue_with_agent"

def determine_next_stage(state: TravelState) -> Dict:
    """Logic updated to match graph edge keys."""
    booking_stage = state.get("booking_stage", "initial")
    info = state.get("extracted_info", {})
    
    next_action = "continue_conversation"
    if booking_stage == "initial":
        next_action = "search_options" if ("origin" in info and "destination" in info) else "gather_info"
    elif "confirmed" in info:
        next_action = "booking_complete"

    return {**state, "next": next_action}

def handle_human_escalation(state: TravelState) -> TravelState:
    # Fixed: Correctly instantiating ToolMessage and escalation data
    escalation_data = {"status": "escalated", "reason": "User requested human or low confidence"}
    tool_message = ToolMessage(
        content="Connecting you to a human agent now...", 
        tool_call_id="escalate_001"
    )
    return {
        **state,
        "messages": state["messages"] + [tool_message],
        "next": "end"
    }

# --- Graph Construction ---

def create_travel_graph():
    workflow = StateGraph(TravelState)
    
    # Initialize agents
    flight_agent = FlightAgent()
    hotel_agent = HotelAgent()
    car_rental_agent = CarRentalAgent()
    general_agent = GeneralTravelAgent()
    
    # Add nodes
    workflow.add_node("detect_intent", detect_travel_intent)
    workflow.add_node("flight_agent", flight_agent.process)
    workflow.add_node("hotel_agent", hotel_agent.process)
    workflow.add_node("car_rental_agent", car_rental_agent.process)
    workflow.add_node("general_agent", general_agent.process)
    workflow.add_node("human_escalation", handle_human_escalation)
    workflow.add_node("determine_stage", determine_next_stage)
    
    workflow.set_entry_point("detect_intent")
    
    workflow.add_conditional_edges(
        "detect_intent", #dtect intent and store in the state
        route_to_agent, #maps the intent in state["intent"] to the graph node, for example "flight_booking": "flight_agent"
        # maps the name of the node to the agent, for example "flight_agent": "flight_agent", then flight_agent.process is executed
        {
            "flight_agent": "flight_agent",
            "hotel_agent": "hotel_agent",
            "car_rental_agent": "car_rental_agent",
            "general_agent": "general_agent"
        }
    )
    
    # Apply escalation check to all specialized agents
    for agent_node in ["flight_agent", "hotel_agent", "car_rental_agent", "general_agent"]:
        workflow.add_conditional_edges(
            agent_node,#agent is executed and stores results in the state
            check_escalation_needed, #check the state and returns "human_escalation" or "continue_with_agent"
            {
                "human_escalation": "human_escalation", #run human_escalation node -> END
                "continue_with_agent": "determine_stage" #eun determine_stage node
            }
        )
    
    workflow.add_conditional_edges(
        "determine_stage",
        lambda state: state["next"],
        {
            "gather_info": "general_agent",
            "search_options": "general_agent",
            "booking_complete": END,
            "continue_conversation": "general_agent"
        }
    )
    
    workflow.add_edge("human_escalation", END)
    
    return workflow.compile()

# --- Execution ---

app = create_travel_graph()

app.get_graph().draw_mermaid_png(output_file_path = img_path)

# initial_state = {
#     "messages": [HumanMessage(content="I need to book a flight from New York to London")],
#     "user_preferences": {},
#     "booking_stage": "initial",
#     "extracted_info": {"origin": "NYC", "destination": "LON"}, # Pre-filled for demo
#     "agent_type": "",
#     "intent": "",
#     "confidence": 0.0,
#     "next": ""
# }

# # Run the graph
# final_state = app.invoke(initial_state)
# print(f"Final Agent: {final_state['agent_type']}")
# print(f"Last Message: {final_state['messages'][-1].content}")