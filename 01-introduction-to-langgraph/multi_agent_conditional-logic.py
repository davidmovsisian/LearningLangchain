from typing import TypedDict, Annotated, List, Literal, Dict
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
import time, datetime
import json
from pydantic import BaseModel
from pathlib import Path
from langchain_core.vectorstores.in_memory import InMemoryVectorStore
from langchain_core.documents import Document

img_path = Path(__file__).resolve().parent / "multi_agent_conditional-logic.png"

class TravelState(TypedDict):
    messages: Annotated[List[BaseMessage], "Conversation messages"]
    user_preferences: Annotated[Dict, "User travel preferences"]
    booking_stage: Annotated[str, "Current booking stage"]
    extracted_info: Annotated[Dict, "Extracted booking information"]
    agent_type: Annotated[str, "Type of agent handling the booking"]
    next: Annotated[str, "Next action"]

class FlightAgent:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)   
    
    def process(self, state: TravelState) -> TravelState:
        """Process flight booking requests."""
        messages = state["messages"]
        preferences = state["user_preferences"]

        system_prompt = """
        You are a flight booking specialist. Help users book flights by:
        1. Extracting travel details (origin, destination, dates, passengers)
        2. Suggesting optimal flight options
        3. Handling booking confirmations
        4. Providing travel tips
        
        Be helpful, efficient, and knowledgeable about airlines and routes.
        """
        response = self.llm.invoke([SystemMessage(content=system_prompt),
                HumanMessage(content = "Messages: " + ", ".join([m.content for m in messages])),
                HumanMessage(content="Preferences: " + json.dumps(preferences))])
        return{
            **state,
            "messages": state["messages"] + [response],
            "agent_type": "flight_agent",
        }

class HotelAgent:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)
    
    def process(self, state: TravelState) -> TravelState:
        """Process hotel booking requests."""
        messages = state["messages"]
        preferences = state["user_preferences"]
        
        system_prompt = """
        You are a hotel booking specialist. Help users find and book hotels by:
        1. Understanding accommodation preferences (budget, location, amenities)
        2. Suggesting suitable hotels
        3. Handling booking confirmations
        4. Providing local area information
        
        Be knowledgeable about different hotel types and locations.
        """
        response = self.llm.invoke([SystemMessage(content=system_prompt),
                HumanMessage(content = "Messages: " + ", ".join([m.content for m in messages])),
                HumanMessage(content="Preferences: " + json.dumps(preferences))])
        return{
            **state,
            "messages": state["messages"] + [response],
            "agent_type": "hotel_agent",
        }

class CarRentalAgent:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)   
    
    def process(self, state: TravelState) -> TravelState:
        """Process car rental requests."""
        messages = state["messages"]
        preferences = state["user_preferences"]

        system_prompt = """
        You are a car rental specialist. Help users rent vehicles by:
        1. Understanding vehicle needs (size, type, duration)
        2. Suggesting suitable rental options
        3. Explaining insurance and rental policies
        4. Handling booking confirmations
        
        Be knowledgeable about different vehicle types and rental requirements.
        """
        response = self.llm.invoke([SystemMessage(content=system_prompt),
                    HumanMessage(content = "Messages: " + ", ".join([m.content for m in messages])),
                    HumanMessage(content="Preferences: " + json.dumps(preferences))])
        return{
            **state,
            "messages": state["messages"] + [response],
            "agent_type": "car_rental_agent",
        }

class GeneralTravelAgent:
    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)
    
    def process(self, state: TravelState) -> TravelState:
        """Process general travel requests."""
        messages = state["messages"]
        
        system_prompt = """
        You are a general travel assistant. Help users with:
        1. General travel planning questions
        2. Destination recommendations
        3. Travel tips and advice
        4. Routing to specialized agents when needed
        
        Be friendly and helpful, and suggest specialized agents when appropriate.
        """
        response = self.llm.invoke([SystemMessage(content=system_prompt),
                HumanMessage(content="Messages: " + ", ".join([m.content for m in messages]))])

        return{
            **state,
            "messages": state["messages"] + [response],
            "agent_type": "general_assistant",
        }


def detect_travel_intent(state: TravelState) -> TravelState:
    """Detect the type of travel request and route accordingly."""
    messages = state["messages"]
    last_message = messages[-1].content.lower()
    
    # Define intent patterns
    flight_patterns = ["flight", "fly", "airline", "airport", "plane", "booking flight"]
    hotel_patterns = ["hotel", "accommodation", "room", "stay", "lodging", "reservation"]
    car_patterns = ["car", "vehicle", "rental", "drive", "transportation"]
    
    # Detect intent
    if any(pattern in last_message for pattern in flight_patterns):
        intent = "flight_booking"
        confidence = 0.9
    elif any(pattern in last_message for pattern in hotel_patterns):
        intent = "hotel_booking"
        confidence = 0.9
    elif any(pattern in last_message for pattern in car_patterns):
        intent = "car_rental"
        confidence = 0.9
    else:
        intent = "general_travel"
        confidence = 0.6
    
    return {
        **state,
        "intent": intent,
        "confidence": confidence,
        "next": intent
    }

def route_to_agent(state: TravelState) -> str:
    """Route to the appropriate specialized agent."""
    intent = state.get("intent", "general_travel")
    
    routing_map = {
        "flight_booking": "flight_agent",
        "hotel_booking": "hotel_agent",
        "car_rental": "car_rental_agent",
        "general_travel": "general_agent"
    }
    
    return routing_map.get(intent, "general_agent")

def check_escalation_needed(state: TravelState) -> str:
    """Check if the request needs human escalation."""
    messages = state["messages"]
    confidence = state.get("confidence", 0.5)
    
    # Escalation triggers
    escalation_triggers = [
        "manager", "supervisor", "human", "real person", "speak to someone",
        "complicated", "urgent", "emergency", "complaint"
    ]
    
    last_message = messages[-1].content.lower()
    
    # Check for escalation keywords
    if any(trigger in last_message for trigger in escalation_triggers):
        return "human_escalation"
    
    # Check confidence level
    if confidence < 0.3:
        return "human_escalation"
    
    # Check conversation length
    if len(messages) > 15:
        return "human_escalation"
    
    return "continue_with_agent"

def determine_next_stage(state: TravelState) -> str:
    """Determine the next stage in the booking process."""
    booking_stage = state.get("booking_stage", "initial")
    extracted_info = state.get("extracted_info", {})
    
    # Stage progression logic
    if booking_stage == "initial":
        if "origin" in extracted_info and "destination" in extracted_info:
            return "search_options"
        else:
            return "gather_info"
    
    elif booking_stage == "search_options":
        if "selected_option" in extracted_info:
            return "confirm_booking"
        else:
            return "present_options"
    
    elif booking_stage == "confirm_booking":
        if "confirmed" in extracted_info:
            return "booking_complete"
        else:
            return "handle_confirmation"
    
    return "continue_conversation"

def handle_human_escalation(state: TravelState) -> TravelState:
    """Escalate to human agent."""
    ticket_id = state.get("ticket_id", "NO_TICKET")
    reason = "Complex issue requiring human intervention"
    escalation_data = {
        "ticket_id": ticket_id,
        "escalated_at": datetime.now().isoformat(),
        "reason": reason,
        "assigned_to": "Human_Agent",
        "estimated_response_time": "2 hours"
    }
    
    tool_message = ToolMessage(content=json.dumps(escalation_data), tool_call_id="escalate")
    
    return {
        **state,
        "messages": state["messages"] + [tool_message],
        "next": "respond"
    }

def create_travel_graph():
    """Create the travel booking workflow graph."""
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
    
    # Set entry point
    workflow.set_entry_point("detect_intent")
    
    # Add conditional edges for agent routing
    workflow.add_conditional_edges(
        "detect_intent",
        route_to_agent,
        {
            "flight_agent": "flight_agent",
            "hotel_agent": "hotel_agent",
            "car_rental_agent": "car_rental_agent",
            "general_agent": "general_agent"
        }
    )
    
    # Add conditional edges for escalation
    workflow.add_conditional_edges(
        "flight_agent",
        check_escalation_needed,
        {
            "human_escalation": "human_escalation",
            "continue_with_agent": "determine_stage"
        }
    )
    
    workflow.add_conditional_edges(
        "hotel_agent",
        check_escalation_needed,
        {
            "human_escalation": "human_escalation",
            "continue_with_agent": "determine_stage"
        }
    )
    
    workflow.add_conditional_edges(
        "car_rental_agent",
        check_escalation_needed,
        {
            "human_escalation": "human_escalation",
            "continue_with_agent": "determine_stage"
        }
    )
    
    workflow.add_conditional_edges(
        "general_agent",
        check_escalation_needed,
        {
            "human_escalation": "human_escalation",
            "continue_with_agent": "determine_stage"
        }
    )
    
    # Add stage progression edges
    workflow.add_conditional_edges(
        "determine_stage",
        lambda state: state.get("next", "continue_conversation"),
        {
            "gather_info": "general_agent",
            "search_options": "general_agent",
            "present_options": "general_agent",
            "confirm_booking": "general_agent",
            "handle_confirmation": "general_agent",
            "booking_complete": END,
            "continue_conversation": "general_agent"
        }
    )
    
    workflow.add_edge("human_escalation", END)
    
    return workflow.compile()

# Usage
app = create_travel_graph()
app.get_graph().draw_mermaid_png(output_file_path = img_path)

# Initialize state
# initial_state = {
#     "messages": [HumanMessage(content="I need to book a flight from New York to London next month")],
#     "user_preferences": {},
#     "booking_stage": "initial",
#     "extracted_info": {},
#     "agent_type": "",
#     "next": ""
# }

# # Run the graph
# result = app.invoke(initial_state)