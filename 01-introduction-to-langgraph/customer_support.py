"""
customer_support, uses tools ans state management
"""
from typing import TypedDict, Annotated, List, Literal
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

img_path = Path(__file__).resolve().parent / "graph.png"
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

def create_kb_vectorstore():
    solutions = {
        "password reset": {
            "title": "How to Reset Your Password",
            "steps": [
                "Go to the login page",
                "Click 'Forgot Password'",
                "Enter your email address",
                "Check your email for reset link",
                "Click the link and set new password"
            ],
            "estimated_time": "5 minutes"
        },
        "billing": {
            "title": "Billing and Payment Issues",
            "steps": [
                "Check your payment method",
                "Verify billing address",
                "Contact billing support if needed"
            ],
            "estimated_time": "10 minutes"
        },
        "technical": {
            "title": "Technical Support",
            "steps": [
                "Clear browser cache",
                "Try different browser",
                "Contact technical support"
            ],
            "estimated_time": "15 minutes"
        }
    }

    docs = []
    for key, solution in solutions.items():
        doc = Document(json.dumps(solution), metadata={"issue_type": key})
        docs.append(doc)
    kb_vectorstore = InMemoryVectorStore.from_documents(docs, embeddings)
    return kb_vectorstore.as_retriever()

kb_vectorstore_retriever = create_kb_vectorstore()

class SupportState(TypedDict):
    messages: Annotated[List[BaseMessage], "Conversation messages"]
    customer_id: Annotated[str, "Customer ID"]
    ticket_id: Annotated[str, "Support ticket ID"]
    tools: Annotated[List, "Available tools"]
    issue_type: Annotated[str, "Type of issue"]
    resolution_status: Annotated[str, "Resolution status"]
    next: Annotated[str, "Next action"]

class ActionOutput(BaseModel):
    action: Literal["lookup_customer", "create_ticket", "search_kb", "escalate"]
    
#tools used by agents
@tool
def lookup_customer_info(customer_id: str) -> str:
    """Look up customer information from the database."""
    # Simulate database lookup
    customer_data = {
        "customer_id": customer_id,
        "name": "John Doe",
        "email": "john.doe@example.com",
        "account_type": "premium",
        "join_date": "2023-01-15",
        "total_orders": 25,
        "last_order": "2024-01-10"
    }
    return json.dumps(customer_data)

@tool
def create_support_ticket(customer_id: str, issue: str) -> str:
    """Create a new support ticket."""
    ticket_id = f"TICKET_{customer_id}_{int(time.time())}"
    ticket_data = {
        "ticket_id": ticket_id,
        "customer_id": customer_id,
        "issue": issue,
        "status": "open",
        "priority": "medium",
        "created_at": datetime.now().isoformat(),
        "assigned_to": "AI_Agent"
    }
    return json.dumps(ticket_data)

@tool       
def search_knowledge_base(query: str) -> str:
    """Search the knowledge base for solutions."""
    # Simulate knowledge base search
    solutions = kb_vectorstore_retriever.invoke(query)
    
    if solutions:
        return ", ".join(json.dumps(solution.page_content) for solution in solutions)
    else:
        return json.dumps({"message": "No specific solution found. Please contact support."})

@tool
def escalate_to_human(ticket_id: str, reason: str) -> str:
    """Escalate ticket to human agent."""
    escalation_data = {
        "ticket_id": ticket_id,
        "escalated_at": datetime.now().isoformat(),
        "reason": reason,
        "assigned_to": "Human_Agent",
        "estimated_response_time": "2 hours"
    }
    return json.dumps(escalation_data)

#router to determine the next action
def process_message(state: SupportState) -> SupportState:
    messages = state["messages"]
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", temperature=0
        ).with_structured_output(ActionOutput)
    tools = state["tools"]
    tools_descritions = "\n".join([f"- {tool.name}: {tool.description}" for tool in tools])

    system_prompt = f"""
You are a customer support assistant.

Available tools:
{tools_descritions}

Determine the next action based on the user's message:
- "lookup_customer" if they need account information
- "create_ticket" if they have a new issue
- "search_kb" if they need help with common problems
- "escalate" if the issue is complex or urgent
"""
    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=[msg.content for msg in messages])
    ])
    
    action = response.action.strip().lower()
    print("Determined action:", action)
    return{
        **state,
        "next": action
    }

def lookup_customer(state: SupportState) -> SupportState:
    customer_id = state["customer_id"]
    customer_info = lookup_customer_info.invoke(customer_id)
    tool_message = ToolMessage(content=customer_info, tool_call_id="lookup_customer_info")
    return {
        **state,
        "messages": state["messages"] + [tool_message],
        "next": "respond"
    }

def create_ticket(state: SupportState) -> SupportState:
    customer_id = state["customer_id"]
    last_message = state["messages"][-1].content
    result = create_support_ticket.invoke(customer_id, last_message)
    ticket_data = json.loads(result)
    state["ticket_id"] = ticket_data["ticket_id"]

    tool_message = ToolMessage(content=result, tool_call_id="create_ticket")
    
    return {
        **state,
        "messages": state["messages"] + [tool_message],
        "next": "respond"
    }

def search_kb(state: SupportState) -> SupportState:
    """Search knowledge base."""
    last_message = state["messages"][-1].content
    result = search_knowledge_base.invoke(last_message)
    print("Knowledge base search result:", result)
    tool_message = ToolMessage(content=result, tool_call_id="search_kb")
    
    return {
        **state,
        "messages": state["messages"] + [tool_message],
        "next": "respond"
    }

def escalate(state: SupportState) -> SupportState:
    """Escalate to human agent."""
    ticket_id = state.get("ticket_id", "NO_TICKET")
    reason = "Complex issue requiring human intervention"
    result = escalate_to_human.invoke(ticket_id, reason)
    
    tool_message = ToolMessage(content=result, tool_call_id="escalate")
    
    return {
        **state,
        "messages": state["messages"] + [tool_message],
        "next": "respond"
    }

def respond(state: SupportState) -> SupportState:
    messages = state["messages"]
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

    system_prompt = """
    You are a helpful customer support agent. Use the tool results to provide accurate,
    helpful responses. Be professional, empathetic, and solution-oriented.
    """
    response = llm.invoke([SystemMessage(content=system_prompt),
                           HumanMessage(content=[msg.content for msg in messages])])
    
    return {
        **state,
        "messages": state["messages"] + [response],
        "next": END
    }

def tools_condition(state: SupportState) -> Literal["lookup_customer", "create_ticket", "search_kb", "escalate", "respond"]:
    next_action = state["next"]
    if next_action in ["lookup_customer", "create_ticket", "search_kb", "escalate", "respond"]:
        return next_action
    else:
        raise ValueError(f"Invalid action: {next_action}")

def create_graph():
    builder = StateGraph(SupportState)
    builder.add_node("process_message", process_message)
    builder.add_node("lookup_customer", lookup_customer)
    builder.add_node("create_ticket", create_ticket)
    builder.add_node("search_kb", search_kb)
    builder.add_node("escalate", escalate)
    builder.add_node("respond", respond)

    builder.set_entry_point("process_message")
    builder.add_conditional_edges("process_message", tools_condition)
    builder.add_edge("lookup_customer", "respond")
    builder.add_edge("create_ticket", "respond")
    builder.add_edge("search_kb", "respond")
    builder.add_edge("escalate", "respond")
    builder.add_edge("respond", END)

    return builder.compile()

if __name__ == "__main__":
    initial_state = SupportState(
        messages=[HumanMessage(content="I want to reset the password on my laptop.")],
        customer_id="12345",
        ticket_id="",
        tools=[lookup_customer_info, create_support_ticket, search_knowledge_base, escalate_to_human],
        issue_type="")
    
    # output = process_message(initial_state)
    # print("Determined action:", output["next"])

    app = create_graph()
    app.get_graph().draw_mermaid_png(output_file_path = img_path)
    response = app.invoke(initial_state)
    print("Final response:", response["messages"][-1].content)