
"""
chat bot that maintains conversation state.
"""
from typing import TypedDict, Annotated, List, Literal
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field, field_validator
from langgraph.graph import StateGraph, END

class UserAnalysis(BaseModel):
    name: str = Field(description="Name of the user or 'unknown'")
    mood: Literal["positive", "negative", "neutral"]
    topic: Literal["weather", "work", "family", "hobby", "travel"]

@field_validator("name")
@classmethod
def normalize_name(cls: type[UserAnalysis], value):
    return value.lower().strip() if value else "unknown"

class ChatState(TypedDict):
    messages: Annotated[List[BaseMessage], "The conversation messages"]
    user_name: Annotated[str, "User's name"]
    messages_count: Annotated[int, "Number of messages exchanged"]
    user_mood: Annotated[str, "User's current mood"]
    topics_discussed: Annotated[List[str], "List of topics discussed in the conversation"]

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7, max_tokens=500)
structured_llm = llm.with_structured_output(UserAnalysis)

def analyze_user_input(state: ChatState, max_retries=2 )-> ChatState:
    messages = state["messages"]
    last_message = messages[-1].content.lower()

    system_message = """
You are a strict information extraction system.

Extract ALL fields from the user message:

1. name:
   - Extract user's name if mentioned
   - Otherwise return "unknown"
2. mood:
   - happy, great, good, excellent, wonderful → positive
   - sad, bad, terrible, awful, angry → negative
   - otherwise → neutral
3. topic (MUST be one of):
   - weather, work, family, hobby, travel
                          
Rules:
- ALWAYS return all fields
- NEVER omit fields."""

    analysis = None
    for _ in range(max_retries):
        try:
            analysis = structured_llm.invoke([
                SystemMessage(content=system_message),
                HumanMessage(content=last_message)
            ],
            temperature=0.0) # Use deterministic output for structured data extraction
        except Exception as e:
            print("Error during LLM invocation:", e)
            last_message = f"""
Fix your previous response.

You MUST return:
- name
- mood (positive|negative|neutral)
- topic (weather|work|family|hobby|travel)

Original message:
{last_message}
"""
    # Final fallback
    if analysis.name is None or analysis.mood is None or analysis.topic is None:
        analysis = UserAnalysis(
            name= "unknown",
            mood="neutral",
            topic="work"
    )

    return {
        **state,
        "user_name": analysis.name,
        "user_mood": analysis.mood,
        "messages_count": state["messages_count"] + 1,
        "topics_discussed": state["topics_discussed"] + [analysis.topic]
    }

def generate_response(state: ChatState) -> ChatState:
    messages = state["messages"]
    user_name = state["user_name"]
    mood = state["user_mood"]
    topics = state["topics_discussed"]
    count = state["messages_count"]

    # Create context-aware system prompt
    system_prompt = f"""
You are a friendly AI assistant having a conversation with {user_name}.

Current context:
- User mood: {mood}
- Topics discussed: {', '.join(topics) if topics else 'None yet'}
- Message count: {count}

Guidelines:
- Be personal and use their name when appropriate
- Match their mood (be empathetic if they're sad, enthusiastic if they're happy)
- Avoid repeating topics they've already discussed
- Keep responses conversational and engaging
"""
    response = llm.invoke([SystemMessage(content=system_prompt),
                HumanMessage(content=", ".join([msg.content for msg in messages[-1:]]))]) 
    return {
        **state,
        "messages": messages + [response] 
    }

def create_chatbot_graph():
    graph = StateGraph(ChatState)
    graph.add_node("analyze_user_input", analyze_user_input)
    graph.add_node("generate_response", generate_response)

    graph.set_entry_point("analyze_user_input")
    graph.add_edge("analyze_user_input", "generate_response")
    graph.add_edge("generate_response", END)
    return graph.compile()

if __name__ == "__main__":
    initial_state = {
    "messages": [HumanMessage(content="Hi! My name is Alice and I'm feeling great today!")],
    "user_name": "User",
    "messages_count": 0,
    "user_mood": "neutral",
    "topics_discussed": []
    }

    # state_analised = analyze_user_input(initial_state)
    # for key, value in state_analised.items():
    #     print(f"{key}: {value}")
    
    # final_state = generate_response(state_analised)
    # print([msg.content for msg in final_state["messages"] if isinstance(msg, HumanMessage) or isinstance(msg, AIMessage)])

    app = create_chatbot_graph()
    final_state = app.invoke(initial_state)
    print(f"User name: {final_state['user_name']}")
    print(f"User mood: {final_state['user_mood']}")
    print(f"Messages count: {final_state['messages_count']}")
    print(f"Topics discussed: {', '.join(final_state['topics_discussed'])}")
    print("Final conversation:")
    for msg in final_state["messages"]:
        if isinstance(msg, HumanMessage):
            print(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            print(f"AI: {msg.content}")