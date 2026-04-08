
"""
chat bot that maintains conversation state.
"""
from typing import TypedDict, Annotated, List, Literal
from langchain_core import BaseMessage, HumanMessage, AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
import re
from pydantic import BaseModel, Field

class UserAnalysis(BaseModel):
    name: str = Field(description="Name of the user or 'unknown'")
    mood: str = Literal["positive", "negative", "neutral"]
    topics: str = Literal["weather", "work", "family", "hobby", "travel"]

class ChatState(TypedDict):
    messages: Annotated[List[BaseMessage], "The conversation messages"]
    user_name: Annotated[str, "User's name"]
    messages_count: Annotated[int, "Number of messages exchanged"]
    user_mood: Annotated[str, "User's current mood"]
    topics_discussed: Annotated[List[str], "List of topics discussed in the conversation"]

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7, max_tokens=500)
structured_llm = llm.with_structured_output(UserAnalysis)

def analyze_user_input(state: ChatState)-> ChatState:
    messages = state["messages"]
    last_message = messages[-1].content.lower()
    analysis = structured_llm.invoke(last_message)

    user_name = analysis.name if analysis.name else "unknown"
    user_mood = analysis.mood
    topics_discussed = state["topics_discussed"]

    return {
        **state,
        "user_name": user_name,
        "user_mood": user_mood,
        "messages_count": state["messages_count"] + 1,
        "user_mood": user_mood,
        "topics_discussed": topics_discussed + [analysis.topics]
    }

if __name__ == "__main__":
    initial_state = {
    "messages": [HumanMessage(content="Hi! My name is Alice and I'm feeling great today!")],
    "user_name": "User",
    "conversation_count": 0,
    "user_mood": "neutral",
    "topics_discussed": []
    }

    state = analyze_user_input(initial_state)
    print(**state.values(), sep="\n")