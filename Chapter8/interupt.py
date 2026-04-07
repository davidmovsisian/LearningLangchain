from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver
from typing import TypedDict, List, Dict
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
import json

class RecipeState(TypedDict):
    ingredients: List[str]
    name: str
    steps: List[str]
    approved: bool
    notes: List[str]

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.1)

def generate_recipe(state: RecipeState) -> RecipeState:
    print("\n🍳 Generating recipe...")
    ingredients_str = ", ".join(state["ingredients"])
    prompt = f"""
    Create a recipe using these ingredients: {ingredients_str}.
    Provide:
    1. A creative recipe name
    2. A list of 3-5 cooking steps

    format the response as a JSON object with the following structure:
{{"name": "Recipe Name", "steps": ["Step 1", "Step 2", ...]}}
    """
    response = llm.invoke(HumanMessage(content=prompt))
    content = response.content

    try:
        recipe_data = json.loads(content)
        name = recipe_data.get("name", "Unnamed Recipe")
        steps = recipe_data.get("steps", [])
    except Exception as e:
        print("Error parsing LLM response:", e)
        return state
    
    return {**state, "name": name, "steps": steps}

ingredients = ["chicken", "broccoli", "soy sauce"]
initial_state = {
    "ingredients": ingredients,
    "name": "",
    "steps": [],
    "approved": False,
    "notes": []
}

