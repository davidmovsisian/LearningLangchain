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

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)

def generate_recipe(state: RecipeState) -> RecipeState:
    print("\n🍳 Generating recipe...")
    ingredients_str = ", ".join(state["ingredients"])
    prompt = f"""
    Create a recipe using these ingredients: {ingredients_str}.
    Provide:
    1. A creative recipe name
    2. A list of 3-5 cooking steps

    format the response as a JSON string, with the following structure:
{{"name": "Recipe Name", "steps": ["Step 1", "Step 2", ...]}}
    Constrains:
    Do not include any other text, Markdown code blocks (backticks), just the JSON string.
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    content = response.content

    try:
        recipe_data = json.loads(content)
        name = recipe_data.get("name", "Unnamed Recipe")
        steps = recipe_data.get("steps", [])
    except Exception as e:
        print("Error parsing LLM response:", e)
        return state
    
    return {**state, "name": name, "steps": steps}

def review_recipe(state: RecipeState) -> RecipeState:
    print("\n👩‍🍳 Reviewing recipe...")
    print(f"Recipe Name: {state['name']}")
    print("Steps:")
    for idx, step in enumerate(state["steps"], 1):
        print(f"{idx}. {step}")
    
    approval = input("Do you approve this recipe? (yes/no): ").strip().lower()
    approved = approval == "yes"
    
    notes = []
    if not approved:
        note = input("Please provide feedback or notes for improvement: ")
        notes.append(note)
    
    return {**state, "approved": approved, "notes": notes}

def refine_recipe(state: RecipeState) -> RecipeState:
    print("\n🔧 Refining recipe...")
    if state["approved"]:
        print("\n✅ Recipe approved, no refinement needed.")
        return state
    
    print("\n🔄 Refining recipe based on feedback...")
    feedback_str = "\n".join(state["notes"])
    prompt = f"""
    Please improve this recipe based on the feedback:
    Original Recipe name: {state['name']}
    Original Steps: {json.dumps(state['steps'], indent=2)}
    Feedback:
    {feedback_str}

    format the response as a JSON string, with the following structure:
{{"name": "Recipe Name", "steps": ["Step 1", "Step 2", ...]}}
    Constrains:
    Do not include any other text, Markdown code blocks (backticks), just the JSON string.
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    content = response.content

    try:
        recipe_data = json.loads(content)
        name = recipe_data.get("name", state["name"])
        steps = recipe_data.get("steps", state["steps"])
    except Exception as e:
        print("Error parsing LLM response during refinement:", e)
        return state
    
    return {**state, "name": name, "steps": steps}

def save_recipe(state: RecipeState):
    print("\n💾 Saving recipe...")
    for ingredient in state["ingredients"]:
        print(f"Ingredient: {ingredient}")
    for idx, step in enumerate(state["steps"], 1):
        print(f"{idx}. {step}")


builder = StateGraph(RecipeState)
builder.add_node("generate", generate_recipe)
builder.add_node("review", review_recipe)
builder.add_node("refine", refine_recipe)
builder.add_node("save", save_recipe)

builder.set_entry_point("generate")
builder.add_edge("generate", "review")
builder.add_conditional_edges(
    "review", 
     lambda state:"save" if state["approved"] else "refine"
)
builder.add_edge("refine", "review")
builder.add_edge("save", END)

recipe_graph = builder.compile(
    checkpointer=InMemorySaver(),
    interrupt_before=["review"],
    interrupt_after=["generate", "refine"]
)

if __name__ == "__main__":
    print("\n===== LLM RECIPE GENERATOR WITH LANGGRAPH =====")
    print("This example demonstrates LangGraph with LLM-powered recipe generation")
    
    ingredients = ["chicken", "broccoli", "soy sauce"]
    initial_state = {
        "ingredients": ingredients,
        "name": "",
        "steps": [],
        "approved": False,
        "notes": []
    }

    thread_id = "recipe_thread_1"

    # Start and interrupt after generate
    print("\n🚀 Starting recipe workflow with ingredients:", initial_state["ingredients"])
    result = recipe_graph.invoke(initial_state, 
        config={"configurable": {"thread_id": thread_id}})

    print("\n⏸️ INTERRUPT AFTER generate")
    print(f"Generated recipe: {result['name']}")

    print("interrupting workflow before review...")
    input("\nPress Enter to continue to review...")

    #continue to review
    #since no interrupt after review, it will automatically go to refine if not approved
    #or save if approved
    result = recipe_graph.invoke(None, config={"configurable": {"thread_id": thread_id}})

    #at this point graph either in review after refine, or END after save
    # Loop until approved
    while True:
        # if END, invoke will just return the same state without executing any node
        result = recipe_graph.invoke(None, config={"configurable": {"thread_id": thread_id}})
        if result.get("approved", False):
            break

        if "recipe_steps" in result:
            print("\n⏸️ INTERRUPT AFTER refine_recipe")
            print(f"Refined recipe: {result['recipe_name']}")
            input("\nPress Enter to continue to review...")

            result = recipe_graph.invoke(None, config={"configurable": {"thread_id": thread_id}})

    print("\n===== WORKFLOW COMPLETED =====")
