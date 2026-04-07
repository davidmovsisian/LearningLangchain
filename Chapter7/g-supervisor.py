from langchain_openai import ChatOpenAI
from langgraph_supervisor import create_supervisor
from langchain.agents import create_agent
from pathlib import Path

img_path = Path(__file__).resolve().parent / "graph.png"

model = ChatOpenAI(model="gpt-4o")

# Create specialized agents

def add(numbers: list[float]) -> float:
    """Add any number of numbers."""
    return sum(numbers)

def multiply(numbers: list[float]) -> float:
    """Multiply any number of numbers."""
    result = 1
    for num in numbers:
        result *= num
    return result

def web_search(query: str) -> str:
    """Search the web for information."""
    return (
        "Here are the headcounts for each of the FAANG companies in 2024:\n"
        "1. **Facebook (Meta)**: 67,317 employees.\n"
        "2. **Apple**: 164,000 employees.\n"
        "3. **Amazon**: 1,551,000 employees.\n"
        "4. **Netflix**: 14,000 employees.\n"
        "5. **Google (Alphabet)**: 181,269 employees."
    )

math_agent = create_agent(
    model=model,
    tools=[add, multiply],
    name="math_expert",
    system_prompt="You are a math expert. Always use one tool at a time."
)

research_agent = create_agent(
    model=model,
    tools=[web_search],
    name="research_expert",
    system_prompt="You are a world class researcher with access to web search. " \
    "Constrain: Do not do any math operations. Only return relevant information from the web search results. "
)

# Create supervisor workflow
workflow = create_supervisor(
    [research_agent, math_agent],
    model=model,
    system_prompt=(
        "You are a team supervisor managing a research expert and a math expert. "\
        "Restrict: Never execute on behalf of the agents."
        "Constrain: Always use the research expert for current events and the math expert for math problems. "
    )
)

# Compile and run
app = workflow.compile()
result = app.invoke({
    "messages": [
        {
            "role": "user",
            "content": "what's the combined headcount of the FAANG companies in 2024?"
        }
    ]
})

app.get_graph().draw_mermaid_png(output_file_path = img_path)

# Assuming 'messages' is the list of objects provided in your prompt
data_summary = []

for msg in result['messages']:
    # Identify message type (Human, AI, or Tool)
    msg_type = type(msg).__name__
    
    # Extract content (handling cases where content might be empty/None)
    content = msg.content if msg.content else "[No text content]"
    
    # Extract tool calls if they exist
    tool_calls = []
    if hasattr(msg, 'tool_calls') and msg.tool_calls:
        tool_calls = [tc['name'] for tc in msg.tool_calls]
    
    tool_info = ", ".join(tool_calls) if tool_calls else "None"
    
    data_summary.append({
        "Message Type": msg_type,
        "Message Content": content,#.replace("\n", " "), # Clean up newlines for readability
        "Tool Called": tool_info
    })

# Print the results
for entry in data_summary:
    print(f"Type: {entry['Message Type']} | Content: {entry['Message Content']}... | Tool: {entry['Tool Called']}")
    