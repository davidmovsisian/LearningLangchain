from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage,
    trim_messages,
    filter_messages)
from langchain_openai import ChatOpenAI

messages = [
    SystemMessage(content="you're a good assistant"),
    HumanMessage(content="hi! I'm bob"),
    AIMessage(content="hi!"),
    HumanMessage(content="I like vanilla ice cream"),
    AIMessage(content="nice"),
    HumanMessage(content="whats 2 + 2"),
    AIMessage(content="4"),
    HumanMessage(content="thanks"),
    AIMessage(content="no problem!"),
    HumanMessage(content="having fun?"),
    AIMessage(content="yes!"),
]

trimmer = trim_messages(max_tokens=65,
    strategy="last",
    token_counter=ChatOpenAI(),
    include_system=True,
    allow_partial=False,
    start_on="human"
)

trimmed = trimmer.invoke(messages)
[print(msg.content) for msg in trimmed]
# for msg in trimmed:
#     print(f"{msg.type}: {msg.content}")


# filter example
filtered = filter_messages(messages, include_types="human")
print("Humman messages only")
[print(msg.content) for msg in filtered]