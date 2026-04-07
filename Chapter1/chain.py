from langchain_openai.chat_models import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import chain

# the first step of the chain is to create a prompt template
template = ChatPromptTemplate.from_messages([
    ('system', 'You are a helpful assistant.'),
    ('human', '{question}'),
])

# the second step of the chain is to create a runnable that will invoke the model with the prompt template
model = ChatOpenAI(model="gpt-3.5-turbo")

# the third step of the chain is to create a chain that will execute the steps in order
# @chain decorator adds the same Runnable interface for any function you write, 
# so you can use it to create a chain from any function that takes in some inputs and returns some outputs. 
# The inputs and outputs of the function will be the inputs and outputs of the chain.
@chain
def my_chain(question: str) -> str:
    prompt = template.invoke({"question": question})
    response = model.invoke(prompt)
    return response

# now we can invoke the chain with a question
# response = my_chain.invoke({
#     "question": "What is the capital of France?"
# })

# print(response.content)

#streaming response
@chain
def my_streaming_chain(question: str):
    prompt = template.invoke({"question": question})
    for response in model.stream(prompt):
        yield response

for chunk in my_streaming_chain.stream({
    "question": "Which model providers offer LLMs?"
}):
    print(chunk, end="\n")