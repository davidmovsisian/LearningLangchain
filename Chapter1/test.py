from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

model = ChatOpenAI(model="gpt-3.5-turbo")
system_msg = SystemMessage(
 '''You are a helpful assistant that responds to questions with three
 exclamation marks.'''
)
prompt = HumanMessage("What is the capital of France?")
response = model.invoke([system_msg, prompt])

print(response.content)