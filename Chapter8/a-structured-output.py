from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

class Jock(BaseModel):
    setup: str = Field(description="The setup of the joke")
    punchline: str = Field(description="The punchline of the joke")


structured_llm = llm.with_structured_output(Jock)

result = structured_llm.invoke("Tell me a joke.")
print(result)
print('----------------------')
print(result.setup)
print(result.punchline)

