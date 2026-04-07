from langchain_openai import ChatOpenAI
from pydantic.v1 import BaseModel
from typing import Literal

class AnswerWithJustification(BaseModel):
   next: Literal["answer", "justification"]
    # answer: str
    # justification: str

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
structured_llm = llm.with_structured_output(AnswerWithJustification)
structured_response = structured_llm.invoke("""What weighs more, a pound of bricks 
                                            or a pound of feathers?""")
print(structured_response)
