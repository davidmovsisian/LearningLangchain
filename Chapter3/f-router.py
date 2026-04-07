from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.runnables import RunnableLambda

class RouterQuery(BaseModel):
    datasource: Literal["python_docs", "js_docs"] = Field(
        ..., 
        description="The datasource to answer the query from"
    )

# LLM with function call
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

# with_structured_output: Model wrapper that returns outputs formatted to match the given schema.
structured_llm = llm.with_structured_output(RouterQuery) 

# Prompt
system = """You are an expert at routing a user question to the appropriate data source. Based on the programming language the question is referring to, route it to the relevant data source."""
template = ChatPromptTemplate.from_messages([
    ("system", system),
    ("human", "{question}"),
])

router_chain = template | structured_llm

question = """Why doesn't the following code work: 
from langchain_core.prompts 
import ChatPromptTemplate 
prompt = ChatPromptTemplate.from_messages(["human", "speak in {language}"]) 
prompt.invoke("french") """

# result is a RouterQuery object with the datasource field set to either "python_docs" or "js_docs"
result = router_chain.invoke({"question": question})
print("\nRouting to: ", result)

def choose_route(datasource: RouterQuery) -> str:
    if "python_docs" in result.datasource.lower():
        return "chain for python_docs"
    else:
        return "chain for js_docs"


full_chain = router_chain | RunnableLambda(choose_route)
print("\nFull chain result: ", full_chain.invoke({"question": question}))