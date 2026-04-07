from langchain_community.utils.math import cosine_similarity
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import chain
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

physics_template = """You are a very smart physics professor. You are great at answering questions about physics in a concise and easy-to-understand manner.     
When you don't know the answer to a question, you admit that you don't know. 
Here is a question: {query}"""
math_template = """You are a very good mathematician. You are great at answering math questions.
 You are so good because you are able to break down hard problems into their component parts, 
 answer the component parts, and then put them together to answer the broader question. 
 Here is a question: {query}"""

# embedd promts
embeddings_model = OpenAIEmbeddings()
promt_templates = [physics_template, math_template]
promt_embeddings = embeddings_model.embed_documents(promt_templates)

def route_query(query):
    query_embedding = embeddings_model.embed_query(query)
    simularity = cosine_similarity([query_embedding], promt_embeddings)
    most_simular = promt_templates[simularity.argmax()]
    return PromptTemplate.from_template(most_simular)

llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
str_output_parser = StrOutputParser()

template_router_chain = route_query | llm | str_output_parser

result = template_router_chain.invoke("What's a black hole")

print(result)