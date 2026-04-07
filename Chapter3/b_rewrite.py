from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_postgres.vectorstores import PGVector
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import chain
from pathlib import Path

doc_path = Path(__file__).resolve().parent / "doc1.txt"
connection = "postgresql+psycopg://langchain:langchain@localhost:6024/langchain"

raw_docs = TextLoader(doc_path).load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=10)
docs = text_splitter.split_documents(raw_docs)

# create embeddings for the docs and store them in a vector store
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
db = PGVector.from_documents(
    documents=docs,
    embedding=embedding_model,
    connection=connection,
    collection_name="my_collection",
)

# create a retriever to query the vector store
retriver = db.as_retriever(search_kwargs={"k": 2})
# Query starts with irrelevant information before asking the relevant question
query = 'Today I woke up and brushed my teeth, then I sat down to read the news. \
But then I forgot the food on the cooker. \
Why organizations should use Kubernetes?'

# fetch the relevant documents from the vector store
retrived_docs = retriver.invoke(query)
print(retrived_docs[0].page_content)
print("\n\n")

promt = ChatPromptTemplate.from_template("Answer the question based only on the following context: {context} \n Question: {question}")
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

# context_str = "\n".join([doc.page_content for doc in retrived_docs])
# chain_obj = {"context": context_str, "question": query} | promt | llm
# result = chain.invoke()
# print(result.content)

# encapsulate logic in a chain.
@chain
def qa(input):
    docs = retriver.invoke(input)
    # for doc in docs:
    #     print(doc.page_content)
    formated = promt.invoke({"context": docs, "question": input})
    answer = llm.invoke(formated)
    return answer

result = qa.invoke(query)
print(result.content)

# shows Rewrite-Retrieve-Read approach where the query is first rewritten to be more relevant to the vector store, 
# then the retriever is invoked with the rewritten query, 
# and finally the LLM is invoked with the retrieved documents. 
# This approach can improve the relevance of the retrieved documents and the final answer.

print("\nRewrite the query to improve accuracy\n")

rewrite_prompt = ChatPromptTemplate.from_template(
    """Provide a better search query for web search engine to answer the given question, end the queries with ’**’. Question: {x} Answer:""")

def parse_rewriter_output(message):
    return message.content.strip('"').strip("**")

rewriter_chain = rewrite_prompt | llm | parse_rewriter_output

@chain
def rewrite_retrieve_read(query):
    #rewrite the query to get more relevant results from the vector store
    rewritten_query = rewriter_chain.invoke(query)
    print(f"Rewritten query: {rewritten_query}")
    # retrieve documents with the rewritten query
    docs = retriver.invoke(rewritten_query)
    formated = promt.invoke({"context": docs, "question": query})
    answer = llm.invoke(formated)
    return answer

result = rewrite_retrieve_read.invoke(query)
print(result.content)