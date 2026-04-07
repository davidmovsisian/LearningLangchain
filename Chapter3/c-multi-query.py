from langchain_community.document_loaders import TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_postgres.vectorstores import PGVector
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import chain
from pathlib import Path

# See docker command above to launch a postgres instance with pgvector enabled.
connection = "postgresql+psycopg://langchain:langchain@localhost:6024/langchain"

doc_path = Path(__file__).resolve().parent / "doc1.txt"

# Load the document, split it into chunks
raw_documents = TextLoader(doc_path, encoding='utf-8').load()
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200)
documents = text_splitter.split_documents(raw_documents)

# Create embeddings for the documents
embeddings_model = OpenAIEmbeddings()

db = PGVector.from_documents(
    documents, embeddings_model, connection=connection)

# create retriever to retrieve 5 relevant documents
retriever = db.as_retriever(search_kwargs={"k": 5})

# generate multiple queries from single query
perspectives_prompt = ChatPromptTemplate.from_template(
    """You are an AI language model assistant. 
    Your task is to generate five different versions of the given user question to retrieve relevant documents from a vector database. 
    Provide these alternative questions separated by newlines. 
    Original question: {question}""")

llm = ChatOpenAI(model="gpt-3.5-turbo")

# def parse_queries_output(message):
#     return message.content.split('\n')

query_generator_chain = perspectives_prompt | llm | (lambda x: x.content.split("\n"))

def get_unique_union(document_lists):
    # Flatten list of lists, and dedupe them
    deduped_docs = {
        doc.page_content: doc for sublist in document_lists for doc in sublist}
    # return a flat list of unique docs
    return list(deduped_docs.values())

retrival_chain = query_generator_chain | retriever.batch | get_unique_union

prompt = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context: {context} Question: {question} """
)

query = "Describe key aspects of Kubernetes?"

@chain
def multi_query_chain(question):
    retrived_docs = retrival_chain.invoke(question) 
    formated = prompt.invoke({"context": retrived_docs, "question": question})
    answer = llm.invoke(formated)
    return answer

# run
print("Running multi query qa\n")
result = multi_query_chain.invoke(query)
print(result.content)